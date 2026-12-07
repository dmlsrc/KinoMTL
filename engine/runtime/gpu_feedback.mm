#include "engine/runtime/gpu.hpp"

#include <algorithm>
#include <utility>

#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu_state.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

namespace {

// An error with the structure of the real out-of-memory failure observed on the M1 Max, with
// `description` in place of its cause's text.
NSError* failure_like_observed(const std::string& description) {
    NSError* iogpu = [NSError errorWithDomain:@"IOGPUCommandQueueErrorDomain" code:8 userInfo:nil];
    NSError* cause = [NSError errorWithDomain:MTL4CommandQueueErrorDomain
                                         code:MTL4CommandQueueErrorOutOfMemory
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : to_ns(description),
                                         NSUnderlyingErrorKey : iogpu,
                                     }];
    return [NSError errorWithDomain:MTL4CommandQueueErrorDomain
                               code:1
                           userInfo:@{
                               NSUnderlyingErrorKey : cause,
                               NSMultipleUnderlyingErrorsKey : @[ cause ],
                           }];
}

}  // namespace

// The commit feedback

void FeedbackState::record(std::uint64_t value, const std::string& label, NSError* error,
                           double gpu_start, double gpu_end) {
    std::string message;
    if (error != nil) {
        message =
            "GPU commit " + std::to_string(value) + " (" + label + ") failed: " + describe(error);
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (timing) {
            timings.push_back({value, label, gpu_start, gpu_end});
        }
        if (!message.empty() && failed_commit == 0) {
            failed_commit = value;
            failure = std::move(message);
        }
        if (value == done + 1) {
            done = value;
            while (!early.empty() && *early.begin() == done + 1) {
                done = *early.begin();
                early.erase(early.begin());
            }
        } else if (value > done) {
            early.insert(value);
        }
    }
    arrived.notify_all();
}

void FeedbackState::throw_if_failed_locked() {
    if (failed_commit != 0) {
        failure_reported = true;
        throw CommitError(failure);
    }
}

// Retirement

void GpuState::sweep() {
    if (retired.empty()) {
        return;
    }
    const std::uint64_t reached = event.signaledValue;
    std::vector<id<MTLAllocation>> released;
    std::vector<CFTypeRef> kept;
    std::erase_if(retired, [&](const Retired& entry) {
        if (entry.after > reached) {
            return false;
        }
        remove_from_set(entry.allocation, entry.placement);
        released.push_back(entry.allocation);
        if (entry.keep != nullptr) {
            kept.push_back(entry.keep);
        }
        return true;
    });
    commit_residency();
    released.clear();
    for (CFTypeRef keep : kept) {
        CFRelease(keep);
    }
}

void GpuState::retire(id<MTLAllocation> allocation, const Placement& placement, CFTypeRef keep) {
    const std::uint64_t after = submitted + (recording ? 1 : 0);
    if (after == 0 || after <= event.signaledValue) {
        remove_from_set(allocation, placement);
        commit_residency();
        if (keep != nullptr) {
            CFRelease(keep);
        }
        return;
    }
    retired.push_back({after, allocation, placement, keep});
}

void GpuState::throw_if_failed() {
    std::lock_guard<std::mutex> lock(feedback->mutex);
    feedback->throw_if_failed_locked();
}

// Gpu

void Gpu::wait(std::uint64_t value) {
    GpuState& s = *state_;
    if (value > s.submitted) {
        throw Error("a wait for commit " + std::to_string(value) + " came after only " +
                    std::to_string(s.submitted) + " commits");
    }
    {
        std::unique_lock<std::mutex> lock(s.feedback->mutex);
        const bool settled = s.feedback->arrived.wait_for(lock, kFeedbackLimit, [&] {
            return s.feedback->done >= value || s.feedback->failed_commit != 0;
        });
        s.feedback->throw_if_failed_locked();
        if (!settled) {
            throw Error("the GPU work of commit " + std::to_string(value) +
                        " has not finished after 30 minutes");
        }
    }
    if (value <= s.completed) {
        return;
    }
    if (![s.event waitUntilSignaledValue:value timeoutMS:kEventLagLimitMs]) {
        throw Error("commit " + std::to_string(value) +
                    " reported its feedback, but the shared event did not reach its value");
    }
    s.completed = value;
    s.sweep();
}

void Gpu::finish() { wait(state_->submitted); }

void Gpu::set_timing(bool on) {
    std::lock_guard<std::mutex> lock(state_->feedback->mutex);
    state_->feedback->timing = on;
}

std::vector<CommitTiming> Gpu::take_timings() {
    std::vector<CommitTiming> taken;
    {
        std::lock_guard<std::mutex> lock(state_->feedback->mutex);
        taken.swap(state_->feedback->timings);
    }
    std::sort(taken.begin(), taken.end(),
              [](const CommitTiming& a, const CommitTiming& b) { return a.value < b.value; });
    return taken;
}

void Gpu::fail_next_commit_for_testing(const std::string& description) {
    if (description.empty()) {
        throw Error("an injected commit failure needs a description");
    }
    @autoreleasepool {
        state_->injected_failure = failure_like_observed(description);
    }
}

}  // namespace kinomtl::runtime
