#include "engine/runtime/gpu.hpp"

#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu_state.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

namespace {

// The most residency sets a command queue takes (Metal feature set tables).
constexpr std::size_t kMaxResidencySets = 32;
// How often the residency requests are renewed. macOS 27.0 on an M1 Max lets a residency set's
// request lapse 2 to 3 s after the GPU goes idle or the request was made: the memory the set holds
// is no longer wired, so memory pressure compresses it, and allocations that join the set later
// are not wired either. A renewal restores it while it is still in memory. MLX offers the same
// renewal, off by default (MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS).
constexpr auto kResidencyRenewal = std::chrono::milliseconds(500);

}  // namespace

const char* residency_name(Residency residency) noexcept {
    switch (residency) {
        case Residency::weights:
            return "weights";
        case Residency::activations:
            return "activations";
        case Residency::media:
            return "media";
    }
    return "activations";
}

void GpuState::start_renewal() {
    renewal = std::thread([this] {
        std::unique_lock<std::mutex> lock(residency_mutex);
        const auto woken = [this] { return renewal_stop || renew_now; };
        while (true) {
            renewal_wake.wait_for(lock, kResidencyRenewal, woken);
            if (renewal_stop) {
                return;
            }
            renew_now = false;
            if (!renewing) {
                continue;
            }
            @autoreleasepool {
                for (ResidencySet& set : sets) {
                    if (set.bytes != 0) {
                        [set.set requestResidency];
                    }
                }
            }
        }
    });
}

std::size_t GpuState::make_set(Residency residency, std::string* problem) {
    @autoreleasepool {
        MTLResidencySetDescriptor* descriptor = [MTLResidencySetDescriptor new];
        descriptor.label =
            to_ns(std::string(residency_name(residency)) + " " + std::to_string(sets.size()));
        NSError* error = nil;
        id<MTLResidencySet> made = [device newResidencySetWithDescriptor:descriptor error:&error];
        if (made == nil) {
            if (problem != nullptr) {
                *problem = describe(error);
            }
            return sets.size();
        }
        [queue addResidencySet:made];
        sets.push_back({made, residency});
    }
    return sets.size() - 1;
}

std::size_t GpuState::choose_set(Residency residency, std::size_t bytes) {
    const std::size_t none = sets.size();
    std::size_t empty = none;
    std::size_t emptiest = none;
    for (std::size_t index = 0; index < sets.size(); ++index) {
        const ResidencySet& candidate = sets[index];
        if (candidate.residency != residency) {
            continue;
        }
        if (set_cap == 0 || candidate.bytes + bytes <= set_cap) {
            return index;
        }
        if (candidate.bytes == 0 && empty == none) {
            empty = index;
        }
        if (emptiest == none || candidate.bytes < sets[emptiest].bytes) {
            emptiest = index;
        }
    }
    if (empty != none) {
        return empty;
    }
    if (sets.size() < kMaxResidencySets) {
        if (const std::size_t made = make_set(residency); made < sets.size()) {
            return made;
        }
    }
    return emptiest;
}

Placement GpuState::add_to_set(id<MTLAllocation> allocation, Residency residency) {
    const std::size_t bytes = allocation.allocatedSize;
    std::lock_guard<std::mutex> lock(residency_mutex);
    const std::size_t index = choose_set(residency, bytes);
    ResidencySet& joined = sets[index];
    [joined.set addAllocation:allocation];
    joined.bytes += bytes;
    [joined.set commit];
    joined.changed = false;
    [joined.set requestResidency];
    return {index, bytes};
}

void GpuState::remove_from_set(id<MTLAllocation> allocation, const Placement& placement) {
    std::lock_guard<std::mutex> lock(residency_mutex);
    ResidencySet& left = sets[placement.set];
    [left.set removeAllocation:allocation];
    left.bytes -= placement.bytes;
    left.changed = true;
}

void GpuState::commit_residency() {
    std::lock_guard<std::mutex> lock(residency_mutex);
    for (ResidencySet& set : sets) {
        if (set.changed) {
            [set.set commit];
            set.changed = false;
        }
    }
}

std::vector<ResidencySetSize> Gpu::residency_sets() const {
    std::lock_guard<std::mutex> lock(state_->residency_mutex);
    std::vector<ResidencySetSize> sizes;
    sizes.reserve(state_->sets.size());
    for (const GpuState::ResidencySet& set : state_->sets) {
        sizes.push_back({set.residency, set.bytes});
    }
    return sizes;
}

std::size_t Gpu::residency_set_cap() const { return state_->set_cap; }

void Gpu::set_residency_set_cap_for_testing(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(state_->residency_mutex);
    state_->set_cap = bytes;
}

void Gpu::set_residency_renewal_for_testing(bool on) {
    {
        std::lock_guard<std::mutex> lock(state_->residency_mutex);
        state_->renewing = on;
        state_->renew_now = on;
        if (!on) {
            @autoreleasepool {
                for (GpuState::ResidencySet& set : state_->sets) {
                    [set.set endResidency];
                }
            }
        }
    }
    state_->renewal_wake.notify_all();
}

}  // namespace kinomtl::runtime
