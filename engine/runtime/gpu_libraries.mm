#include "engine/runtime/gpu.hpp"

#include <dispatch/dispatch.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/foundation.hpp"
#include "engine/runtime/gpu_state.hpp"
#include "kinomtl/text/print.hpp"

#if !__has_feature(objc_arc)
#error "Objective-C++ files must be compiled with ARC"
#endif

namespace kinomtl::runtime {

// The bytes of the kernel library the build embeds under `name`, or none. A source that
// kinomtl_embed_metallibs() generates defines it (cmake/kinomtl_metal.cmake).
std::span<const unsigned char> embedded_metallib(std::string_view name) noexcept;

namespace {

// Whether Metal's shader validation covers only some pipelines: pipelines enabled or disabled by
// name, or a default state other than all.
bool selective_shader_validation() {
    const auto given = [](const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr && *value != '\0';
    };
    const char* state = std::getenv("MTL_SHADER_VALIDATION_DEFAULT_STATE");
    return given("MTL_SHADER_VALIDATION_ENABLE_PIPELINES") ||
           given("MTL_SHADER_VALIDATION_DISABLE_PIPELINES") ||
           (state != nullptr && *state != '\0' && std::string_view(state) != "all");
}

}  // namespace

// Pipeline

Pipeline::Pipeline() noexcept = default;
Pipeline::Pipeline(std::unique_ptr<Impl> impl, std::uint32_t max_threads) noexcept
    : impl_(std::move(impl)), max_threads_(max_threads) {}
Pipeline::Pipeline(Pipeline&& other) noexcept = default;
Pipeline& Pipeline::operator=(Pipeline&& other) noexcept = default;
Pipeline::~Pipeline() = default;

ShaderValidation Pipeline::shader_validation() const noexcept {
    return impl_ ? impl_->validation : ShaderValidation::default_policy;
}

// Library

Library::Library() noexcept = default;
Library::Library(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Library::Library(Library&& other) noexcept = default;
Library& Library::operator=(Library&& other) noexcept = default;
Library::~Library() = default;

std::vector<std::string> Library::function_names() const {
    if (!impl_) {
        throw Error("function names were requested from an empty library");
    }
    std::vector<std::string> result;
    @autoreleasepool {
        for (NSString* name in impl_->library.functionNames) {
            result.push_back(from_ns(name));
        }
    }
    return result;
}

namespace {

std::atomic<std::uint64_t> built_pipelines{0};
std::mutex library_builds_mutex;
std::map<std::string, std::uint64_t, std::less<>> library_builds;

}  // namespace

std::uint64_t pipeline_builds() noexcept { return built_pipelines.load(); }

std::uint64_t pipeline_builds(std::string_view library) {
    const std::lock_guard lock(library_builds_mutex);
    const auto found = library_builds.find(library);
    return found != library_builds.end() ? found->second : 0;
}

Pipeline Library::pipeline(std::string_view function, std::span<const FunctionConstant> constants,
                           std::uint32_t threads) const {
    if (!impl_) {
        throw Error("a pipeline was requested from an empty library");
    }
    built_pipelines.fetch_add(1);
    {
        const std::lock_guard lock(library_builds_mutex);
        ++library_builds[impl_->name];
    }
    std::string label(function);
    for (const FunctionConstant& constant : constants) {
        label += " c" + std::to_string(constant.index) + "=" + std::to_string(constant.value);
    }
    std::string problem;
    id<MTLComputePipelineState> state = nil;
    @autoreleasepool {
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        for (const FunctionConstant& constant : constants) {
            const std::uint32_t value = constant.value;
            [values setConstantValue:&value type:MTLDataTypeUInt atIndex:constant.index];
        }
        NSError* error = nil;
        id<MTLFunction> kernel = [impl_->library newFunctionWithName:to_ns(function)
                                                      constantValues:values
                                                               error:&error];
        if (kernel == nil) {
            problem = "the " + impl_->name + " kernel library has no usable function " +
                      std::string(function) + ": " + describe(error);
        } else {
            MTLComputePipelineDescriptor* descriptor = [MTLComputePipelineDescriptor new];
            descriptor.computeFunction = kernel;
            descriptor.label = to_ns(label);
            state = [impl_->device newComputePipelineStateWithDescriptor:descriptor
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&error];
            if (state == nil) {
                problem = "Metal could not build the pipeline " + label + ": " + describe(error);
            }
        }
    }
    if (!problem.empty()) {
        throw Error(problem);
    }
    const auto max_threads = static_cast<std::uint32_t>(state.maxTotalThreadsPerThreadgroup);
    if (max_threads < threads) {
        throw Error("the pipeline " + label + " runs at most " + std::to_string(max_threads) +
                    " threads per threadgroup, fewer than the " + std::to_string(threads) +
                    " it needs");
    }
    auto impl = std::make_unique<Pipeline::Impl>();
    impl->state = state;
    impl->label = label;
    switch (state.shaderValidation) {
        case MTLShaderValidationDefault:
            impl->validation = ShaderValidation::default_policy;
            break;
        case MTLShaderValidationEnabled:
            impl->validation = ShaderValidation::enabled;
            break;
        case MTLShaderValidationDisabled:
            impl->validation = ShaderValidation::disabled;
            break;
    }
    // Shader validation on, and this pipeline not instrumented: refused when the run validates
    // every pipeline, since its result would claim accesses it never checked; when it selects
    // some, the rest are left out on purpose, and the run goes on with that said once for each.
    const char* validation = std::getenv("MTL_SHADER_VALIDATION");
    if (validation != nullptr && std::string_view(validation) == "1" &&
        impl->validation != ShaderValidation::enabled) {
        if (!selective_shader_validation()) {
            throw Error("shader validation was requested but the pipeline " + label +
                        " is not instrumented");
        }
        static std::mutex mutex;
        static std::set<std::string> warned;
        const std::lock_guard lock(mutex);
        if (warned.insert(label).second) {
            text::print(stderr,
                        "kinomtl: shader validation is on, but Metal did not instrument the "
                        "pipeline {}; its accesses are not checked\n",
                        label);
        }
    }
    return Pipeline(std::move(impl), max_threads);
}

void Library::build(std::span<const PipelineRequest> requests) const {
    std::vector<std::function<void()>> jobs;
    jobs.reserve(requests.size());
    for (const PipelineRequest& request : requests) {
        if (request.into == nullptr) {
            throw Error("a pipeline request for " + std::string(request.function) +
                        " has nowhere to put it");
        }
        jobs.emplace_back([this, &request] {
            *request.into = pipeline(request.function, request.constants, request.threads);
        });
    }
    run_concurrently(jobs);
}

namespace {

// The jobs on the system's worker threads at `qos`, the first failure thrown once all have run.
void apply_concurrently(std::span<const std::function<void()>> jobs, qos_class_t qos) {
    std::mutex mutex;
    std::exception_ptr first;
    // The block copies what it captures, so it takes these by address.
    std::mutex* const guard = &mutex;
    std::exception_ptr* const failure = &first;
    dispatch_apply(jobs.size(), dispatch_get_global_queue(qos, 0), ^(std::size_t index) {
      @autoreleasepool {
          try {
              jobs[index]();
          } catch (...) {
              const std::lock_guard lock(*guard);
              if (!*failure) {
                  *failure = std::current_exception();
              }
          }
      }
    });
    if (first) {
        std::rethrow_exception(first);
    }
}

}  // namespace

struct PipelineBatch::Impl {
    std::vector<std::function<void()>> jobs;
    dispatch_group_t group = dispatch_group_create();
};

PipelineBatch::PipelineBatch(std::vector<std::function<void()>> jobs)
    : impl_(std::make_unique<Impl>()) {
    impl_->jobs = std::move(jobs);
    std::vector<std::function<void()>>* list = &impl_->jobs;
    dispatch_group_async(impl_->group, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
      // A job that fails leaves its pipeline unbuilt; the encode that needs it builds it again
      // and reports the failure there.
      try {
          apply_concurrently(*list, QOS_CLASS_UTILITY);
      } catch (...) {
      }
    });
}

PipelineBatch::~PipelineBatch() { wait(); }

void PipelineBatch::wait() { dispatch_group_wait(impl_->group, DISPATCH_TIME_FOREVER); }

void run_concurrently(std::span<const std::function<void()>> jobs) {
    apply_concurrently(jobs, QOS_CLASS_USER_INITIATED);
}

// Gpu

const Library& Gpu::library(std::string_view name) {
    GpuState& s = *state_;
    // Kernel families made on other threads to build their pipelines ahead look libraries up
    // too; a loaded library stays at its address.
    const std::lock_guard lock(s.libraries_mutex);
    if (auto found = s.libraries.find(name); found != s.libraries.end()) {
        return found->second;
    }
    const std::span<const unsigned char> metallib = embedded_metallib(name);
    if (metallib.empty()) {
        throw Error("KinoMTL is built with no kernel library named " + std::string(name));
    }
    std::string problem;
    id<MTLLibrary> library = nil;
    @autoreleasepool {
        dispatch_data_t data = dispatch_data_create(metallib.data(), metallib.size(), nullptr,
                                                    DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* error = nil;
        library = [s.device newLibraryWithData:data error:&error];
        if (library == nil) {
            problem = "Metal could not load the " + std::string(name) +
                      " kernel library: " + describe(error);
        } else {
            library.label = to_ns(name);
        }
    }
    if (!problem.empty()) {
        throw Error(problem);
    }
    auto impl = std::make_unique<Library::Impl>();
    impl->library = library;
    impl->device = s.device;
    impl->name = std::string(name);
    return s.libraries.emplace(std::string(name), Library(std::move(impl))).first->second;
}

}  // namespace kinomtl::runtime
