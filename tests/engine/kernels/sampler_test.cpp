// The sampling arithmetic against its equations: every transition of two distilled schedules
// (stage 1: 1.0 to 0 in eight steps; stage 2: 0.909375 to 0 in three) with both samplers, masked
// and not. The equations (from Diffusers' LTX-2 schedulers):
//
//   x0 = x - t v, t = sigma (or m sigma for a conditioned token, x0 then x0 m + clean (1 - m))
//   last step:  x0
//   Euler:      x0 + (sigma_next / sigma)(x - x0)
//   ancestral:  sigma_down = sigma_next^2 / sigma (eta 1), alpha = 1 - sigma,
//               renoise = sqrt(max(sigma_next^2 - sigma_down^2 alpha_next^2 / alpha_down^2, 0)),
//               (alpha_next / alpha_down)((sigma_down / sigma) x + (1 - sigma_down / sigma) x0)
//               + renoise n, composited over the clean latent again when conditioned
//   noising:    x + s (n - x), composited as m (that - clean) + clean when conditioned
//
// A step's scalars are computed in FP32 and in the order Diffusers computes them: so they equal
// those this test computes that way, and lie within 1e-5 of the equations in double, FP32's
// cancellation in 1 - sigma_down near sigma 1 being most of that. Given them, each step's FP32
// result lies within the oracle contract's sampler bound, 2e-6, of the equations in double, and its
// F16 result is that FP32 value rounded once. Also the steps' kinds, an in-place step, and the
// refusals of mismatched inputs.
#include "engine/kernels/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/kernels/sampler.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/sampling.hpp"
#include "tests/support/buffers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using kernels::StepCoefficients;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Storage;
using test::upload;

constexpr float kStage1[] = {1.0f,      0.99375f, 0.9875f,   0.98125f, 0.975f,
                             0.909375f, 0.725f,   0.421875f, 0.0f};
constexpr float kStage2[] = {0.909375f, 0.725f, 0.421875f, 0.0f};
constexpr double kBound = 2e-6;  // the oracle contract's sampler transitions
constexpr std::int64_t kTokens = 37;
constexpr std::int64_t kChannels = 128;
constexpr std::size_t kCount = kTokens * kChannels;

Buffer output_buffer(runtime::Gpu& gpu, DType dtype) {
    Buffer buffer = gpu.new_buffer(kCount * runtime::dtype_size(dtype), Storage::shared,
                                   Residency::activations, "sampler output");
    std::ranges::fill(buffer.bytes().write(), std::byte{0xff});
    return buffer;
}

runtime::TensorView rows(const Buffer& buffer, DType dtype = DType::f16) {
    return runtime::view(buffer, dtype, {kTokens, kChannels});
}

// Every token generated, then one masked: conditioned (0), generated (1) and in between.
std::vector<float> mask_values() {
    std::vector<float> mask(kTokens);
    for (std::int64_t t = 0; t < kTokens; ++t) {
        mask[static_cast<std::size_t>(t)] = t % 4 == 0   ? 0.0f
                                            : t % 4 == 1 ? 1.0f
                                            : t % 4 == 2 ? 0.5f
                                                         : 0.8125f;
    }
    return mask;
}

struct Inputs {
    std::vector<_Float16> x, v, n, clean;
    std::vector<float> mask;
    Buffer x_buffer, v_buffer, n_buffer, clean_buffer, mask_buffer;
};

Inputs make_inputs(runtime::Gpu& gpu) {
    Inputs in;
    in.x = test::normal_f16(kCount, 0.0f, 1.0f, 11);
    in.v = test::normal_f16(kCount, 0.0f, 1.0f, 12);
    in.n = test::normal_f16(kCount, 0.0f, 1.0f, 13);
    in.clean = test::normal_f16(kCount, 0.0f, 1.0f, 14);
    in.mask = mask_values();
    in.x_buffer = upload(gpu, in.x, "x");
    in.v_buffer = upload(gpu, in.v, "v");
    in.n_buffer = upload(gpu, in.n, "n");
    in.clean_buffer = upload(gpu, in.clean, "clean");
    in.mask_buffer = upload(gpu, in.mask, "mask");
    return in;
}

double at(const std::vector<_Float16>& values, std::size_t i) {
    return static_cast<double>(values[i]);
}

// A step's ancestral scalars with each operation rounded to FP32 and nothing fused.
#pragma clang fp contract(off)
struct Scalars {
    float keep, take, scale, renoise;
};

Scalars fp32_scalars(float sigma, float sigma_next) {
    const float downstep_ratio = 1.0f + (sigma_next / sigma - 1.0f) * 1.0f;
    const float sigma_down = sigma_next * downstep_ratio;
    const float alpha_next = 1.0f - sigma_next;
    const float alpha_down = 1.0f - sigma_down;
    const float sigma_ratio = sigma_down / sigma;
    const float renoise_squared = sigma_next * sigma_next - sigma_down * sigma_down *
                                                                (alpha_next * alpha_next) /
                                                                (alpha_down * alpha_down + 1e-12f);
    return {sigma_ratio, 1.0f - sigma_ratio, alpha_next / (alpha_down + 1e-12f),
            std::sqrt(std::fmax(renoise_squared, 0.0f))};
}
#pragma clang fp contract(on)

// The step for element i in double, from the step's FP32 scalars.
double exact_step(const Inputs& in, std::size_t i, const StepCoefficients& step, bool masked) {
    const double m = masked ? static_cast<double>(in.mask[i / kChannels]) : 1.0;
    const double x = at(in.x, i);
    double x0 = x - m * static_cast<double>(step.sigma) * at(in.v, i);
    if (masked) {
        x0 = x0 * m + at(in.clean, i) * (1.0 - m);
    }
    if (step.kind == kernels::sampler::kStepToX0) {
        return x0;
    }
    if (step.kind == kernels::sampler::kStepEuler) {
        return x0 + static_cast<double>(step.euler_ratio) * (x - x0);
    }
    double result = static_cast<double>(step.scale) *
                        (static_cast<double>(step.keep) * x + static_cast<double>(step.take) * x0) +
                    static_cast<double>(step.renoise) * at(in.n, i);
    if (masked) {
        result = result * m + at(in.clean, i) * (1.0 - m);
    }
    return result;
}

void check_coefficients() {
    const StepCoefficients last = StepCoefficients::of(Sampler::ancestral, 0.421875f, 0.0f);
    KINOMTL_EXPECT(last.kind == kernels::sampler::kStepToX0 && !last.renoises(),
                   "a step to 0 is x0 itself and adds no noise");
    const StepCoefficients euler = StepCoefficients::of(Sampler::euler, 0.909375f, 0.725f);
    KINOMTL_EXPECT(euler.kind == kernels::sampler::kStepEuler && !euler.renoises() &&
                       euler.euler_ratio == 0.725f / 0.909375f,
                   "Euler's ratio is sigma_next / sigma");
    double worst = 0.0;
    for (const auto& schedule : {std::vector<float>(std::begin(kStage1), std::end(kStage1)),
                                 std::vector<float>(std::begin(kStage2), std::end(kStage2))}) {
        for (std::size_t s = 0; s + 2 < schedule.size(); ++s) {
            const StepCoefficients a =
                StepCoefficients::of(Sampler::ancestral, schedule[s], schedule[s + 1]);
            const Scalars mlx = fp32_scalars(schedule[s], schedule[s + 1]);
            KINOMTL_EXPECT(
                a.renoises() && a.keep == mlx.keep && a.take == mlx.take && a.scale == mlx.scale &&
                    a.renoise == mlx.renoise,
                "ancestral step " + std::to_string(schedule[s]) + "'s scalars are the FP32 ones");
            const double sigma = schedule[s], next = schedule[s + 1];
            const double down = next * next / sigma;
            const double scale = (1.0 - next) / (1.0 - down);
            const double renoise =
                std::sqrt(next * next - down * down * (1.0 - next) * (1.0 - next) /
                                            ((1.0 - down) * (1.0 - down)));
            for (const auto& [value, exact] :
                 {std::pair{a.keep, down / sigma}, std::pair{a.take, 1.0 - down / sigma},
                  std::pair{a.scale, scale}, std::pair{a.renoise, renoise}}) {
                worst = std::fmax(worst, std::fabs(static_cast<double>(value) - exact) / exact);
            }
        }
    }
    KINOMTL_EXPECT(worst <= 1e-5,
                   "the ancestral scalars lie within 1e-5 of their equations, "
                   "the largest relative error " +
                       std::to_string(worst));
    int refused = 0;
    for (const auto& [sigma, next] :
         {std::pair{0.0f, 0.0f}, std::pair{0.5f, 0.5f}, std::pair{0.5f, -0.1f},
          std::pair{std::numeric_limits<float>::infinity(), 0.5f}}) {
        try {
            StepCoefficients::of(Sampler::euler, sigma, next);
        } catch (const Error&) {
            ++refused;
        }
    }
    KINOMTL_EXPECT(refused == 4, "steps that do not descend from a positive sigma are refused");
}

void check_steps(runtime::Gpu& gpu, const kernels::SamplerKernels& kernels, const Inputs& in) {
    const kernels::Conditioned conditioned{runtime::view(in.mask_buffer, DType::f32, {kTokens}),
                                           rows(in.clean_buffer)};
    double worst = 0.0;
    std::string worst_where;
    int checked = 0;
    for (const auto& schedule : {std::vector<float>(std::begin(kStage1), std::end(kStage1)),
                                 std::vector<float>(std::begin(kStage2), std::end(kStage2))}) {
        for (std::size_t s = 0; s + 1 < schedule.size(); ++s) {
            for (const Sampler sampler : {Sampler::euler, Sampler::ancestral}) {
                for (const bool masked : {false, true}) {
                    const StepCoefficients step =
                        StepCoefficients::of(sampler, schedule[s], schedule[s + 1]);
                    const runtime::TensorView noise = rows(in.n_buffer);
                    Buffer wide = output_buffer(gpu, DType::f32);
                    Buffer narrow = output_buffer(gpu, DType::f16);
                    runtime::CommandBuffer commands = gpu.begin("sampler test step");
                    for (const Buffer* out : {&wide, &narrow}) {
                        kernels.encode_step(commands, rows(in.x_buffer), rows(in.v_buffer),
                                            step.renoises() ? &noise : nullptr, step,
                                            rows(*out, out == &wide ? DType::f32 : DType::f16),
                                            masked ? &conditioned : nullptr);
                    }
                    gpu.wait(gpu.commit(commands));
                    const auto f32 = wide.bytes().values<float>();
                    const auto f16 = narrow.bytes().values<_Float16>();
                    bool rounded = true;
                    for (std::size_t i = 0; i < kCount; ++i) {
                        const double error = std::fabs(static_cast<double>(f32[i]) -
                                                       exact_step(in, i, step, masked));
                        if (!(error <= worst)) {
                            worst = error;
                            worst_where = std::to_string(schedule[s]) + " to " +
                                          std::to_string(schedule[s + 1]) +
                                          (sampler == Sampler::euler ? " Euler" : " ancestral") +
                                          (masked ? " masked" : "") + ", element " +
                                          std::to_string(i);
                        }
                        rounded = rounded && f16[i] == static_cast<_Float16>(f32[i]);
                    }
                    KINOMTL_EXPECT(rounded, "the F16 step is its FP32 result rounded once, " +
                                                std::to_string(schedule[s]) + " to " +
                                                std::to_string(schedule[s + 1]));
                    ++checked;
                }
            }
        }
    }
    KINOMTL_EXPECT(checked == 44 && worst <= kBound,
                   "every step within 2e-6 of its equations; the largest error is " +
                       std::to_string(worst) + " at " + worst_where);
}

void check_in_place(runtime::Gpu& gpu, const kernels::SamplerKernels& kernels, const Inputs& in) {
    const StepCoefficients step = StepCoefficients::of(Sampler::ancestral, 0.725f, 0.421875f);
    Buffer separate = output_buffer(gpu, DType::f16);
    Buffer latent = upload(gpu, in.x, "in-place latent");
    const runtime::TensorView noise = rows(in.n_buffer);
    runtime::CommandBuffer commands = gpu.begin("sampler test in place");
    kernels.encode_step(commands, rows(in.x_buffer), rows(in.v_buffer), &noise, step,
                        rows(separate));
    kernels.encode_step(commands, rows(latent), rows(in.v_buffer), &noise, step, rows(latent));
    gpu.wait(gpu.commit(commands));
    KINOMTL_EXPECT(std::ranges::equal(separate.bytes().read().first(kCount * 2),
                                      latent.bytes().read().first(kCount * 2)),
                   "a step written over its latent gives the step's result");
}

void check_noising(runtime::Gpu& gpu, const kernels::SamplerKernels& kernels, const Inputs& in) {
    const kernels::Conditioned conditioned{runtime::view(in.mask_buffer, DType::f32, {kTokens}),
                                           rows(in.clean_buffer)};
    double worst = 0.0;
    for (const float scale : {1.0f, 0.909375f}) {
        for (const bool masked : {false, true}) {
            Buffer wide = output_buffer(gpu, DType::f32);
            Buffer narrow = output_buffer(gpu, DType::f16);
            runtime::CommandBuffer commands = gpu.begin("sampler test noising");
            kernels.encode_noise(commands, rows(in.x_buffer), rows(in.n_buffer), scale,
                                 rows(wide, DType::f32), masked ? &conditioned : nullptr);
            kernels.encode_noise(commands, rows(in.x_buffer), rows(in.n_buffer), scale,
                                 rows(narrow), masked ? &conditioned : nullptr);
            gpu.wait(gpu.commit(commands));
            const auto f32 = wide.bytes().values<float>();
            const auto f16 = narrow.bytes().values<_Float16>();
            bool rounded = true;
            for (std::size_t i = 0; i < kCount; ++i) {
                const double x = at(in.x, i);
                double exact = x + scale * (at(in.n, i) - x);
                if (masked) {
                    const double m = in.mask[i / kChannels];
                    exact = at(in.clean, i) + m * (exact - at(in.clean, i));
                }
                worst = std::fmax(worst, std::fabs(static_cast<double>(f32[i]) - exact));
                rounded = rounded && f16[i] == static_cast<_Float16>(f32[i]);
            }
            KINOMTL_EXPECT(rounded, "noised F16 values are the FP32 values rounded once");
        }
    }
    KINOMTL_EXPECT(worst <= kBound, "noising within 2e-6 of its equation; the largest error is " +
                                        std::to_string(worst));

    // Stage 1 noises an all-zero latent to sigma 1: the latent becomes the noise exactly.
    Buffer zeros = output_buffer(gpu, DType::f16);
    std::ranges::fill(zeros.bytes().write(), std::byte{0});
    runtime::CommandBuffer commands = gpu.begin("sampler test noising zeros");
    kernels.encode_noise(commands, rows(zeros), rows(in.n_buffer), 1.0f, rows(zeros));
    gpu.wait(gpu.commit(commands));
    KINOMTL_EXPECT(std::ranges::equal(zeros.bytes().read().first(kCount * 2),
                                      std::as_bytes(std::span(in.n)).first(kCount * 2)),
                   "a zero latent noised to 1 is its noise");
}

void check_refusals(runtime::Gpu& gpu, const kernels::SamplerKernels& kernels, const Inputs& in) {
    const StepCoefficients ancestral = StepCoefficients::of(Sampler::ancestral, 0.725f, 0.5f);
    const StepCoefficients euler = StepCoefficients::of(Sampler::euler, 0.725f, 0.5f);
    const runtime::TensorView noise = rows(in.n_buffer);
    Buffer out = output_buffer(gpu, DType::f16);
    const runtime::TensorView short_rows =
        runtime::view(in.v_buffer, DType::f16, {kTokens - 1, kChannels});
    int refused = 0;
    const auto attempt = [&](auto&& encode) {
        runtime::CommandBuffer commands = gpu.begin("sampler test refusal");
        try {
            encode(commands);
        } catch (const Error&) {
            ++refused;
        }
    };
    attempt([&](runtime::CommandBuffer& c) {
        kernels.encode_step(c, rows(in.x_buffer), rows(in.v_buffer), nullptr, ancestral, rows(out));
    });
    attempt([&](runtime::CommandBuffer& c) {
        kernels.encode_step(c, rows(in.x_buffer), rows(in.v_buffer), &noise, euler, rows(out));
    });
    attempt([&](runtime::CommandBuffer& c) {
        kernels.encode_step(c, rows(in.x_buffer), short_rows, nullptr, euler, rows(out));
    });
    attempt([&](runtime::CommandBuffer& c) {
        kernels.encode_noise(c, rows(in.x_buffer), short_rows, 0.5f, rows(out));
    });
    attempt([&](runtime::CommandBuffer& c) {
        kernels.encode_step(c, runtime::view(in.x_buffer, DType::f16, {kCount}), rows(in.v_buffer),
                            nullptr, euler, rows(out));
    });
    KINOMTL_EXPECT(refused == 5, "missing or extra noise and mismatched shapes are refused, " +
                                     std::to_string(refused) + " of 5");
}

void check_alignment_refusals(runtime::Gpu& gpu, const kernels::SamplerKernels& kernels) {
    Buffer storage =
        gpu.new_buffer(512, Storage::shared, Residency::activations, "sampler alignment storage");
    const auto view = [&](DType dtype, std::size_t offset) {
        return runtime::view(storage, dtype, {2, 8}, offset);
    };
    struct Streams {
        runtime::TensorView latent, noise, velocity, output;
        kernels::Conditioned conditioned;
    };
    // The half4 streams need only eight-byte alignment; the scalar mask needs only four.
    const Streams valid{view(DType::f16, 8),
                        view(DType::f16, 72),
                        view(DType::f16, 136),
                        view(DType::f16, 328),
                        {runtime::view(storage, DType::f32, {2}, 260), view(DType::f16, 200)}};
    const StepCoefficients step = StepCoefficients::of(Sampler::ancestral, 0.725f, 0.5f);
    const auto refused = [&](const Streams& streams, bool noising) {
        // Drop every command buffer without submission, whether encode refuses or admits it.
        runtime::CommandBuffer commands = gpu.begin("sampler alignment refusal");
        try {
            if (noising) {
                kernels.encode_noise(commands, streams.latent, streams.noise, 0.5f, streams.output,
                                     &streams.conditioned);
            } else {
                kernels.encode_step(commands, streams.latent, streams.velocity, &streams.noise,
                                    step, streams.output, &streams.conditioned);
            }
        } catch (const Error&) {
            return true;
        }
        return false;
    };
    for (const bool noising : {false, true}) {
        const std::string operation = noising ? "noising" : "step";
        Streams bad = valid;
        bad.latent = view(DType::f16, 12);
        KINOMTL_EXPECT(refused(bad, noising), operation + ": latent needs half4 alignment");
        bad = valid;
        bad.noise = view(DType::f16, 76);
        KINOMTL_EXPECT(refused(bad, noising), operation + ": noise needs half4 alignment");
        if (!noising) {
            bad = valid;
            bad.velocity = view(DType::f16, 140);
            KINOMTL_EXPECT(refused(bad, noising), "step: velocity needs half4 alignment");
        }
        bad = valid;
        bad.conditioned.clean = view(DType::f16, 204);
        KINOMTL_EXPECT(refused(bad, noising), operation + ": clean latent needs half4 alignment");
        bad = valid;
        bad.conditioned.mask = runtime::view(storage, DType::f32, {2}, 262);
        KINOMTL_EXPECT(refused(bad, noising), operation + ": scalar mask needs F32 alignment");
        for (const DType dtype : {DType::f16, DType::f32}) {
            Streams output = valid;
            const std::size_t offset = dtype == DType::f16 ? 328 : 320;
            output.output = view(dtype, offset);
            const std::string label = operation + ": " + std::string(runtime::dtype_name(dtype));
            KINOMTL_EXPECT(!refused(output, noising), label + " aligned output is admitted");
            output.output = view(dtype, offset + 2 * runtime::dtype_size(dtype));
            KINOMTL_EXPECT(refused(output, noising), label + " output needs vector alignment");
        }
    }
}

}  // namespace

int main() {
    return test::run("sampler", [] {
        runtime::Gpu gpu;
        const kernels::SamplerKernels kernels(gpu);
        const Inputs in = make_inputs(gpu);
        check_coefficients();
        check_steps(gpu, kernels, in);
        check_in_place(gpu, kernels, in);
        check_noising(gpu, kernels, in);
        check_refusals(gpu, kernels, in);
        check_alignment_refusals(gpu, kernels);
    });
}
