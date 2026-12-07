// The weight-loading path (weights.hpp): a float tensor found by its name and checked by its shape,
// a tensor of another type or shape refused by name; a linear layer's weight with its bias or
// without; weights stacked along their outputs, BF16 and F32 parts into F16, whose layer's product
// equals the parts' own layers' products side by side, bit for bit, and parts that do not fill
// the stack refused.
#include "engine/layers/weights.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/kernels/product.hpp"
#include "engine/layers/linear.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::Buffer;
using runtime::DType;
using runtime::TensorView;

// Tensors by name in shared buffers, as a stage holds them.
class Source final : public runtime::TensorSource {
   public:
    explicit Source(runtime::Gpu& gpu) : gpu_(gpu) {}

    template <class T>
    void add(const std::string& name, DType dtype, std::vector<std::int64_t> shape,
             const std::vector<T>& values) {
        Buffer buffer = gpu_.new_buffer(values.size() * sizeof(T), runtime::Storage::shared,
                                        runtime::Residency::weights, name);
        buffer.bytes().copy_from(std::as_bytes(std::span(values)).first(values.size() * sizeof(T)));
        views_[name] = runtime::view(buffer, dtype, shape);
        buffers_.push_back(std::move(buffer));
    }

    TensorView view(std::string_view name) const override {
        const auto found = views_.find(name);
        if (found == views_.end()) {
            throw Error(std::string(name) + " was not staged");
        }
        return found->second;
    }

   private:
    runtime::Gpu& gpu_;
    std::map<std::string, TensorView, std::less<>> views_;
    std::vector<Buffer> buffers_;
};

using test::thrown;

void check_lookup(const Source& source) {
    const TensorView w = layers::float_tensor(source, "w", {2, 3});
    KINOMTL_EXPECT(w.dtype == DType::f32 && w.dim(0) == 2 && w.dim(1) == 3,
                   "a float tensor found by its name and shape");
    KINOMTL_EXPECT(thrown([&] { layers::float_tensor(source, "w", {3, 2}); }) ==
                       "w must be [3, 2], not F32 [2, 3]",
                   "another shape refused, the tensor named");
    KINOMTL_EXPECT(thrown([&] { layers::float_tensor(source, "ids", {2}); }) ==
                       "ids must be BF16, F16 or F32, not I32 [2]",
                   "another type refused, the tensor named");
}

void check_linear(runtime::Gpu& gpu, const Source& source) {
    const kernels::ProductKernels kernels(gpu);
    const layers::Linear with = layers::load_linear(gpu, kernels, source, "proj", 2, 3, true);
    const layers::Linear without = layers::load_linear(gpu, kernels, source, "proj", 2, 3, false);
    KINOMTL_EXPECT(with.out_features() == 2 && with.in_features() == 3 &&
                       with.weights().bias() != 0 && without.weights().bias() == 0,
                   "a linear layer's weight, with its bias or without");
    KINOMTL_EXPECT(thrown([&] { layers::load_linear(gpu, kernels, source, "w", 2, 3, true); }) ==
                       "w.weight was not staged",
                   "a layer's tensors are NAME.weight and NAME.bias");
}

void check_stacked(runtime::Gpu& gpu) {
    const kernels::ProductKernels kernels(gpu);
    constexpr std::int64_t kIn = 64, kOut = 40, kRows = 37;
    // A gate in BF16 and an up in F32, as two checkpoints might store them.
    std::vector<std::uint16_t> gate(kOut * kIn);
    std::vector<float> up(kOut * kIn);
    const std::vector<_Float16> values = test::normal_f16(gate.size() + up.size(), 0.0f, 0.2f, 31);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(values[i]));
        gate[i] = static_cast<std::uint16_t>(bits >> 16);
        up[i] = static_cast<float>(values[gate.size() + i]);
    }
    const auto upload = [&](const auto& data, std::string_view label) {
        Buffer buffer = gpu.new_buffer(data.size() * sizeof(data[0]), runtime::Storage::shared,
                                       runtime::Residency::weights, label);
        buffer.bytes().copy_from(std::as_bytes(std::span(data)));
        return buffer;
    };
    const Buffer gate_buffer = upload(gate, "gate");
    const Buffer up_buffer = upload(up, "up");
    const TensorView parts[] = {runtime::view(gate_buffer, DType::bf16, {kOut, kIn}),
                                runtime::view(up_buffer, DType::f32, {kOut, kIn})};
    const Buffer stacked = gpu.new_buffer(2 * kOut * kIn * 2, runtime::Storage::gpu_only,
                                          runtime::Residency::weights, "stacked");
    const TensorView stacked_view = runtime::view(stacked, DType::f16, {2 * kOut, kIn});
    const layers::Linear both(gpu, kernels, stacked_view, nullptr, {}, "gate and up");
    const layers::Linear gate_layer(gpu, kernels, parts[0], nullptr, {}, "gate");
    const layers::Linear up_layer(gpu, kernels, parts[1], nullptr, {}, "up");
    const std::vector<_Float16> x = test::normal_f16(kRows * kIn, 0.0f, 1.0f, 32);
    const Buffer x_buffer = upload(x, "x");
    Buffer out_both = gpu.new_buffer(kRows * 2 * kOut * 2, runtime::Storage::shared,
                                     runtime::Residency::activations, "both");
    Buffer out_gate = gpu.new_buffer(kRows * kOut * 2, runtime::Storage::shared,
                                     runtime::Residency::activations, "gate out");
    Buffer out_up = gpu.new_buffer(kRows * kOut * 2, runtime::Storage::shared,
                                   runtime::Residency::activations, "up out");
    runtime::CommandBuffer commands = gpu.begin("stacked weights");
    layers::encode_stacked_rows(kernels, commands, parts, stacked_view);
    for (const layers::Linear* layer : {&both, &gate_layer, &up_layer}) {
        layer->prepare(commands);
    }
    const runtime::Signal input = runtime::Signal::in(x_buffer, DType::f16, kRows, kIn);
    both.encode(kernels, commands, input,
                runtime::Signal::in(out_both, DType::f16, kRows, 2 * kOut));
    gate_layer.encode(kernels, commands, input,
                      runtime::Signal::in(out_gate, DType::f16, kRows, kOut));
    up_layer.encode(kernels, commands, input, runtime::Signal::in(out_up, DType::f16, kRows, kOut));
    gpu.wait(gpu.commit(commands));
    bool same = true;
    for (std::int64_t r = 0; r < kRows; ++r) {
        for (std::int64_t n = 0; n < 2 * kOut; ++n) {
            const auto from_both = std::bit_cast<std::uint16_t>(
                out_both.bytes().load<_Float16>(static_cast<std::size_t>(r * 2 * kOut + n)));
            const Buffer& part = n < kOut ? out_gate : out_up;
            const auto from_part = std::bit_cast<std::uint16_t>(
                part.bytes().load<_Float16>(static_cast<std::size_t>(r * kOut + n % kOut)));
            same = same && from_both == from_part;
        }
    }
    KINOMTL_EXPECT(same, "the stacked layer's product is the parts' products side by side");
    const TensorView short_view = runtime::view(stacked, DType::f16, {2 * kOut - 1, kIn});
    const TensorView wide_part = runtime::view(up_buffer, DType::f32, {kOut / 2, 2 * kIn});
    runtime::CommandBuffer refused = gpu.begin("stacked weights refused");
    KINOMTL_EXPECT(thrown([&] {
                       layers::encode_stacked_rows(kernels, refused, parts, short_view);
                   }) == "the stacked weights' 80 rows must fill F16 [79, 64]" &&
                       thrown([&] {
                           const TensorView mixed[] = {parts[0], wide_part};
                           layers::encode_stacked_rows(kernels, refused, mixed, stacked_view);
                       }) == "a stacked weight must be [rows, 64], not F32 [20, 128]",
                   "parts that do not fill the stack are refused");
}

}  // namespace

int main() {
    return test::run("weights", [] {
        runtime::Gpu gpu;
        Source source(gpu);
        source.add<float>("w", DType::f32, {2, 3}, {1, 2, 3, 4, 5, 6});
        source.add<std::int32_t>("ids", DType::i32, {2}, {7, 8});
        source.add<float>("proj.weight", DType::f32, {2, 3}, {1, 0, 0, 0, 1, 0});
        source.add<float>("proj.bias", DType::f32, {2}, {0.5f, -0.5f});
        check_lookup(source);
        check_linear(gpu, source);
        check_stacked(gpu);
    });
}
