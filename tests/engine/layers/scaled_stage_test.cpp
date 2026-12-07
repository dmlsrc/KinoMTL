// The scaled stage (scaled_stage.hpp) on small checkpoints written here. An E4M3 tensor with its
// F32 scale and a static input scale, an E5M2 tensor without a scale, an E4M3 tensor with a BF16
// scale, and BF16 and F32 tensors beside them: each F8 tensor is given as staged, every byte, with
// its scale as a value (1 without one), and never viewed; a scale is read with its tensor when
// the selection names the tensor alone; the input scale is not read; other tensors view as
// staged. Nothing views before a started read finishes, and a later read replaces the one before.
// A scale of another shape or type, and a scale of a tensor that is not F8, are refused with their
// names.
#include "engine/layers/scaled_stage.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;
using runtime::TensorData;
using test::thrown;

constexpr float kScale = 0.00136566162109375f;  // an FP8 checkpoint's median weight scale

template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

// Whether `tensor` is F8 of `format` holding `bytes`, every one, with `scale`.
bool staged(const std::optional<runtime::ScaledTensor>& tensor, DType format,
            const std::vector<std::uint8_t>& bytes, float scale) {
    if (!tensor || tensor->values.dtype != format || tensor->scale != scale ||
        tensor->values.numel() != static_cast<std::int64_t>(bytes.size())) {
        return false;
    }
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (tensor->values.host.load<std::uint8_t>(i) != bytes[i]) {
            return false;
        }
    }
    return true;
}

void check_scaled(runtime::Gpu& gpu, const test::TemporaryDirectory& directory) {
    std::vector<std::uint8_t> bytes(256);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(i);
    }
    const std::vector<float> scale = {kScale};
    const std::vector<float> input_scale = {0.25f};
    const std::vector<std::uint16_t> half_scale = {std::bit_cast<std::uint32_t>(0.5f) >> 16};
    const std::vector<std::uint16_t> plain = {0x3F80, 0x4000, 0xBF80, 0x0000};  // BF16 1, 2, -1, 0
    const std::vector<float> bias = {0.5f, -0.5f, 1.5f, 2.5f};
    const TensorData tensors[] = {
        {"a.weight", DType::f8_e4m3, {16, 16}, bytes_of(bytes)},
        {"a.weight_scale", DType::f32, {}, bytes_of(scale)},
        {"a.input_scale", DType::f32, {}, bytes_of(input_scale)},
        {"b.weight", DType::f8_e5m2, {2, 128}, bytes_of(bytes)},
        {"g.weight", DType::f8_e4m3, {256}, bytes_of(bytes)},
        {"g.weight_scale", DType::bf16, {}, bytes_of(half_scale)},
        {"c.weight", DType::bf16, {2, 2}, bytes_of(plain)},
        {"c.bias", DType::f32, {4}, bytes_of(bias)},
    };
    const std::filesystem::path path = directory.path / "f8.safetensors";
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    layers::ScaledStage stage(gpu, file, runtime::Residency::activations);

    // The selection names no scale: each F8 tensor's own comes with it, the input scale does not.
    stage.read([](const runtime::TensorInfo& t) { return !t.name.ends_with("_scale"); });
    KINOMTL_EXPECT(staged(stage.scaled("a.weight"), DType::f8_e4m3, bytes, kScale),
                   "an E4M3 tensor is given as staged with its F32 scale");
    KINOMTL_EXPECT(staged(stage.scaled("b.weight"), DType::f8_e5m2, bytes, 1.0f),
                   "an E5M2 tensor without a scale is given with scale 1");
    KINOMTL_EXPECT(staged(stage.scaled("g.weight"), DType::f8_e4m3, bytes, 0.5f),
                   "a BF16 scale is given as its value");
    KINOMTL_EXPECT(
        stage.scaled("a.weight")
            ->values.same_shape(runtime::view(
                runtime::shared_buffer(gpu, 256, runtime::Residency::activations, "shape"),
                DType::f8_e4m3, {16, 16})),
        "an F8 tensor keeps its shape");
    const std::string viewed = thrown([&] { (void)stage.view("a.weight"); });
    KINOMTL_EXPECT(viewed.contains("a.weight is F8, which this stage gives with its scale"),
                   "an F8 tensor is not viewed: " + viewed);
    const runtime::TensorView staged_scale = stage.view("a.weight_scale");
    KINOMTL_EXPECT(staged_scale.dtype == DType::f32 && runtime::read_floats(staged_scale) == scale,
                   "the scale is staged with its tensor and views as staged");
    const runtime::TensorView matrix = stage.view("c.weight");
    KINOMTL_EXPECT(!stage.scaled("c.weight") && matrix.dtype == DType::bf16 &&
                       matrix.host.load<std::uint16_t>(2) == 0xBF80,
                   "a BF16 tensor is not scaled and views as staged");
    KINOMTL_EXPECT(runtime::read_floats(stage.view("c.bias")) == bias,
                   "an F32 tensor views as staged");
    KINOMTL_EXPECT(thrown([&] { (void)stage.view("a.input_scale"); }) != "none",
                   "the input scale is read by nothing");

    // A started read views nothing until it finishes, and replaces the read before.
    stage.start([](const runtime::TensorInfo& t) { return t.name.starts_with("c."); });
    KINOMTL_EXPECT(thrown([&] { (void)stage.view("c.weight"); }) != "none",
                   "nothing views before the read finishes");
    stage.finish();
    KINOMTL_EXPECT(stage.view("c.weight").dtype == DType::bf16 && !stage.scaled("a.weight") &&
                       thrown([&] { (void)stage.view("a.weight"); }) != "none",
                   "the finished read's tensors view, and none of the read before");
}

// A file holding `tensors`, read whole through a scaled stage: what the read throws, or "none".
std::string read_whole(runtime::Gpu& gpu, const test::TemporaryDirectory& directory,
                       std::string_view name, std::span<const TensorData> tensors) {
    const std::filesystem::path path = directory.path / name;
    runtime::write_safetensors(path, nullptr, tensors);
    const runtime::SafetensorsFile file(path);
    layers::ScaledStage stage(gpu, file, runtime::Residency::activations);
    return thrown([&] { stage.read([](const runtime::TensorInfo&) { return true; }); });
}

void check_refusals(runtime::Gpu& gpu, const test::TemporaryDirectory& directory) {
    const std::vector<std::uint8_t> bytes = {0x38, 0x40, 0xB8, 0x00};  // E4M3 1, 2, -1, 0
    const std::vector<float> one = {0.5f};
    const std::vector<std::int32_t> integer = {2};
    const std::vector<std::uint16_t> plain = {0x3F80, 0x4000, 0xBF80, 0x0000};
    {
        const TensorData tensors[] = {{"d.weight", DType::f8_e4m3, {4}, bytes_of(bytes)},
                                      {"d.weight_scale", DType::f32, {1}, bytes_of(one)}};
        const std::string problem = read_whole(gpu, directory, "d.safetensors", tensors);
        KINOMTL_EXPECT(problem.contains("d.weight_scale: an F8 tensor's scale must be one F32, "
                                        "F16 or BF16 value, not F32 [1]"),
                       "a scale of one value in a vector is refused: " + problem);
    }
    {
        const TensorData tensors[] = {{"f.weight", DType::f8_e4m3, {4}, bytes_of(bytes)},
                                      {"f.weight_scale", DType::i32, {}, bytes_of(integer)}};
        const std::string problem = read_whole(gpu, directory, "f.safetensors", tensors);
        KINOMTL_EXPECT(problem.contains("f.weight_scale: an F8 tensor's scale must be one F32, "
                                        "F16 or BF16 value, not I32"),
                       "an integer scale is refused: " + problem);
    }
    {
        const TensorData tensors[] = {{"e.weight", DType::bf16, {4}, bytes_of(plain)},
                                      {"e.weight_scale", DType::f32, {}, bytes_of(one)}};
        const std::string problem = read_whole(gpu, directory, "e.safetensors", tensors);
        KINOMTL_EXPECT(
            problem.contains("e.weight_scale: a scale of e.weight, which is BF16, not F8"),
            "a scale of a BF16 tensor is refused: " + problem);
    }
}

}  // namespace

int main() {
    return kinomtl::test::run("scaled_stage", [] {
        runtime::Gpu gpu;
        const test::TemporaryDirectory directory;
        check_scaled(gpu, directory);
        check_refusals(gpu, directory);
    });
}
