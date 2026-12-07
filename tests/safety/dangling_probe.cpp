// Views the build refuses (dangling_views.cmake): each line marked "dangles" keeps a view of an
// owner that dies at the end of its statement, which [[clang::lifetimebound]] on the owner's
// accessor turns into an error. The last line uses its view within the statement, which is fine.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

#include "engine/media/image_reader.hpp"
#include "engine/models/ltx2/audio_decode.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/process.hpp"
#include "engine/runtime/safetensors.hpp"
#include "engine/runtime/tensor.hpp"

namespace kinomtl {

runtime::Buffer buffer();
ltx2::DecodedAudio audio();

std::size_t probe(const std::filesystem::path& path) {
    using runtime::DType;
    const std::span<const std::byte> pixels = media::read_image(path).pixels();    // dangles
    const std::span<std::byte> pages = runtime::allocate_pages(16384).bytes();     // dangles
    const runtime::HostBytes host = buffer().bytes();                              // dangles
    const runtime::TensorView view = runtime::view(buffer(), DType::f16, {4});     // dangles
    const std::span<float> samples = audio().data();                               // dangles
    const runtime::TensorInfo& info = runtime::SafetensorsFile(path).tensor("x");  // dangles
    const std::size_t fine = runtime::allocate_pages(16384).bytes().size();
    return pixels.size() + pages.size() + host.size() + view.nbytes() + samples.size() +
           info.shape.size() + fine;
}

}  // namespace kinomtl
