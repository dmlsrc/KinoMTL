#include "engine/models/ltx2/frame_writer.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "engine/media/video_writer.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/version.hpp"

namespace kinomtl::ltx2 {

FrameWriter open_frame_writer(runtime::Gpu& gpu, const FrameOutputs& outputs) {
    if (outputs.hdr && !outputs.pngs.empty()) {
        throw Error(
            "PNG frames would show an HDR run's codes as SDR; it writes EXR frames instead");
    }
    if (outputs.hdr && outputs.hdr->exr.empty() &&
        (!outputs.hdr->heic.empty() || outputs.video.empty())) {
        throw Error("an HDR run needs a directory for its EXR frames");
    }
    std::unique_ptr<runtime::SafetensorsWriter> file;
    if (!outputs.frames.empty()) {
        const runtime::SafetensorsWriter::Entry entries[] = {
            {"frames", runtime::DType::f16, {outputs.count, outputs.height, outputs.width, 3}}};
        std::map<std::string, std::string, std::less<>> metadata{
            {"producer", std::string("kinomtl ") + version()},
            {"decoder", outputs.decoder},
            {"range", "[-1, 1]"},
            {"layout", "frames, height, width, RGB"}};
        metadata.insert(outputs.metadata.begin(), outputs.metadata.end());
        file = std::make_unique<runtime::SafetensorsWriter>(outputs.frames, outputs.leftovers,
                                                            entries, std::move(metadata));
    }
    std::unique_ptr<media::VideoWriter> video;
    if (!outputs.video.empty()) {
        std::optional<kernels::HdrWorking> hlg;
        if (outputs.hdr) {
            hlg = outputs.hdr->working;
        }
        video = std::make_unique<media::VideoWriter>(
            gpu, outputs.video, outputs.leftovers, outputs.width, outputs.height, outputs.rate,
            outputs.audio, outputs.quality.value_or(media::kDefaultVideoQuality), hlg);
    }
    std::unique_ptr<media::PngSequence> pngs;
    if (!outputs.pngs.empty()) {
        pngs = std::make_unique<media::PngSequence>(outputs.pngs, outputs.leftovers, outputs.width,
                                                    outputs.height, outputs.count, outputs.rate);
    }
    std::unique_ptr<media::HdrFrames> exr;
    std::unique_ptr<media::HdrFrames> heic;
    if (outputs.hdr) {
        const HdrOutputs& hdr = *outputs.hdr;
        if (!hdr.exr.empty()) {
            exr = std::make_unique<media::HdrFrames>(
                gpu, media::HdrFrames::Format::exr, hdr.exr, outputs.leftovers, outputs.width,
                outputs.height, outputs.count, outputs.rate, hdr.working, hdr.authoring);
        }
        if (!hdr.heic.empty()) {
            heic = std::make_unique<media::HdrFrames>(
                gpu, media::HdrFrames::Format::heic, hdr.heic, outputs.leftovers, outputs.width,
                outputs.height, outputs.count, outputs.rate, hdr.working, hdr.authoring);
        }
    }
    return FrameWriter(gpu, std::move(file), std::move(video), std::move(pngs), std::move(exr),
                       std::move(heic));
}

FrameWriter::FrameWriter(runtime::Gpu& gpu, std::unique_ptr<runtime::SafetensorsWriter> file,
                         std::unique_ptr<media::VideoWriter> video,
                         std::unique_ptr<media::PngSequence> pngs,
                         std::unique_ptr<media::HdrFrames> exr,
                         std::unique_ptr<media::HdrFrames> heic)
    : gpu_(gpu),
      file_(std::move(file)),
      video_(std::move(video)),
      pngs_(std::move(pngs)),
      exr_(std::move(exr)),
      heic_(std::move(heic)) {}

void FrameWriter::consume(const runtime::TensorView& frames, std::int64_t first_frame) {
    if (first_frame != written_) {
        throw Error("frames arrived out of order: " + std::to_string(first_frame) + " after " +
                    std::to_string(written_));
    }
    peak_ = std::max(peak_, gpu_.allocated_size());
    if (file_) {
        file_->write(frames.host.subspan(0, frames.nbytes()).read());
    }
    if (video_) {
        video_->append(frames);
    }
    if (pngs_) {
        pngs_->append(frames);
    }
    if (exr_) {
        exr_->append(frames);
    }
    if (heic_) {
        heic_->append(frames);
    }
    written_ += frames.dim(0);
}

void FrameWriter::finish() {
    if (file_) {
        file_->finish();
    }
    if (exr_ == nullptr && heic_ == nullptr) {
        if (video_) {
            video_->finish();
        }
        if (pngs_) {
            pngs_->finish();
        }
        return;
    }
    if (pngs_) {
        pngs_->finish();
    }
    // An HDR run's outputs appear together once every one is complete, or none of them.
    std::vector<StagedFile*> staged;
    for (media::HdrFrames* frames : {exr_.get(), heic_.get()}) {
        if (frames != nullptr) {
            frames->complete();
            staged.push_back(&frames->staged());
        }
    }
    if (video_) {
        video_->complete();
        staged.push_back(&video_->staged());
    }
    StagedFile::publish_all(staged);
}

}  // namespace kinomtl::ltx2
