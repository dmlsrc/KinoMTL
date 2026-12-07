// What an LTX run reports: each step's times, the prompt's encoding, and the run as a whole.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/prompt_weights.hpp"
#include "kinomtl/ltx2/stations.hpp"
#include "kinomtl/onset.hpp"

namespace kinomtl::ltx2 {

// A step's temporal coherence (coherence.hpp): its tau, and each block's cross-frame intensity
// and the gain it gave, in block order.
struct CoherenceGains {
    double tau = 0.0;
    std::vector<float> cfi;
    std::vector<float> gains;
};

// One step's times: from its first encode to its finite check, and on the GPU; and, for a step
// that ran temporal coherence, its gains.
struct StepTiming {
    double wall_seconds = 0.0;
    double gpu_seconds = 0.0;
    double adapter_gpu_seconds = 0.0;  // subset of GPU time in queued adapter fusion commands
    double bind_host_seconds = 0.0;
    // Host binding and GPU busy intervals belong to this step. Their summed duration beyond
    // its elapsed wall time is a lower bound on overlap, without assuming matching clock epochs.
    double bind_overlap_lower_bound_seconds = 0.0;
    std::optional<CoherenceGains> coherence = std::nullopt;
    // Where the step ran: its chunk's index, 0 in a run of one pass; and its stage's attempt, 0
    // for the first and 1 for the AdaIN guard's retry of stage 2. Each chunk and attempt runs its
    // stage's whole schedule, in order.
    std::int64_t chunk = 0;
    std::int64_t attempt = 0;
};

// Where a forward's time went.
struct GemmaReport {
    std::int64_t tokens = 0;
    double seconds = 0.0;          // the whole forward, embedding to the last state
    double read_seconds = 0.0;     // reading layers' tensors into the stages
    double wait_seconds = 0.0;     // waiting for the GPU to free a stage
    double bind_seconds = 0.0;     // binding layers: norm weights copied, linears encoded
    std::size_t staged_bytes = 0;  // read into the stages over the forward
};

struct TextEncoderReport {
    // Reading and binding weights: the registers, then each encoding's projection halves and
    // connector blocks, streamed as it runs them.
    double bind_seconds = 0.0;
    double encode_seconds = 0.0;   // the last encoding, its reads and binds included
    std::size_t weight_bytes = 0;  // what the last encoding bound, a half or two blocks at a time
};

// A weighted phrase of an encoded prompt (prompt_weights.hpp): its text, its weight, its streams
// and the context rows [first_row, end_row) its tokens fill, an empty range when the cut to the
// most tokens left all of them out.
struct PromptWeightReport {
    std::string phrase;
    double weight = 0.0;
    WeightedStreams streams = WeightedStreams::both;
    std::int64_t first_row = 0;
    std::int64_t end_row = 0;
};

struct PromptReport {
    std::int64_t tokens = 0;
    // The prompt's weighted phrases, when the run reads prompt weights and it has any.
    std::vector<PromptWeightReport> weights;
    double tokenize_seconds = 0.0;  // reading the tokenizer, its derivation and the encoding
    std::string gemma_name;         // "Gemma 3" or "Gemma 4"
    GemmaReport gemma;
    TextEncoderReport encoder;
    double seconds = 0.0;  // all of it, binds included
};

// An automatic duration: LTX-2.5's duration head's prediction for the prompt and the frames it
// gives at the run's frame rate within the bounds.
struct DurationReport {
    std::string head;          // the head's file
    double log_seconds = 0.0;  // the head's output
    double seconds = 0.0;      // its exponential
    double min_seconds = 0.0;  // the bounds
    double max_seconds = 0.0;
    std::int64_t frames = 0;
    bool clamped = false;      // the seconds lay outside the bounds
    bool outside = false;      // the bounds held no 8k + 1 count, so the nearer lies outside them
    double run_seconds = 0.0;  // the head's load and its prediction
};

// A refiner's stage (refiner.hpp): the transformer that ran it, where its text came from, and its
// times.
struct RefinerReport {
    std::string transformer;  // its files
    std::string generation;   // "LTX-2.3" or "LTX-2.5"
    // "station", its own text station; "encoded", its own prompt encoded with its text encoder
    // and connectors; "run", the run's own text conditioning.
    std::string text_source;
    std::optional<PromptReport> prompt;  // its prompt's encoding
    double text_seconds = 0.0;           // encoding its prompt, or reading its station
    std::int64_t context_rows = 0;
    // "frozen", "refined" or "isolated", the run's audio in its stage as it ran (RefinerAudio): a
    // run without audio runs isolated. The same as the run's stage2_audio.
    std::string audio;
    // Its global weights bound and block 0 read; its blocks bind through its stage's first step.
    double bind_seconds = 0.0;
    std::size_t weight_bytes = 0;
};

// Stage 2's restyle of the upscaled latent toward the stage-1 latent's per-channel statistics
// (GenerateRequest::adain, adain.hpp): the shared push's factor it ran at, given or picked, and its
// time; the gap, the largest change of a channel's mean and its channel and the mean change, and
// the range of the per-channel std ratios, reference over latent (over a chunked run's chunks,
// the largest change, the mean of their mean changes and the widest range).
struct AdainReport {
    double factor = 0.0;
    double seconds = 0.0;
    double largest_mean_shift = 0.0;
    std::int64_t largest_mean_shift_channel = 0;
    double mean_mean_shift = 0.0;
    // The deviation's scales over the channels, stage 1's over the upscaled latent's: unset for a
    // run that restyles nothing and only reads the gauge, which measures the channel means alone.
    std::optional<double> smallest_scale;
    std::optional<double> largest_scale;
    // The other parts: the spread's factor, unset when it followed the shared push's; and the
    // region levels' strength and window.
    std::optional<double> spread;
    double region = 0.0;
    std::int64_t region_window = 0;
    // Whether auto picked the factor, and what held it: "floor", "cap", "flat", or empty; and the
    // reading auto aimed the final at, or a guard's retry, unset for a factor given.
    bool automatic = false;
    std::string limit;
    std::optional<double> target;
    // The gauge's readings, for a run with a gauge: the upscaled latent's and the stage-1
    // latent's (a chunked run's pooled over its chunks, each chunk's channel means weighted by its
    // tokens); the start's, the upscaled latent after the shared push, which moves its channel
    // means; the final's that the calibration predicts; and the final's, as stage 2 left it.
    struct Gauge {
        double upscaled = 0.0;
        double stage1 = 0.0;
        double start = 0.0;
        double predicted = 0.0;
        std::optional<double> final;
    };
    std::optional<Gauge> gauge;
    // The guard: the reading past which it acted, the calibration's warning level raised by the
    // region levels' share, unset when none is known; and what it did: "within" the level,
    // "warned", "retried", "kept" (past the level with no lower push to retry at), "unread" (no
    // level), or "off". After a retry, the first attempt's factor and readings, the report's
    // being the retry's.
    std::optional<double> warning_level;
    std::string guard;
    struct Attempt {
        double factor = 0.0;
        double start = 0.0;
        double final = 0.0;
    };
    std::optional<Attempt> first;
    // Anchored AdaIN's (AdainRequest::anchored, plan_anchored), for a run that asked for it, whose
    // factor above is its tokens' mean factor and whose gauge's start is the start stage 2 refines,
    // a map's measured from it and one factor's from the statistics, as auto's: its detail; its
    // background, "draft", "auto" or "factor", and the factor it resolved to; its fallback, "auto"
    // or "off"; its decision, "pushed", "fallback" (restyled as auto, for the reason
    // `fallback_reason` names: "floor", auto held at its floor, or "forecast", anchored's own start
    // forecasting a final past the warning level), "flat" (a stage-1 latent that reads no higher
    // than the upscaled one) or "background" (a texture factor no higher than the background's);
    // auto's factor for the run and what held it, "floor", "cap", "flat" or empty; the texture's
    // factor where the decision computed it; for a texture map, the gate's mean over the tokens and
    // the shares of tokens whose gate is above 0 and is 1, full weight; for a start of anchored's
    // own, its map's or its one factor's, that start's reading and the final forecast from it,
    // offset + slope x start; the tokens' mean factor; and the maps' GPU time, the texture
    // estimate's through the map's means, over the chunks, 0 without a map.
    struct Anchored {
        double detail = 0.0;
        std::string background;
        double background_factor = 0.0;
        std::string fallback;
        std::string decision;
        std::string fallback_reason;
        double auto_factor = 0.0;
        std::string auto_limit;
        std::optional<double> texture_factor;
        std::optional<double> gate_mean;
        std::optional<double> gate_share;
        std::optional<double> gate_full_share;
        std::optional<double> anchored_start;
        std::optional<double> forecast;
        double mean_factor = 0.0;
        double map_gpu_seconds = 0.0;
    };
    std::optional<Anchored> anchored;
};

// One chunk of a chunked run (GenerateRequest::chunks): its window on the clip, in pixel frames,
// its audio latent frames, the prompt it took and its bias toward the reference image, and its
// stages' times, which the run's stage times sum.
struct ChunkReport {
    std::int64_t frames = 0;
    std::int64_t start = 0;
    std::int64_t carried_in = 0;
    std::int64_t blend_out = 0;
    std::int64_t audio_frames = 0;
    std::int64_t audio_carried_in = 0;
    std::size_t prompt = 0;  // 0 for the run's prompt, k for the k-th chunk prompt
    double reference_attention_bias = 0.0;
    double stage1_seconds = 0.0;
    double stage2_seconds = 0.0;
    // Stage 2's exposure kept (ChunkExposure::keep): each new latent frame's shift, the mean over
    // channels of its magnitude, in order; empty for the first chunk and with the exposure off.
    std::vector<double> exposure_shift;
};

struct GenerateReport {
    std::vector<AdapterReceipt> adapters;
    // The placements actual stages used. The record indexes GenerateRequest::images in author
    // order, with the legacy reference image following them for callers that supply it directly.
    struct ImageReceipt {
        std::size_t record = 0;
        int stage = 0;
        std::optional<std::size_t> chunk = std::nullopt;
        std::int64_t frame = 0;
        bool each_chunk = false;
        bool last = false;
        bool anchor = false;
        double strength = 1.0;
        double attention_bias = 0.0;
    };
    std::vector<ImageReceipt> images;
    // A chunked run's chunks, in order, and how it decoded them; empty for a run of one pass.
    std::vector<ChunkReport> chunks;
    std::string chunk_decode;
    // A chunked run's stage-2 exposure, "keep" or "off" (chunk_exposure_name), as it ran or, for a
    // draft or a decode, as the run resolved it, which a restart replays; empty for a run of one
    // pass.
    std::string chunk_exposure;
    // Where stage 2's start came from: "computed", the upscaler's latent restyled by AdaIN, or
    // "supplied", read from a file (GenerateRequest::stage2_start); empty for a run without a stage
    // 2.
    std::string stage2_start;
    std::string generation;      // "LTX-2.3" or "LTX-2.5"
    std::string stage1_sampler;  // "deterministic" or "ancestral"
    std::string stage2_sampler;
    bool rank26_feed_forward = false;
    bool rank26_projections = false;
    bool stream_transformer = false;       // every block bound in every step
    std::int64_t stage1_video_tokens = 0;  // the stage's stream, appended conditions included
    std::int64_t stage2_video_tokens = 0;
    std::int64_t audio_tokens = 0;
    std::int64_t context_rows = 0;

    double text_seconds = 0.0;           // encoding the prompt, or reading the text station
    double images_seconds = 0.0;         // decoding the images and encoding them at both stages
    double reference_seconds = 0.0;      // decoding and encoding the reference at selected stages
    std::optional<PromptReport> prompt;  // a prompt's encoding
    // A refiner's stage 2, when one ran; the stage's steps and time are stage 2's below.
    std::optional<RefinerReport> refiner;
    // Stage 2's restyle of its upscaled latent, when it ran.
    std::optional<AdainReport> adain;
    // The run's audio in stage 2 as it ran, whatever ran it: "frozen", "refined" or "isolated",
    // isolated in a run without audio; empty for a run without a stage 2.
    std::string stage2_audio;
    // The run's transformer's global weights, and reading block 0's tensors (a refiner's are
    // refiner->bind_seconds): the blocks bind through stage 1's first step
    // (models/ltx2/streamed_bind.hpp), whose time includes theirs, or with stream_transformer
    // through every step.
    double bind_seconds = 0.0;
    std::size_t weight_bytes = 0;  // the globals and every block's storage, or one block's
    // The CPU's time over the blocks' binds: reading their tensors, waiting for the GPU to finish
    // with a stage, and binding.
    double block_read_seconds = 0.0;
    double block_wait_seconds = 0.0;
    double block_bind_seconds = 0.0;
    double adapter_prepare_seconds = 0.0;  // CPU factor copies and fusion buffer preparation
    double adapter_encode_seconds = 0.0;   // CPU encoding/submission, including pipeline setup
    std::size_t activation_bytes = 0;
    double stage1_seconds = 0.0;
    double upscale_seconds = 0.0;
    double stage2_seconds = 0.0;
    double audio_seconds = 0.0;  // audio VAE decoder and vocoder, with their binds
    // The video decoder's bind and decode, and the HEVC encode; a frozen video file's mux.
    double video_seconds = 0.0;
    double total_seconds = 0.0;
    std::vector<StepTiming> stage1_steps;
    std::vector<StepTiming> stage2_steps;
    std::size_t decode_tiles = 0;
    // The diffusion video decoder's, when it decoded the video: its tile plan, decoded frames per
    // temporal tile and their overlap and pixels per spatial tile and theirs (0 for none), its
    // tiles along time, rows and columns, and where its noise stream ended.
    struct DiffusionDecode {
        std::int64_t tile_frames = 0;
        std::int64_t overlap_frames = 0;
        std::int64_t tile_pixels = 0;
        std::int64_t overlap_pixels = 0;
        std::size_t temporal_tiles = 0;
        std::size_t row_tiles = 0;
        std::size_t column_tiles = 0;
        NoiseState noise;
    };
    std::optional<DiffusionDecode> diffusion_decode;
    std::int64_t audio_samples = 0;
    int audio_channels = 0;
    int audio_sample_rate = 0;
    OnsetResult onset;
    std::uint64_t peak_footprint = 0;
    // The receipts a run log keeps: the transformer file's model_version, when it names one; the
    // generated keyframes' pixel frames; the initial noise stream where the run left it, or for a
    // decode restart where its station records it, none for one that predates the record; and
    // each ancestral stage's.
    std::string model_version;
    std::vector<std::int64_t> keyframe_frames;
    std::optional<NoiseState> initial_noise;
    std::optional<NoiseState> stage_noise[2];
    // The frame rate the video positions count time at: the run's, or an LTX-2.5 conversion's
    // kHdrConversionPositionFps when the run's is higher.
    double position_fps = 0.0;
    // A reference block in a stage's stream: the stage, the video, the strength, the latent
    // [1, C, F, H, W] and the stream's tokens. A chunked SDR run reports each window's block.
    struct ReferenceReceipt {
        int stage = 0;
        std::string path;
        double strength = 1.0;
        std::array<std::int64_t, 5> latent_shape{};
        std::int64_t base_tokens = 0;
        std::int64_t reference_tokens = 0;
        std::int64_t total_tokens = 0;
        std::optional<std::size_t> chunk;  // zero-based in a chunked run
        ReferenceFit fit = ReferenceFit::pad;
        ReferenceFilter filter = ReferenceFilter::bilinear;
    };
    std::vector<ReferenceReceipt> references;        // SDR-to-HDR conversion
    std::vector<ReferenceReceipt> reference_videos;  // SDR video guidance
};

}  // namespace kinomtl::ltx2
