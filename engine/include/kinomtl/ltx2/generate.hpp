// LTX's two-stage distilled recipe, from a prompt encoded natively for LTX-2.5 (prompt.hpp) or a
// saved text station's prompt tensors: stage 1 at half size from pure noise in eight steps; the
// spatial upscaler; stage 2 at full size from the upscaled latent and the stage-1 audio, renoised
// to 0.909375, in three steps; then, with the transformer released, the audio decoded and vocoded
// and the video decoded into an HEVC MP4 with the audio's Apple Lossless track. Image conditions,
// when the request has them, are encoded for each stage before it runs and condition its video
// stream. Noise is the seed's torch-mps stream unless the request names MLX's keyed stream, which
// the command line (`kinomtl`, config/ltx2/options.hpp) names by default. A draft stops after
// stage 1 and decodes its latents at half size. Text to audio runs the audio half alone in one
// stage instead, into an M4A.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "kinomtl/frame_rate.hpp"
#include "kinomtl/leftovers.hpp"
#include "kinomtl/ltx2/adain.hpp"
#include "kinomtl/ltx2/adapters.hpp"
#include "kinomtl/ltx2/coherence.hpp"
#include "kinomtl/ltx2/events.hpp"
#include "kinomtl/ltx2/options.hpp"
#include "kinomtl/ltx2/refiner.hpp"
#include "kinomtl/ltx2/report.hpp"
#include "kinomtl/onset.hpp"
#include "kinomtl/sampling.hpp"

namespace kinomtl::ltx2 {

// What the runs of one invocation's seeds share, none of it the seed's: the text conditioning. The
// first run keeps a host copy of the prompt it encodes, or of the text station it reads; a later
// run of the same prompt or station, text encoder and transformer uploads that copy instead and
// loads no text encoder.
struct SharedConditioning {
    struct Text {
        std::optional<std::string> prompt;        // the prompt it encoded, if any
        std::filesystem::path text_conditioning;  // else the station it read
        std::filesystem::path text_encoder;
        std::filesystem::path transformer;
        std::filesystem::path connectors;
        bool prompt_weights = false;  // whether its prompt's weights were read
        std::int64_t rows = 0;
        std::vector<std::byte> video;  // F16 [rows, video width]
        std::vector<std::byte> audio;  // F16 [rows, audio width]
        // Each stream's prompt weights, [rows], or empty without.
        std::vector<float> video_weights;
        std::vector<float> audio_weights;
        std::optional<PromptReport> prompt_report;  // the encoding's, for a prompt
    };
    std::optional<Text> text;
    // A refiner's own text conditioning, its prompt encoded or its station read, when the
    // refiner does not take the run's: kept as `text` is, `transformer` the refiner's and
    // `connectors` its connectors checkpoint.
    std::optional<Text> refiner_text;
    // A chunked run's chunk prompts, each encoded once and kept as `text` is.
    std::vector<Text> chunk_texts;
};

struct GenerateRequest {
    // The transformer: an LTX-2.3 checkpoint, LTX-2.5's transformer file, or a Diffusers
    // transformer folder of either (models/ltx2/transformer_files.hpp).
    std::filesystem::path transformer;
    // The checkpoint whose text connectors, and for LTX-2.3 feature projection, encode the
    // transformer's prompts: a native LTX-2.3 checkpoint or LTX-2.5 transformer file of the
    // transformer's generation. Empty: the transformer file itself, which a Diffusers folder
    // cannot be, so a run from one that encodes a prompt names it.
    std::filesystem::path connectors;
    // The video VAE, which holds `video_decoder`'s decoder and serves every other VAE role too
    // (image and reference encoding, the upscaler's latent statistics): an LTX-2.3 checkpoint or
    // LTX-2.5's conv VAE file for the conv decoder, LTX-2.5's diffusion VAE file for the diffusion
    // one. The audio VAE, with the vocoder: an LTX-2.3 checkpoint, or LTX-2.5's audio VAE file.
    std::filesystem::path video_vae;
    std::filesystem::path audio_vae;
    // The spatial x2 upscaler.
    std::filesystem::path spatial_upscaler;
    // The prompt tensors: a text station, `video_encoding` [1, T, video width], `audio_encoding`
    // [1, T, audio width], and optionally `attention_mask` [1, T], whose nonzero rows are the valid
    // ones; or, without one, the prompt, as configuration resolves it (an unconditional run's is
    // empty), encoded natively (encode_prompt) with the text encoder `text_encoder`, LTX-2.5's
    // Gemma 4 file, which also holds the tokenizer and the feature projection, or LTX-2.3's Gemma 3
    // folder, whose feature projection is in `connectors`, and the connectors of `connectors`.
    std::filesystem::path text_conditioning;
    std::optional<std::string> prompt;
    std::filesystem::path text_encoder;
    // An unconditional run encodes an empty prompt or reads a station holding its tensors.
    bool unconditional = false;
    // Prompt weights (prompt_weights.hpp): every prompt the run encodes, its own, its chunk
    // prompts and a refiner's, has its (TEXT:WEIGHT) phrases read, and a text station's weights
    // apply. Without it, a prompt is encoded as it is written, and a station's weights are left
    // out, with a warning.
    bool prompt_weights = false;

    // Both sides are multiples of 32 for one stage, or 64 for two stages with a half-size draft.
    std::int64_t width = 1024;
    std::int64_t height = 576;
    std::int64_t frames = 121;  // 8k + 1
    FrameRate frame_rate;
    std::uint64_t seed = 42;
    // Each stage's sampler; unset: the generation's own, Euler for LTX-2.3 and ancestral for
    // LTX-2.5, and Euler for an HDR conversion (hdr_reference).
    std::optional<Sampler> stage1_sampler;
    std::optional<Sampler> stage2_sampler;
    // Each stage's schedule, noise levels from 1 toward 0, one more than the stage's steps; empty
    // for the distilled one (recipe.hpp). A stage starts from its first level, so stage 2's
    // renoises the upscaled latent to it.
    std::vector<float> stage1_sigmas;
    std::vector<float> stage2_sigmas;
    // The video feed-forward through rank-26 block products where it pays.
    bool rank26_feed_forward = true;
    // The video attention projections through rank-26 block products where they pay.
    bool rank26_projections = true;
    // Bind every transformer block in every step, just ahead of its compute, into one block's
    // storage, its tensors read from the disk while the GPU runs the block before: the transformer
    // then holds its global weights and about one block, at the cost of the reads each step
    // (models/ltx2/streamed_bind.hpp). The same bits as weights bound to stay.
    bool stream_transformer = false;
    // A layer tape (models/ltx2/layer_tap.hpp) of the run's first step that denoises the video:
    // what that step's video projections read, block by block, `layer_tap_rows` sampled video
    // tokens of each, for fitting an adapter offline. The directory must exist and hold no tape;
    // empty for none. The step needs the video feed-forward's dense products (no
    // rank26_feed_forward) and one timestep for every video token; text to audio, a frozen video
    // and a decode restart have no such step and are refused.
    std::filesystem::path layer_tap;
    std::int64_t layer_tap_rows = 2048;
    // Each stage's sparse video self-attention, Sol-Attn, resolved against its steps: a stage
    // with no tau, or none at all, runs dense.
    StageSparseAttention stage1_sparse_attention;
    StageSparseAttention stage2_sparse_attention;
    // A refiner: another transformer runs stage 2 in place of `transformer`, on the stage-2
    // schedule, sampler and adapters above (refiner.hpp). Unset: `transformer` runs both stages.
    std::optional<RefinerStage> refiner;
    // Stage 2's restyle (adain.hpp): the upscaled latent restyled toward the stage-1 latent's
    // per-channel mean and standard deviation (AdaIN) before stage 2 conditions or noises it, its
    // shared push given or picked at auto, its spread and its region levels; nothing at factor 0
    // with no other part. Generated keyframe slots are not restyled. A chunked run restyles each
    // chunk toward its own stage-1 latent at one factor for the clip, auto's from the chunks'
    // pooled statistics, and its region levels within each chunk; anchored builds each chunk's map
    // with the clip's frame on either side of it, so its gate is the clip's on every frame. With a
    // gauge the run reads the start and, after stage 2, the final latent, and the guard acts on the
    // final's reading: a warning, or stage 2 once more from the same upscaled latent, conditions
    // and noise at the shared push the measured final asks for, the region levels unchanged. A run
    // that runs stage 2 checks the request whole, one that asks for nothing too
    // (check_adain_request in adain_stage.hpp), so a guard without a gauge or a factor below 0 is
    // refused. A run of one stage has no upscale, so it takes none; a draft and a decode restart
    // ignore it.
    AdainRequest adain;
    // Temporal coherence (coherence.hpp): each stage's strength and sigma window, the window of
    // latent frames it measures within, and the conditioning tokens' treatment. A stage takes it on
    // the steps its strength and window give a tau above 0, over each chunk's grid in a chunked
    // run; nothing at strength 0, the default. A draft takes stage 1's, one stage refuses stage
    // 2's, and text to audio and a frozen video refuse any.
    CoherenceRequest coherence;
    // Stage 2's audio, whatever runs it (RefinerAudio): refined, the distilled stage 2's own way,
    // frozen or isolated. A run without audio runs stage 2 on the video alone; a draft, a run of
    // one stage and a decode restart ignore it.
    RefinerAudio refiner_audio = RefinerAudio::refined;
    std::vector<AdapterSelection> adapters;
    bool check_adapter_weights = true;
    // Decode the audio, for the MP4's track and the WAV.
    bool generate_audio = true;
    // Generate the video. Off, text to audio: the joint model's audio half alone, from the text
    // conditioning, in one audio-only stage on stage 1's schedule and sampler (`stages` 1), its
    // initial noise the noise stream's first draw. Its transformer neither reads nor binds the
    // video branch, and there is no video latent, upscaler, video decode or frame: its latents, the
    // final ones, hold the audio alone, and its audio is decoded into `m4a`. LTX-2.5's duration
    // head then reads the audio stream alone.
    bool generate_video = true;
    // Image conditions in author order. Each image is decoded once and encoded at each stage's
    // size. A clip-time record before frame 0 goes to the first chunk, and an in-clip record goes
    // to the chunk that owns its frame. An each-chunk record's frame is local, including `last`,
    // which takes the final frame of each actual chunk. Only clip-time frame 0 can anchor.
    struct Image {
        std::filesystem::path path;
        std::int64_t frame = 0;
        double stage1_strength = 1.0;
        double stage2_strength = 1.0;
        bool each_chunk = false;
        // Logit bias from the generated base queries to this image's keys, by chunk index.
        // An empty list gives zero, and its final value applies to each subsequent chunk.
        std::vector<double> attention_bias = {};
        bool last = false;
    };
    std::vector<Image> images;
    bool anchor_first_frame = true;  // --first-frame-mode anchor; false for guide
    // An HDR run, --hdr, and what its EXR images and EXR frames hold: linear Rec.709 light, linear
    // ACEScg light, or ACEScct codes. LTX-2.5's native HDR: its images are EXRs, frame 0's among
    // them, prepared as the ACEScct codes the model works in, and the run decodes into the HDR
    // outputs (`exr_frames`, `heic_frames`), its MP4 BT.2100 HLG, rather than SDR ones. With
    // `hdr_reference`, an SDR-to-HDR conversion instead. Unset: SDR.
    std::optional<HdrAuthoring> hdr;
    // An HDR conversion, --hdr-reference: the SDR video that LTX-2.3's and LTX-2.5's SDR-to-HDR
    // IC-LoRAs convert. Each stage encodes the video's first `frames` frames at its size, as the
    // adapter's working signal takes them (ReferenceEncoder: LTX-2.3's LogC3 adapter the decoded
    // codes, LTX-2.5's ACEScct adapter them re-encoded as ACEScct), fitted as `fit` says, into a
    // block of the latent grid's tokens after the base ones, at the base's positions, its latent
    // and clean latent the reference's tokens and its mask 1 - strength, which the stage drops when
    // it ends (models/ltx2/conditioning.hpp); LTX-2.5's counts its positions' time at no more than
    // kHdrConversionPositionFps. A conversion runs without images, generated keyframes or audio,
    // and decodes into the HDR outputs in the generation's working signal. Unset: no conversion.
    // `adapter`, the IC-LoRA among `adapters` (resolve_hdr_conversion), must place every target it
    // has at each stage; empty, unchecked.
    struct HdrReference {
        std::filesystem::path path;
        double strength = 1.0;
        ReferenceFit fit = ReferenceFit::pad;
        std::filesystem::path adapter;
    };
    std::optional<HdrReference> hdr_reference;
    // An SDR reference clip, --reference-video: encode its first `frames` decoded frames at the
    // selected stage's size and append its latent as clean conditioning at the base tokens'
    // positions. A chunk takes its own window from the whole clip's causal encoding. The
    // reference tokens are dropped with the stage's other appended conditions. Strength 0 takes
    // no guide. A stage that does not denoise reads no reference.
    struct ReferenceVideo {
        std::filesystem::path path;
        double strength = 1.0;
        ReferenceFit fit = ReferenceFit::crop;
        int stage = 0;  // 0 for both stages, 1 or 2 to select one
        ReferenceFilter filter = ReferenceFilter::bilinear;
    };
    std::optional<ReferenceVideo> reference_video;
    // A video file the run generates the audio for, its video held as it is: its first `frames`
    // frames at the run's frame rate, fitted to the run's size as `fit` says (as an HDR
    // conversion's reference, without a working signal: the codes as they are), encoded by the
    // video VAE and read at sigma 0 while the run's one stage denoises the audio with them. The
    // MP4 is the file's own video track passed through with the new audio, and no frame is
    // decoded. An audio restart holds a station's latents so instead.
    struct FrozenVideo {
        std::filesystem::path path;
        ReferenceFit fit = ReferenceFit::pad;
    };
    std::optional<FrozenVideo> frozen_video;
    // An audio file the run generates a video to, its sound held as it is: the first `samples`
    // frames of the file's first sound track, at its `sample_rate` and in its `channels` as read
    // (one or two), resampled to the audio VAE's rate and encoded by its encoder, the latent's
    // frames a clip of the run's frames takes read at sigma 0 in both stages while the video
    // denoises beside them, stage 2's audio frozen. The audio is not decoded: the MP4's sound,
    // and the WAV's, are those samples as read. A video restart holds a station's audio so
    // instead.
    struct FrozenAudio {
        std::filesystem::path path;
        std::int64_t samples = 0;
        int sample_rate = 0;
        int channels = 0;
    };
    std::optional<FrozenAudio> frozen_audio;
    // A chunked run, --chunked: the clip generated as overlapping chunks of `frames` frames, the
    // last one shorter when the clip ends, as the Lightricks reference generates long clips
    // (models/ltx2/chunks.hpp). Each chunk hands its last `carry_frames` frames to the next, whose
    // first latent frames, video and audio, are those, held fixed; each stage runs every chunk in
    // order, stage 1's all before stage 2's, each chunk's ancestral noise its stage's seed plus the
    // chunk's index, and the chunks' latents join into one stitched latent of the whole clip, which
    // the stations hold. `decode` decodes it as chunks, joined over their overlap with
    // `blend_frames` decoded frames crossfaded at each seam (0 a cut), or whole; the audio is
    // decoded chunk by chunk, each on its own time, joined with a 40 ms equal-power crossfade.
    // Chunk k > 0 takes `prompts[k - 1]`, a chunk past them the last; without prompts, every chunk
    // takes the run's. A clip of N chunks takes the first N - 1 prompts at most
    // (chunk_prompts_taken): the run reads or encodes those alone, and warns that the rest reach no
    // chunk. A chunked run has no generated keyframes, HDR conversion or text to audio.
    // Unset, or a clip that fits in one chunk: one stage pass over the whole clip.
    struct Chunks {
        std::int64_t frames = 97;
        std::int64_t carry_frames = 25;
        std::int64_t blend_frames = 25;
        ChunkDecode decode = ChunkDecode::chunks;
        // Stage 2's exposure for each chunk after the first (ChunkExposure), as resolved.
        ChunkExposure exposure = ChunkExposure::keep;
        std::vector<std::string> prompts;
    };
    std::optional<Chunks> chunks;
    // The legacy reference image for direct callers. It is an each-chunk guide at local frame 0,
    // placed after the images in author order.
    struct ReferenceImage {
        std::filesystem::path path;
        double strength = 1.0;
    };
    std::optional<ReferenceImage> reference_image;
    // Each chunk's attention bias toward the reference image's tokens, in order, the last one for
    // every chunk after it: in every block's video self-attention, the logits from the chunk's
    // generated base tokens to the reference image's gain the chunk's value, as the Lightricks
    // reference turns a self-attention mask of e^b into a bias b. Empty, or 0, for none; needs the
    // reference image and dense self-attention.
    std::vector<double> reference_attention_bias;
    // LTX-2.5's generated keyframe slots, --generated-keyframes: reserved in both stages at
    // generated_keyframe_frames(frames, count), after the images' blocks, the learned keyframe
    // marker on them and on latent frame 0; stage 1's, upscaled with the video, seed stage 2's, and
    // the video drops them before it decodes. 0 for none.
    std::int64_t generated_keyframes = 0;
    // LTX-2.5's keyframe marker on latent frame 0 in every run, as the Lightricks reference marks
    // it, KinoMTL's --first-frame-marker always; off, frame 0 is marked only with slots.
    bool mark_first_frame = false;
    // The HEVC encoder's quality, --encode-quality.
    double encode_quality = 0.65;
    // The noise stream, --noise-stream: torch-mps unless set, or MLX's keyed stream, the command
    // line's default.
    NoiseBackend noise_backend = NoiseBackend::torch_mps;
    // A draft, --stop-after stage-1: stage 1 alone, from noise, its latents decoded at half size as
    // a decode restart of them decodes them, with no upscaler read, no stage 2 and no final
    // latents. A stage-2 restart of its stage-1 latents finishes it as the whole run would have.
    bool stop_after_stage1 = false;
    // The denoising stages, --stages: 2, or 1, stage 1 alone at the output size, from noise, with
    // no upscaler read and no stage 2. One stage's latents are the run's final latents, written to
    // the final station and labeled stage 1; a stage-2 restart of them refines them at twice the
    // size, as stage 2 of a run that size refines its stage 1.
    int stages = 2;
    // What the runs of several seeds share (SharedConditioning), which the first fills; none for a
    // run of one seed. A restart shares nothing.
    SharedConditioning* shared = nullptr;

    // Outputs, each a new path, all different, optional but at least one: the MP4; a text-to-audio
    // run's audio as Apple Lossless in an M4A (media/m4a_writer.hpp), in place of the MP4; the
    // audio as a float32 WAV; the latents after stage 1 and after stage 2, F16 safetensors
    // (`video_latent` [1, 128, F, H, W] and `audio_latent` [1, 8, T, 16], normalized, a
    // text-to-audio run's the audio alone) with their metadata (distilled_latent_metadata); a
    // prompt's encoding as a text station (write_text_station), for a run that encodes one; the
    // decoded frames, F16 [F, H, W, 3] in the decoder's [-1, 1], for comparing runs; and the
    // decoded frames as images, a directory of PNGs (media::PngSequence). The command line names
    // them (output_paths.hpp).
    std::filesystem::path video;
    std::filesystem::path m4a;
    std::filesystem::path wav;
    std::filesystem::path stage1_latents;
    std::filesystem::path final_latents;
    std::filesystem::path text_conditioning_output;
    std::filesystem::path frames_out;
    std::filesystem::path vae_frames;
    // An HDR run's frames: its EXR frames, a directory, which an HDR run that writes its MP4 writes
    // too, in place of PNGs; and its BT.2100 PQ HEIC frames, a directory, on request
    // (media::HdrFrames). All of an HDR run's frame outputs appear together, or none of them.
    std::filesystem::path exr_frames;
    std::filesystem::path heic_frames;
    // Each stage's media-conditioning sidecar: its image encodings and full reference video
    // encoding, when the stage takes them (write_media_conditioning).
    std::filesystem::path stage1_conditioning;
    std::filesystem::path stage2_conditioning;
    // Stage 2's input, for a run that runs stage 2, each chunk's latent of a chunked run on its own
    // (Stage2Station in models/ltx2/stations.hpp): the upscaler's latent, before AdaIN, with
    // the upscaled keyframe slots; and the start stage 2 conditions and noises, after AdaIN, the
    // final attempt's after a guard's retry, or a supplied start (`stage2_start`) written again as
    // it was read. A run with a supplied start upscales nothing, so it writes no upscaled latent.
    std::filesystem::path stage2_upscaled_output;
    std::filesystem::path stage2_start_output;
    // Decode the draft and the available inputs to stage 2 into a new directory.
    IntermediateDecode decode_intermediates = IntermediateDecode::off;
    std::filesystem::path intermediates;

    // A restart from a saved run's latents, in place of stage 1 from noise. stage2:
    // `restart_latents` holds stage 1's latents, which the run upscales and refines in stage 2, its
    // noise stream resumed where the station records stage 1 left it, its prompt tensors from the
    // text station `text_conditioning`; the station is written again as `stage1_latents`, and the
    // text station as `text_conditioning_output`, when they are set.
    // decode: `restart_latents` holds the latents stage `restart_latent_stage` wrote, decoded at
    // that stage's size, half for stage 1's, with nothing denoised and no text read; the station is
    // written again as that stage's latents output. audio: the video of `restart_latents`, the
    // latents stage `restart_latent_stage` wrote, held as it is (frozen_video) while one stage at
    // its size generates its audio again, then both decoded; the station's audio is left unread.
    // video: the audio of `restart_latents`, the latents stage `restart_latent_stage` wrote, held
    // as it is in both stages (read at sigma 0, never noised or stepped, stage 2's audio frozen)
    // while the run generates a video to it from noise, then both decoded; the station's video is
    // left unread, and the run's audio tokens are the station's, however many its run made.
    // `source_generation` is the saved run's model generation, named in messages about the
    // station.
    enum class Restart : std::uint8_t { none, stage2, decode, audio, video };
    Restart restart = Restart::none;
    std::filesystem::path restart_latents;
    int restart_latent_stage = 2;
    std::optional<std::string> source_generation;
    // A stage-2 restart's start, --stage2-start: a file in the layout stage2_start_output is
    // written in, one video latent, or each chunk's of a chunked run, and the generated keyframe
    // slots of a run that has them, which stage 2 conditions, noises and refines in place of the
    // upscaler's latent restyled by AdaIN: neither runs, and the upscaler is not read. The stage-1
    // latents still give stage 2's audio and the noise stream's position. Empty, the upscaler and
    // AdaIN make the start.
    std::filesystem::path stage2_start;

    // The decoder, --video-vae, and how it decodes: the temporal tiles in `decode_options` serve
    // both decoders, the rest of it the conv decoder alone; `diffusion_decode` the diffusion
    // decoder alone, whose noise is a fresh stream at `seed` on `noise_backend`.
    VideoDecoderKind video_decoder = VideoDecoderKind::conv;
    VideoDecodeOptions decode_options;
    DiffusionDecodeOptions diffusion_decode;
    OnsetTrim onset;
    // What the run reports as it goes (events.hpp), each event in order on the thread that runs
    // it; optional.
    std::function<void(const GenerateEvent& event)> events;
    // Stops the run, from any thread. The run checks it before its GPU work and each phase, after
    // each step and after each decoded tile's frames; stopped there, it unwinds, removing what it
    // was writing, and throws kinomtl::Canceled.
    std::stop_token stop;
    // The host the run registers what it writes with (kinomtl/leftovers.hpp), for a program that
    // handles signals; with none, nothing is registered.
    Leftovers* leftovers = nullptr;
};

// The schedule `stage`, 1 or 2, runs: the request's, else the distilled one. Throws
// kinomtl::Error for a schedule of fewer than two levels, or levels that are not finite, from 0
// to 1 and each below the one before, at FP32.
std::span<const float> stage_sigmas(const GenerateRequest& request, int stage);

// How many times a run binds its transformer, each bind a load phase (Phase::load_transformer)
// that reads and prepares a whole transformer's weights again (transformer_binds).
struct TransformerBinds {
    // Each stage's, for a stage the run denoises; unset for one it does not.
    std::optional<std::int64_t> stage1;
    std::optional<std::int64_t> stage2;
    // Those a retry of stage 2 by the AdaIN guard (AdainGuard::retry) adds, which the run decides
    // once stage 2's final latent is read; 0 for a run whose guard cannot retry.
    std::int64_t retry = 0;
};

// The binds a run of `request` makes, as run_generate makes them. A stage binds the adapter
// profile of its first step, but stage 2 keeps the transformer stage 1 left bound when that holds
// the same profile, which a refiner's stage never does; then it binds again wherever a sigma
// window or a list of strengths changes the profile from one step to the next. A chunked run does
// so in every chunk, each chunk's first step binding again when its profile is not the one the
// chunk before it ended with. A decode restart binds nothing, a stage-2 restart nothing in stage 1,
// and a draft or a run of one stage nothing in stage 2. Throws kinomtl::Error as run_generate does
// for the request's schedules, its adapters' windows and lists, and its chunk layout.
TransformerBinds transformer_binds(const GenerateRequest& request);

// The conv video decoder's custom temporal tiles (VideoDecodeOptions::tile_frames) over each latent
// a run of `frames` frames decodes with it: the clip's, or each chunk's when `chunks` lay the clip
// out in several and decode them as chunks. The decoder blends each frame from at most two tiles,
// so a tile of at most twice the overlap fails wherever a latent takes three tiles or more, which
// the decoder finds only when it decodes, after the denoising. Throws kinomtl::Error in the
// decoder's own words for such tiles, and as run_generate does for a chunk layout it refuses.
// Automatic tiles never plan three over a frame, and a single tile has none to blend.
void check_conv_decode_tiles(std::int64_t frames,
                             const std::optional<GenerateRequest::Chunks>& chunks,
                             const VideoDecodeOptions& options);

// How many of `chunks`' prompts the chunks of a clip of `frames` frames take: chunk k > 0 takes
// prompt min(k, P) of its P prompts, so a clip of N chunks takes its first min(P, N - 1), and a
// clip that fits in one chunk none. A run reads or encodes those alone, and the rest reach no
// chunk. Throws kinomtl::Error for a layout a chunked run refuses: counts that are not 8k + 1, or
// a carry or blend out of its bounds.
std::size_t chunk_prompts_taken(const GenerateRequest::Chunks& chunks, std::int64_t frames);

// Throws kinomtl::Error for missing or misshapen inputs, an output that exists, a step whose
// latents are not finite, or a GPU error, and kinomtl::Canceled for a stopped run; outputs
// appear only once whole.
GenerateReport run_generate(const GenerateRequest& request);

// An automatic duration's head: LTX-2.5's duration head file, and the bounds in seconds its
// prediction is clamped to.
struct DurationRequest {
    std::filesystem::path head;
    double min_seconds = 1.0;
    double max_seconds = 30.0;
};

// The frames LTX-2.5's duration head predicts for `request`'s text conditioning at its frame rate
// within the bounds, from both streams, or from the audio stream alone for text to audio: the
// prompt encoded, or the text station read, as its run would, and kept in `request.shared` for the
// run that follows, which then takes it from there; then the head loaded, run and released. The
// events are a run's: the encoding's or the station's, then the
// prediction's, Phase::predict_duration, its report in the ended event. Throws kinomtl::Error for
// a request without `shared`, a restart, a transformer that is not LTX-2.5's, a head whose widths
// are not its, or a prediction that is not finite, and kinomtl::Canceled for a stopped run.
DurationReport predict_duration(const GenerateRequest& request, const DurationRequest& duration);

}  // namespace kinomtl::ltx2
