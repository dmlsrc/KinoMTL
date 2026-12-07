// LTX's VAE kernels: a latent's denormalization into the video decoder's activations and an audio
// latent's into the audio decoder's, the upscaler's output and the audio encoder's means
// normalized into the latent space, the blend of overlapping temporal tiles, and the residual of
// the video encoder's space-to-depth downsampling. Extents are run-time parameters.
#include <metal_stdlib>

#include "engine/models/ltx2/kernels/vae.h"

using namespace metal;
using namespace kinomtl::ltx2::vae;

// Denormalizes a run of a latent's frames into FHWC FP16: x * std + mean per channel in FP32,
// after rounding x to FP16. The latent is channels first or token-major (LatentInParams). One
// thread per element.
template <typename T>
[[kernel]] void ltx_vae_latent_in(const device T* source [[buffer(kLatentInSource)]],
                                  const device float* statistics [[buffer(kLatentInStatistics)]],
                                  device half* output [[buffer(kLatentInOutput)]],
                                  constant LatentInParams& p [[buffer(kLatentInParams)]],
                                  uint3 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint x = gid.y;
    const uint fy = gid.z;  // frame * height + row
    if (c >= p.channels || x >= p.width || fy >= p.frames * p.height) {
        return;
    }
    const ulong pixel = (ulong)p.frame_start * p.height * p.width + (ulong)fy * p.width + x;
    const float value = float(half(source[(ulong)c * p.channel_stride + pixel * p.pixel_stride]));
    output[((ulong)fy * p.width + x) * p.channels + c] =
        half(value * statistics[c] + statistics[p.channels + c]);
}

template [[host_name("ltx_vae_latent_in_f32")]] [[kernel]]
decltype(ltx_vae_latent_in<float>) ltx_vae_latent_in<float>;
template [[host_name("ltx_vae_latent_in_bf16")]] [[kernel]]
decltype(ltx_vae_latent_in<bfloat>) ltx_vae_latent_in<bfloat>;
template [[host_name("ltx_vae_latent_in_f16")]] [[kernel]]
decltype(ltx_vae_latent_in<half>) ltx_vae_latent_in<half>;

// Denormalizes an audio latent [C, T, M], dense or token-major (AudioLatentInParams), into
// [T][M][C] FP16: x * std + mean per feature c * M + m, the patchified statistics, in FP32 and one
// rounding. One thread per element.
template <typename T>
[[kernel]] void ltx_audio_latent_in(const device T* source [[buffer(kAudioLatentInSource)]],
                                    const device float* statistics
                                    [[buffer(kAudioLatentInStatistics)]],
                                    device half* output [[buffer(kAudioLatentInOutput)]],
                                    constant AudioLatentInParams& p
                                    [[buffer(kAudioLatentInParams)]],
                                    uint3 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint m = gid.y;
    const uint t = gid.z;
    if (c >= p.channels || m >= p.bins || t >= p.frames) {
        return;
    }
    const uint feature = c * p.bins + m;
    const float value = float(source[c * p.channel_stride + t * p.frame_stride + m]);
    output[(t * p.bins + m) * p.channels + c] =
        half(value * statistics[feature] + statistics[p.channels * p.bins + feature]);
}

template [[host_name("ltx_audio_latent_in_f32")]] [[kernel]]
decltype(ltx_audio_latent_in<float>) ltx_audio_latent_in<float>;
template [[host_name("ltx_audio_latent_in_bf16")]] [[kernel]]
decltype(ltx_audio_latent_in<bfloat>) ltx_audio_latent_in<bfloat>;
template [[host_name("ltx_audio_latent_in_f16")]] [[kernel]]
decltype(ltx_audio_latent_in<half>) ltx_audio_latent_in<half>;

// Normalizes the audio encoder's means, [T][M][C] FP32 channels last, into a token-major latent
// [T][C * M] FP16, as the transformer's audio stream holds it: (x - mean) / std per feature
// c * M + m in FP32, rounded once. The inverse of ltx_audio_latent_in. One thread per element of
// the latent.
[[kernel]] void ltx_audio_latent_out(const device float* means [[buffer(kAudioLatentOutInput)]],
                                     const device float* statistics
                                     [[buffer(kAudioLatentOutStatistics)]],
                                     device half* latent [[buffer(kAudioLatentOutOutput)]],
                                     constant AudioLatentOutParams& p
                                     [[buffer(kAudioLatentOutParams)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    const uint feature = gid.x;
    const uint t = gid.y;
    const uint features = p.channels * p.bins;
    if (feature >= features || t >= p.frames) {
        return;
    }
    const uint c = feature / p.bins;
    const uint m = feature - c * p.bins;
    const float x = means[(t * p.bins + m) * p.channels + c];
    latent[t * features + feature] =
        half((x - statistics[features + feature]) / statistics[feature]);
}

// Normalizes channels-last values into the model's latent space, (x - mean) / std per channel in
// FP32 and one rounding; into place or another buffer of the same layout. One thread per four
// channels of a pixel.
[[kernel]] void ltx_vae_latent_out(const device half* input [[buffer(kLatentOutInput)]],
                                   const device float* statistics [[buffer(kLatentOutStatistics)]],
                                   device half* output [[buffer(kLatentOutOutput)]],
                                   constant LatentOutParams& p [[buffer(kLatentOutParams)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const uint channel = gid.x * 4u;
    if (channel >= p.channels || gid.y >= p.pixels) {
        return;
    }
    const ulong first = (ulong)gid.y * p.channels + channel;
    const float4 x = float4(*reinterpret_cast<const device half4*>(input + first));
    const float4 deviation = *reinterpret_cast<const device float4*>(statistics + channel);
    const float4 mean = *reinterpret_cast<const device float4*>(statistics + p.channels + channel);
    *reinterpret_cast<device half4*>(output + first) = half4((x - mean) / deviation);
}

// out = (first * w1 + second * w2) / max(w1 + w2, 1e-8) in FP32, with weights per frame: the
// blend of two temporal tiles' overlapping frames.
[[kernel]] void ltx_vae_blend_frames(const device half* first [[buffer(kBlendFirst)]],
                                     const device half* second [[buffer(kBlendSecond)]],
                                     const device float* weights [[buffer(kBlendWeights)]],
                                     device half* out [[buffer(kBlendOutput)]],
                                     constant BlendParams& p [[buffer(kBlendParams)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    const uint element = gid.x;
    const uint frame = gid.y;
    if (element >= p.frame_elements || frame >= p.frames) {
        return;
    }
    const float w1 = weights[frame];
    const float w2 = weights[p.frames + frame];
    const ulong index = (ulong)frame * p.frame_elements + element;
    out[index] = half((float(first[index]) * w1 + float(second[index]) * w2) / max(w1 + w2, 1e-8f));
}

// One spatial tile placed into its group's frames, blended with the tiles above and to the left
// (PlaceParams). One thread per pixel of the tile's kept region.
[[kernel]] void ltx_vae_place_tile(const device half* tile [[buffer(kPlaceTile)]],
                                   const device half* above [[buffer(kPlaceAbove)]],
                                   const device half* left [[buffer(kPlaceLeft)]],
                                   device half* out [[buffer(kPlaceOutput)]],
                                   constant PlaceParams& p [[buffer(kPlaceParams)]],
                                   uint3 gid [[thread_position_in_grid]]) {
    const uint x = gid.x;
    const uint y = gid.y;
    const uint f = gid.z;
    if (x >= p.columns || y >= p.rows || f >= p.frames) {
        return;
    }
    const int out_y = p.out_row + int(y);
    const int out_x = p.out_col + int(x);
    if (out_y < 0 || out_x < 0 || out_y >= int(p.out_height) || out_x >= int(p.out_width)) {
        return;
    }
    const ulong at = (((ulong)f * p.tile_height + y) * p.tile_width + x) * 3u;
    const ulong to = (((ulong)f * p.out_height + uint(out_y)) * p.out_width + uint(out_x)) * 3u;
    const bool from_above = y < p.above_extent;
    const bool from_left = x < p.left_extent;
    const ulong above_at =
        (((ulong)f * p.above_rows + p.above_rows - p.above_extent + y) * p.tile_width + x) * 3u;
    const ulong left_at =
        (((ulong)f * p.tile_height + y) * p.left_width + p.left_width - p.left_extent + x) * 3u;
    const float above_weight = from_above ? float(y) / float(p.above_extent) : 1.0f;
    const float left_weight = from_left ? float(x) / float(p.left_extent) : 1.0f;
    for (uint c = 0u; c < 3u; ++c) {
        float value = float(tile[at + c]);
        if (from_above) {
            value = float(
                half(float(above[above_at + c]) * (1.0f - above_weight) + value * above_weight));
        }
        if (from_left) {
            value =
                float(half(float(left[left_at + c]) * (1.0f - left_weight) + value * left_weight));
        }
        out[to + c] = half(value);
    }
}

// The residual of LTX's space-to-depth downsampling for one frame (SpaceToDepthMeanParams): each
// output channel the mean, in FP32 and one rounding, of its group of the input's rearranged
// channels, FP16, or FP32 for a residual stream past FP16's range. One thread per output element.
template <typename T>
[[kernel]] void ltx_vae_space_to_depth_mean(const device half* input
                                            [[buffer(kSpaceToDepthMeanInput)]],
                                            device T* output [[buffer(kSpaceToDepthMeanOutput)]],
                                            constant SpaceToDepthMeanParams& p
                                            [[buffer(kSpaceToDepthMeanParams)]],
                                            uint3 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint out_x = gid.y;
    const uint out_height = p.height / p.stride_h;
    const uint out_frame = gid.z / out_height;
    const uint out_y = gid.z - out_frame * out_height;
    const uint out_width = p.width / p.stride_w;
    if (d >= p.out_channels || out_x >= out_width || out_frame >= p.out_frames) {
        return;
    }
    const uint plane = p.stride_h * p.stride_w;
    const uint factor = p.stride_t * plane;
    // Halving time first takes the first frame once more, as LTX's encoder does: slot dt of
    // output frame g reads frame g t + dt - 1, the first below 0. One frame's slots all read it.
    const uint repeat = p.stride_t > 1u ? 1u : 0u;
    float sum = 0.0f;
    for (uint j = 0u; j < p.group; ++j) {
        const uint q = d * p.group + j;
        const uint c = q / factor;
        const uint dt = (q - c * factor) / plane;
        const uint within = (q - c * factor) - dt * plane;
        const uint padded = out_frame * p.stride_t + dt;
        const uint frame = min(padded > repeat ? padded - repeat : 0u, p.frames - 1u);
        const uint sub_y = within / p.stride_w;
        const uint y = out_y * p.stride_h + sub_y;
        const uint x = out_x * p.stride_w + (within - sub_y * p.stride_w);
        sum +=
            float(input[((ulong)frame * p.height + y) * p.width * p.channels + x * p.channels + c]);
    }
    output[((ulong)out_frame * out_height + out_y) * out_width * p.out_channels +
           out_x * p.out_channels + d] = T(sum / float(p.group));
}

template [[host_name("ltx_vae_space_to_depth_mean")]] [[kernel]]
decltype(ltx_vae_space_to_depth_mean<half>) ltx_vae_space_to_depth_mean<half>;
template [[host_name("ltx_vae_space_to_depth_mean_f32")]] [[kernel]]
decltype(ltx_vae_space_to_depth_mean<float>) ltx_vae_space_to_depth_mean<float>;

// The audio decoder's upsampler as four phase filters on its input grid
// (encode_causal_upsample_phases). Which tap of the input grid's 3x3 filter each tap of the
// upsampled one lands on, per phase: rows causal, columns one on each side.
constant uint kRowTap[2][3] = {{1u, 1u, 2u}, {1u, 2u, 2u}};
constant uint kColumnTap[2][3] = {{0u, 1u, 1u}, {1u, 1u, 2u}};

// The position of the highest set bit of `x`, which is not zero.
inline int highest_bit(ulong x) {
    const uint high = uint(x >> 32);
    return high != 0u ? 63 - int(clz(high)) : 31 - int(clz(uint(x)));
}

// The float nearest magnitude * 2^exponent, ties to even, negated when `negative`; magnitude > 0.
inline float round_scaled(bool negative, ulong magnitude, int exponent) {
    const uint sign = negative ? 0x80000000u : 0u;
    const int lead = highest_bit(magnitude) + exponent;
    const uint infinity = sign | 0x7F800000u;
    if (lead > 127) {
        return as_type<float>(infinity);
    }
    // The weight of the result's last bit: 24 bits below a normal float's lead, or a subnormal's.
    int quantum = max(lead - 23, -149);
    const int drop = quantum - exponent;
    ulong kept = 0;
    if (drop <= 0) {
        kept = magnitude << uint(-drop);
    } else {
        kept = magnitude >> uint(drop);
        const ulong rest = magnitude & ((ulong(1) << uint(drop)) - 1);
        const ulong midpoint = ulong(1) << uint(drop - 1);
        if (rest > midpoint || (rest == midpoint && (kept & 1) != 0)) {
            ++kept;
        }
    }
    if (kept == (ulong(1) << 24)) {
        kept >>= 1;
        ++quantum;
    }
    if (kept < (ulong(1) << 23)) {
        return as_type<float>(sign | uint(kept));
    }
    if (quantum + 150 >= 255) {
        return as_type<float>(infinity);
    }
    return as_type<float>(sign | (uint(quantum + 150) << 23) | (uint(kept) & 0x7FFFFFu));
}

// The sum of `count` floats, the exact sum rounded once to the nearest float, ties to even, as a
// double accumulation gives it when the double holds the sum exactly: each nonzero term is an
// integer significand times a power of two, and the terms add as 64-bit integers when their
// significant bits span 60 or fewer. Past that, which no weight comes near, a compensated sum in
// their order. An exact zero is positive.
inline float exact_sum(thread const float* terms, uint count) {
    bool nan = false;
    bool positive_infinity = false;
    bool negative_infinity = false;
    uint significands[4];
    int exponents[4];
    bool negatives[4];
    uint used = 0;
    int low = 1 << 20;
    int high = -(1 << 20);
    for (uint t = 0; t < count; ++t) {
        const uint bits = as_type<uint>(terms[t]);
        const uint field = (bits >> 23) & 0xFFu;
        const uint fraction = bits & 0x7FFFFFu;
        if (field == 0xFFu) {
            nan = nan || fraction != 0u;
            positive_infinity = positive_infinity || (fraction == 0u && (bits >> 31) == 0u);
            negative_infinity = negative_infinity || (fraction == 0u && (bits >> 31) != 0u);
            continue;
        }
        uint significand = field == 0u ? fraction : (fraction | 0x800000u);
        if (significand == 0u) {
            continue;
        }
        int exponent = field == 0u ? -149 : int(field) - 150;
        const uint zeros = ctz(significand);
        significand >>= zeros;
        exponent += int(zeros);
        significands[used] = significand;
        exponents[used] = exponent;
        negatives[used] = (bits >> 31) != 0u;
        ++used;
        low = min(low, exponent);
        high = max(high, exponent + 32 - int(clz(significand)));
    }
    if (nan || (positive_infinity && negative_infinity)) {
        return as_type<float>(0x7FC00000u);
    }
    if (positive_infinity || negative_infinity) {
        return as_type<float>(positive_infinity ? 0x7F800000u : 0xFF800000u);
    }
    if (used == 0u) {
        return 0.0f;
    }
    if (high - low <= 60) {
        long sum = 0;
        for (uint t = 0; t < used; ++t) {
            const long scaled = long(ulong(significands[t]) << uint(exponents[t] - low));
            sum += negatives[t] ? -scaled : scaled;
        }
        if (sum == 0) {
            return 0.0f;
        }
        return round_scaled(sum < 0, ulong(sum < 0 ? -sum : sum), low);
    }
    float total = 0.0f;
    float error = 0.0f;
    for (uint t = 0; t < count; ++t) {
        const float next = total + terms[t];
        const float back = next - total;
        error += (total - (next - back)) + (terms[t] - back);
        total = next;
    }
    return total + error;
}

// Thread (c, stored) writes the nine taps of output channel `stored` = o * 4 + 2 dh + dw over
// input channel c: phase (dh, dw) of channel o, each tap the exact sum of the weight's taps that
// land on it.
template <typename T>
[[kernel]] void ltx_upsample_phases(const device T* weight [[buffer(kPhasesWeight)]],
                                    device float* phases [[buffer(kPhasesOutput)]],
                                    constant PhasesParams& p [[buffer(kPhasesParams)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint stored = gid.y;
    if (c >= p.in_channels || stored >= 4u * p.out_channels) {
        return;
    }
    const uint dh = (stored >> 1) & 1u;
    const uint dw = stored & 1u;
    const ulong from = (ulong(stored >> 2) * p.in_channels + c) * 9u;
    float source[9];
    for (uint t = 0; t < 9u; ++t) {
        source[t] = float(weight[from + t]);
    }
    const ulong to = (ulong(stored) * p.in_channels + c) * 9u;
    for (uint i = 0; i < 3u; ++i) {
        for (uint j = 0; j < 3u; ++j) {
            float terms[4];
            uint count = 0;
            for (uint row = 0; row < 3u; ++row) {
                for (uint column = 0; column < 3u; ++column) {
                    if (kRowTap[dh][row] == i && kColumnTap[dw][column] == j) {
                        terms[count++] = source[row * 3u + column];
                    }
                }
            }
            phases[to + i * 3u + j] = exact_sum(terms, count);
        }
    }
}

template [[host_name("ltx_upsample_phases_bf16")]] [[kernel]]
decltype(ltx_upsample_phases<bfloat>) ltx_upsample_phases<bfloat>;
template [[host_name("ltx_upsample_phases_f16")]] [[kernel]]
decltype(ltx_upsample_phases<half>) ltx_upsample_phases<half>;
template [[host_name("ltx_upsample_phases_f32")]] [[kernel]]
decltype(ltx_upsample_phases<float>) ltx_upsample_phases<float>;
