// LTX-2.5's diffusion video decoder on a small configuration of the real file's block order, keyed
// as the real file ("decoder." tensors, a config in the header's metadata, an encoder tensor, the
// latent statistics and an unused type_emb beside them), with synthetic BF16 weights, against the
// same decoder computed in double on the CPU with the noise the GPU drew: a latent smaller than
// the windows padded to the working floor and cropped back, the ghost frames, every deterministic
// stage and pixel shuffle, the final stage's modulated blocks over the noise, and the unpatchify.
// A token-major copy of the latent decodes to the same bits. Temporal and spatial tiles decode
// as the reference tiles them: stage 4 and the final stage per tile, each with its own noise,
// spatial blends, then temporal ones; one tile covering the latent gives the one-pass bits, and
// a seed gives the same bits again and another seed others. An output past FP16's range is
// refused, naming the tile and the conv decoder. The plans of a 721-frame decode are checked
// without the GPU, with refusals of plans the kernels cannot address and budgets no plan fits.
#include "engine/models/ltx2/diffusion_video_decoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "engine/kernels/noise.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/runtime/gpu.hpp"
#include "engine/runtime/safetensors.hpp"
#include "tests/engine/models/ltx2/diffusion_vae_fixture.hpp"
#include "tests/support/harness.hpp"
#include "tests/support/numeric.hpp"
#include "tests/support/parallel.hpp"

namespace {

using namespace kinomtl;
using namespace kinomtl::test::diffusion_vae;
using ltx2::DiffusionTilePlan;
using ltx2::DiffusionVideoDecoder;
using ltx2::Extents;
using runtime::DType;
using test::Stored;

// ---- The decoder in double -------------------------------------------------------------------

using Rows = std::vector<double>;  // [tokens][channels]
std::int64_t tokens_of(const Extents& g) { return g[0] * g[1] * g[2]; }

Rows linear(const Rows& x, std::int64_t in, const std::vector<double>& w,
            const std::vector<double>* b, std::int64_t out) {
    const std::int64_t rows = static_cast<std::int64_t>(x.size()) / in;
    Rows y(static_cast<std::size_t>(rows * out));
    test::parallel_for(static_cast<std::size_t>(rows), [&](std::size_t r) {
        for (std::int64_t o = 0; o < out; ++o) {
            double sum = b != nullptr ? (*b)[static_cast<std::size_t>(o)] : 0.0;
            for (std::int64_t i = 0; i < in; ++i) {
                sum += x[r * static_cast<std::size_t>(in) + static_cast<std::size_t>(i)] *
                       w[static_cast<std::size_t>(o * in + i)];
            }
            y[r * static_cast<std::size_t>(out) + static_cast<std::size_t>(o)] = sum;
        }
    });
    return y;
}

Rows rms_norm(const Rows& x, std::int64_t c, const std::vector<double>& w) {
    Rows y(x.size());
    for (std::size_t r = 0; r < x.size() / static_cast<std::size_t>(c); ++r) {
        double squares = 0.0;
        for (std::int64_t i = 0; i < c; ++i) {
            const double v = x[r * static_cast<std::size_t>(c) + static_cast<std::size_t>(i)];
            squares += v * v;
        }
        const double scale = 1.0 / std::sqrt(squares / static_cast<double>(c) + 1e-6);
        for (std::int64_t i = 0; i < c; ++i) {
            const std::size_t at = r * static_cast<std::size_t>(c) + static_cast<std::size_t>(i);
            y[at] = x[at] * scale * w[static_cast<std::size_t>(i)];
        }
    }
    return y;
}

// One head's 64 channels normalized, scaled and rotated by the token's position.
void head_norm_rope(std::span<double> v, const std::vector<double>& w, double scale,
                    const std::array<std::int64_t, 3>& position) {
    double squares = 0.0;
    for (const double x : v) {
        squares += x * x;
    }
    const double inverse = 1.0 / std::sqrt(squares / 64.0 + 1e-6);
    for (std::size_t i = 0; i < 64; ++i) {
        v[i] = v[i] * inverse * w[i] * scale;
    }
    constexpr std::array<std::size_t, 3> starts = {0, 16, 40}, widths = {16, 24, 24};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t pair = 0; pair < widths[axis] / 2; ++pair) {
            const double angle = static_cast<double>(position[axis]) *
                                 std::pow(10000.0, -2.0 * static_cast<double>(pair) /
                                                       static_cast<double>(widths[axis]));
            const std::size_t e = starts[axis] + 2 * pair;
            const double a = v[e], b = v[e + 1];
            v[e] = a * std::cos(angle) - b * std::sin(angle);
            v[e + 1] = a * std::sin(angle) + b * std::cos(angle);
        }
    }
}

// h += attention(x); h += SwiGLU(x2), as a block runs, with `norm` making each half's input.
template <class Norm>
void block(Rows& h, std::size_t stage, const Extents& grid, const Model& m, const Norm& norm) {
    const std::int64_t c = kWidths[stage], heads = c / 64, tokens = tokens_of(grid);
    const std::string key = block_key(stage);
    const Rows x = norm(h, 0);
    Rows qkv = linear(x, c, m[key + ".attn.qkv.weight"], &m[key + ".attn.qkv.bias"], 3 * c);
    test::parallel_for(static_cast<std::size_t>(tokens), [&](std::size_t t) {
        const auto ti = static_cast<std::int64_t>(t);
        const std::array<std::int64_t, 3> position = {ti / (grid[1] * grid[2]),
                                                      ti / grid[2] % grid[1], ti % grid[2]};
        const std::span<double> row = std::span(qkv).subspan(t * static_cast<std::size_t>(3 * c),
                                                             static_cast<std::size_t>(3 * c));
        for (std::int64_t head = 0; head < heads; ++head) {
            head_norm_rope(row.subspan(static_cast<std::size_t>(head * 64), 64),
                           m[key + ".attn.q_norm.weight"], 0.125, position);
            head_norm_rope(row.subspan(static_cast<std::size_t>(c + head * 64), 64),
                           m[key + ".attn.k_norm.weight"], 1.0, position);
        }
    });
    Rows attended(static_cast<std::size_t>(tokens * c));
    const Extents& window = kWindows[stage];
    test::parallel_for(static_cast<std::size_t>(tokens), [&](std::size_t t) {
        const auto ti = static_cast<std::int64_t>(t);
        const std::array<std::int64_t, 3> p = {ti / (grid[1] * grid[2]), ti / grid[2] % grid[1],
                                               ti % grid[2]};
        std::array<std::int64_t, 3> start{};
        for (std::size_t a = 0; a < 3; ++a) {
            start[a] = std::clamp(p[a] - window[a] / 2, std::int64_t{0}, grid[a] - window[a]);
        }
        for (std::int64_t head = 0; head < heads; ++head) {
            std::vector<double> scores;
            std::vector<std::int64_t> keys;
            double top = -1e300;
            for (std::int64_t f = start[0]; f < start[0] + window[0]; ++f) {
                for (std::int64_t y = start[1]; y < start[1] + window[1]; ++y) {
                    for (std::int64_t x = start[2]; x < start[2] + window[2]; ++x) {
                        const std::int64_t k = (f * grid[1] + y) * grid[2] + x;
                        double s = 0.0;
                        for (int d = 0; d < 64; ++d) {
                            s += qkv[static_cast<std::size_t>(ti * 3 * c + head * 64 + d)] *
                                 qkv[static_cast<std::size_t>(k * 3 * c + c + head * 64 + d)];
                        }
                        scores.push_back(s);
                        keys.push_back(k);
                        top = std::max(top, s);
                    }
                }
            }
            double total = 0.0;
            for (double& s : scores) {
                s = std::exp(s - top);
                total += s;
            }
            for (int d = 0; d < 64; ++d) {
                double sum = 0.0;
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    sum += scores[j] *
                           qkv[static_cast<std::size_t>(keys[j] * 3 * c + 2 * c + head * 64 + d)];
                }
                attended[static_cast<std::size_t>(ti * c + head * 64 + d)] = sum / total;
            }
        }
    });
    const Rows projected =
        linear(attended, c, m[key + ".attn.proj.weight"], &m[key + ".attn.proj.bias"], c);
    for (std::size_t i = 0; i < h.size(); ++i) {
        h[i] += projected[i];
    }
    const Rows x2 = norm(h, 1);
    const std::int64_t hd = hidden(stage);
    const Rows gate = linear(x2, c, m[key + ".mlp.w_gate.weight"], nullptr, hd);
    Rows up = linear(x2, c, m[key + ".mlp.w_up.weight"], nullptr, hd);
    for (std::size_t i = 0; i < up.size(); ++i) {
        up[i] *= test::silu(gate[i]);
    }
    const Rows down = linear(up, hd, m[key + ".mlp.w_down.weight"], nullptr, c);
    for (std::size_t i = 0; i < h.size(); ++i) {
        h[i] += down[i];
    }
}

// A pixel shuffle of `grid`'s rows: projected channel c (s_t s_h s_w) + (p_t s_h + p_h) s_w + p_w
// to position (t s_t + p_t, y s_h + p_h, x s_w + p_w), the first frame dropped when asked.
Rows shuffle(const Rows& projected, const Extents& grid, std::int64_t out, const Extents& stride,
             bool drop, Extents& placed) {
    const std::int64_t factor = stride[0] * stride[1] * stride[2];
    const std::int64_t first = drop ? 1 : 0;
    placed = {grid[0] * stride[0] - first, grid[1] * stride[1], grid[2] * stride[2]};
    Rows y(static_cast<std::size_t>(tokens_of(placed) * out));
    for (std::int64_t t = 0; t < tokens_of(grid); ++t) {
        const std::int64_t f = t / (grid[1] * grid[2]), r = t / grid[2] % grid[1], x = t % grid[2];
        for (std::int64_t ch = 0; ch < out * factor; ++ch) {
            const std::int64_t c = ch / factor, sub = ch % factor;
            const std::int64_t pt = sub / (stride[1] * stride[2]), ph = sub / stride[2] % stride[1],
                               pw = sub % stride[2];
            const std::int64_t of = f * stride[0] + pt - first;
            if (of < 0) {
                continue;
            }
            const std::int64_t token =
                (of * placed[1] + r * stride[1] + ph) * placed[2] + x * stride[2] + pw;
            y[static_cast<std::size_t>(token * out + c)] =
                projected[static_cast<std::size_t>(t * out * factor + ch)];
        }
    }
    return y;
}

// The final stage's modulation rows at t = 1: shared AdaLN's plus the table, [7][width].
std::vector<double> modulation(const Model& m) {
    Rows sinusoid(256);
    for (int k = 0; k < 128; ++k) {
        const double frequency = std::exp(-std::log(10000.0) * k / 128.0);
        sinusoid[static_cast<std::size_t>(k)] = std::cos(1000.0 * frequency);
        sinusoid[static_cast<std::size_t>(128 + k)] = std::sin(1000.0 * frequency);
    }
    Rows e = linear(sinusoid, 256, m["t_embedder.mlp.0.weight"], &m["t_embedder.mlp.0.bias"],
                    kEmbedding);
    for (double& v : e) {
        v = test::silu(v);
    }
    e = linear(e, kEmbedding, m["t_embedder.mlp.2.weight"], &m["t_embedder.mlp.2.bias"],
               kEmbedding);
    for (double& v : e) {
        v = test::silu(v);
    }
    const std::int64_t c = kWidths[kStages];
    Rows rows =
        linear(e, kEmbedding, m["shared_adaln.proj.weight"], &m["shared_adaln.proj.bias"], 7 * c);
    const std::vector<double>& table = m[block_key(kStages) + ".scale_shift_table"];
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] += table[i];
    }
    return rows;
}

// The tiles' input: the latent, [C][F][H][W] as the GPU reads it, rounded to FP16, denormalized,
// padded to the working floor with the ghost frames, through conv_in and stages 1 to 3.
struct Context {
    Rows features;  // the last deterministic stage's input over the whole clip
    Extents grid{};
    std::int64_t before_h = 0, before_w = 0;
};

Context context_exact(const Model& m, const std::vector<double>& latent, const Extents& l) {
    const Extents padded = {std::max<std::int64_t>(l[0], 3), std::max<std::int64_t>(l[1], 5),
                            std::max<std::int64_t>(l[2], 5)};
    Context out;
    out.before_h = (padded[1] - l[1]) / 2;
    out.before_w = (padded[2] - l[2]) / 2;
    Extents grid = {padded[0] + 2, padded[1], padded[2]};
    Rows x(static_cast<std::size_t>(tokens_of(grid) * kLatentChannels));
    for (std::int64_t f = 0; f < grid[0]; ++f) {
        for (std::int64_t y = 0; y < grid[1]; ++y) {
            for (std::int64_t xx = 0; xx < grid[2]; ++xx) {
                const std::int64_t sf = std::min(f, l[0] - 1);
                const std::int64_t sy = std::clamp(y - out.before_h, std::int64_t{0}, l[1] - 1);
                const std::int64_t sx = std::clamp(xx - out.before_w, std::int64_t{0}, l[2] - 1);
                for (std::int64_t c = 0; c < kLatentChannels; ++c) {
                    const double v =
                        latent[static_cast<std::size_t>(((c * l[0] + sf) * l[1] + sy) * l[2] + sx)];
                    x[static_cast<std::size_t>(
                        ((f * grid[1] + y) * grid[2] + xx) * kLatentChannels + c)] =
                        v * m.statistics.std_of_means.values[static_cast<std::size_t>(c)] +
                        m.statistics.mean_of_means.values[static_cast<std::size_t>(c)];
                }
            }
        }
    }
    Rows h = linear(x, kLatentChannels, m["conv_in.weight"], &m["conv_in.bias"], kWidths[0]);
    for (std::size_t s = 0; s + 1 < kStages; ++s) {
        const std::string key = block_key(s);
        block(h, s, grid, m, [&](const Rows& v, int which) {
            return rms_norm(v, kWidths[s], m[key + (which ? ".norm2.weight" : ".norm1.weight")]);
        });
        const std::int64_t out = kWidths[s + 1];
        const std::int64_t factor = kStrides[s][0] * kStrides[s][1] * kStrides[s][2];
        const std::string up = "upsamples." + std::to_string(s) + ".proj";
        const Rows projected =
            linear(h, kWidths[s], m[up + ".weight"], &m[up + ".bias"], out * factor);
        Extents placed{};
        h = shuffle(projected, grid, out, kStrides[s], kStrides[s][0] > 1, placed);
        grid = placed;
    }
    out.features = std::move(h);
    out.grid = grid;
    return out;
}

// Stage 4 and the final stage of one tile, cells [t0, t1) x [y0, y1) x [x0, x1) of the context,
// with its noise, patchified rows [tokens][48]: its raw frames [F][H][W][3].
Rows tile_exact(const Model& m, const Context& ctx, const std::array<std::int64_t, 6>& cells,
                bool origin, bool trailing, const std::vector<double>& noise, Extents& final) {
    const std::int64_t c4 = kWidths[kStages - 1], c5 = kWidths[kStages];
    const auto [t0, t1, y0, y1, x0, x1] = cells;
    Extents grid = {t1 - t0, y1 - y0, x1 - x0};
    Rows h(static_cast<std::size_t>(tokens_of(grid) * c4));
    for (std::int64_t f = 0; f < grid[0]; ++f) {
        for (std::int64_t y = 0; y < grid[1]; ++y) {
            for (std::int64_t x = 0; x < grid[2]; ++x) {
                const std::int64_t from = ((f + t0) * ctx.grid[1] + y + y0) * ctx.grid[2] + x + x0;
                const std::int64_t to = (f * grid[1] + y) * grid[2] + x;
                std::copy_n(ctx.features.begin() + from * c4, c4, h.begin() + to * c4);
            }
        }
    }
    const std::string key4 = block_key(kStages - 1);
    block(h, kStages - 1, grid, m, [&](const Rows& v, int which) {
        return rms_norm(v, c4, m[key4 + (which ? ".norm2.weight" : ".norm1.weight")]);
    });
    const std::string up = "upsamples." + std::to_string(kStages - 1) + ".proj";
    const Rows projected = linear(h, c4, m[up + ".weight"], &m[up + ".bias"], c5 * 8);
    Extents placed{};
    Rows context = shuffle(projected, grid, c5, kStrides[kStages - 1], origin, placed);
    final = placed;
    if (trailing) {
        final[0] = placed[0] - std::min<std::int64_t>(16, std::max<std::int64_t>(placed[0] - 3, 0));
        context.resize(static_cast<std::size_t>(tokens_of(final) * c5));
    }
    const std::int64_t tokens = tokens_of(final);
    Rows x = linear(noise, kPixels, m["conv_in_x_t.weight"], &m["conv_in_x_t.bias"], c5);
    const std::vector<double> mod = modulation(m);
    const std::string key5 = block_key(kStages);
    const Rows projected_context =
        linear(context, c5, m[key5 + ".context_proj.weight"], &m[key5 + ".context_proj.bias"], c5);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] += projected_context[i];
    }
    block(x, kStages, final, m, [&](const Rows& v, int which) {
        Rows y = rms_norm(v, c5, m[key5 + (which ? ".norm2.weight" : ".norm1.weight")]);
        const std::size_t scale = which ? 3 : 0, shift = which ? 4 : 1;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const std::size_t ch = i % static_cast<std::size_t>(c5);
            y[i] = y[i] * (1.0 + mod[scale * static_cast<std::size_t>(c5) + ch]) +
                   mod[shift * static_cast<std::size_t>(c5) + ch];
        }
        return y;
    });
    const Rows out = linear(rms_norm(x, c5, m["norm_out.weight"]), c5, m["conv_out.weight"],
                            &m["conv_out.bias"], kPixels);
    // Unpatchified: channel c * 16 + 4 w_off + h_off to pixel (y * 4 + h_off, x * 4 + w_off).
    const std::int64_t height = final[1] * kPatch, width = final[2] * kPatch;
    Rows frames(static_cast<std::size_t>(final[0] * height * width * 3));
    for (std::int64_t t = 0; t < tokens; ++t) {
        const std::int64_t f = t / (final[1] * final[2]), r = t / final[2] % final[1],
                           xx = t % final[2];
        for (std::int64_t ch = 0; ch < kPixels; ++ch) {
            const std::int64_t c = ch / 16, w_off = ch % 16 / 4, h_off = ch % 4;
            frames[static_cast<std::size_t>(
                ((f * height + r * kPatch + h_off) * width + xx * kPatch + w_off) * 3 + c)] =
                out[static_cast<std::size_t>(t * kPixels + ch)];
        }
    }
    return frames;
}

// ---- Tiles, as the decoder plans and blends them ---------------------------------------------

struct Collector : ltx2::FrameSink {
    std::vector<std::uint16_t> bits;
    std::int64_t next = 0;
    bool in_order = true;

    void consume(const runtime::TensorView& frames, std::int64_t first_frame) override {
        in_order = in_order && first_frame == next && frames.rank == 4 &&
                   frames.dtype == DType::f16 && frames.dim(3) == 3;
        next = first_frame + frames.dim(0);
        const auto data = frames.host.values<std::uint16_t>();
        bits.insert(bits.end(), data.begin(), data.begin() + frames.numel());
    }
};

// The decode in double under `plan`: the tiles in the decoder's order, each with the noise the
// GPU draws for it (its stream redrawn), blended with the raw tile above, then the one to the
// left, groups blended over the frames they share, cropped to the content.
std::vector<double> decode_exact(runtime::Gpu& gpu, const Model& m,
                                 const std::vector<double>& latent, const Extents& l,
                                 const DiffusionTilePlan& plan, std::uint64_t seed) {
    const Context ctx = context_exact(m, latent, l);
    const std::int64_t frames = 1 + (l[0] - 1) * 8, height = l[1] * 32, width = l[2] * 32;
    const std::int64_t content = ctx.grid[0] - 8;
    const std::int64_t tile_t = plan.tile_frames ? plan.tile_frames / 2 : content;
    const std::int64_t stride_t =
        plan.tile_frames ? (plan.tile_frames - plan.overlap_frames) / 2 : tile_t;
    const std::int64_t tile_s = plan.tile_pixels ? plan.tile_pixels / 8 : 0;
    const std::int64_t stride_s =
        plan.tile_pixels ? (plan.tile_pixels - plan.overlap_pixels) / 8 : 0;
    const auto times = ltx2::tile_intervals(content, tile_t, stride_t, 3);
    const auto rows = ltx2::tile_intervals(ctx.grid[1], tile_s ? tile_s : ctx.grid[1],
                                           tile_s ? stride_s : ctx.grid[1], 3);
    const auto columns = ltx2::tile_intervals(ctx.grid[2], tile_s ? tile_s : ctx.grid[2],
                                              tile_s ? stride_s : ctx.grid[2], 3);
    const std::int64_t blend_t = (tile_t - stride_t) * 2;
    const std::int64_t blend_s = tile_s ? (tile_s - stride_s) * 8 : 0;
    const kernels::TorchMpsNormal normal(gpu);
    kernels::NoiseStream stream(normal, seed);
    const std::int64_t frame = height * width * 3;
    std::vector<double> out;
    std::vector<double> previous;  // the previous group, unblended
    std::int64_t previous_frames = 0;
    for (std::size_t ti = 0; ti < times.size(); ++ti) {
        const bool origin = times[ti][0] == 0, trailing = times[ti][1] == content;
        const std::int64_t t1 = trailing ? ctx.grid[0] : times[ti][1];
        std::vector<double> group;
        std::int64_t group_frames = 0;
        std::vector<std::vector<double>> above;
        std::vector<Extents> above_size;
        for (std::size_t yi = 0; yi < rows.size(); ++yi) {
            std::vector<std::vector<double>> raw_row;
            std::vector<Extents> raw_size;
            for (std::size_t xi = 0; xi < columns.size(); ++xi) {
                // The tile's grid, for its noise's shape.
                const Extents cells = {t1 - times[ti][0], rows[yi][1] - rows[yi][0],
                                       columns[xi][1] - columns[xi][0]};
                Extents final = {cells[0] * 2 - (origin ? 1 : 0), cells[1] * 2, cells[2] * 2};
                if (trailing) {
                    final[0] -= std::min<std::int64_t>(16, std::max<std::int64_t>(final[0] - 3, 0));
                }
                const std::int64_t tokens = tokens_of(final);
                runtime::Buffer drawn = gpu.new_buffer(
                    static_cast<std::size_t>(tokens * kPixels) * 2, runtime::Storage::shared,
                    runtime::Residency::activations, "test noise");
                const kernels::NoisePatches patches{3, final[0], final[1] * kPatch,
                                                    final[2] * kPatch, kPatch};
                runtime::CommandBuffer commands = gpu.begin("test noise");
                stream.normal(commands, runtime::view(drawn, DType::f16, {tokens, kPixels}),
                              {.mlx_values = DType::f16, .patches = &patches});
                gpu.wait(gpu.commit(commands));
                std::vector<double> noise(static_cast<std::size_t>(tokens * kPixels));
                for (std::size_t i = 0; i < noise.size(); ++i) {
                    noise[i] = static_cast<double>(drawn.bytes().load<_Float16>(i));
                }
                Extents got{};
                std::vector<double> tile = tile_exact(
                    m, ctx,
                    {times[ti][0], t1, rows[yi][0], rows[yi][1], columns[xi][0], columns[xi][1]},
                    origin, trailing, noise, got);
                const std::int64_t tf = got[0], th = got[1] * kPatch, tw = got[2] * kPatch;
                std::vector<double> blended = tile;
                if (yi > 0) {
                    const std::vector<double>& a = above[xi];
                    const std::int64_t ah = above_size[xi][1];
                    const std::int64_t e = std::min({ah, th, blend_s});
                    for (std::int64_t f = 0; f < tf; ++f) {
                        for (std::int64_t y = 0; y < e; ++y) {
                            const double alpha = static_cast<double>(y) / static_cast<double>(e);
                            for (std::int64_t x = 0; x < tw * 3; ++x) {
                                double& v =
                                    blended[static_cast<std::size_t>((f * th + y) * tw * 3 + x)];
                                v = a[static_cast<std::size_t>((f * ah + ah - e + y) * tw * 3 +
                                                               x)] *
                                        (1 - alpha) +
                                    v * alpha;
                            }
                        }
                    }
                }
                if (xi > 0) {
                    const std::vector<double>& left = raw_row.back();
                    const std::int64_t lw = raw_size.back()[2];
                    const std::int64_t e = std::min({lw, tw, blend_s});
                    for (std::int64_t f = 0; f < tf; ++f) {
                        for (std::int64_t y = 0; y < th; ++y) {
                            for (std::int64_t x = 0; x < e; ++x) {
                                const double alpha =
                                    static_cast<double>(x) / static_cast<double>(e);
                                for (int c = 0; c < 3; ++c) {
                                    double& v = blended[static_cast<std::size_t>(
                                        ((f * th + y) * tw + x) * 3 + c)];
                                    v = left[static_cast<std::size_t>(
                                            ((f * th + y) * lw + lw - e + x) * 3 + c)] *
                                            (1 - alpha) +
                                        v * alpha;
                                }
                            }
                        }
                    }
                }
                // The kept part, placed into the working canvas and cropped to the content.
                const std::int64_t keep_h = yi + 1 < rows.size() ? stride_s * 8 : th;
                const std::int64_t keep_w = xi + 1 < columns.size() ? stride_s * 8 : tw;
                if (group.empty()) {
                    group_frames = tf;
                    group.assign(static_cast<std::size_t>(tf * frame), 0.0);
                }
                for (std::int64_t f = 0; f < tf; ++f) {
                    for (std::int64_t y = 0; y < keep_h; ++y) {
                        const std::int64_t oy = rows[yi][0] * 8 + y - ctx.before_h * 32;
                        for (std::int64_t x = 0; x < keep_w; ++x) {
                            const std::int64_t ox = columns[xi][0] * 8 + x - ctx.before_w * 32;
                            if (oy < 0 || ox < 0 || oy >= height || ox >= width) {
                                continue;
                            }
                            for (int c = 0; c < 3; ++c) {
                                group[static_cast<std::size_t>(
                                    ((f * height + oy) * width + ox) * 3 + c)] =
                                    blended[static_cast<std::size_t>(((f * th + y) * tw + x) * 3 +
                                                                     c)];
                            }
                        }
                    }
                }
                raw_row.push_back(std::move(tile));
                raw_size.push_back({tf, th, tw});
            }
            above = std::move(raw_row);
            above_size = std::move(raw_size);
        }
        // The group blended with the previous one, its frames up to the next group's start.
        std::vector<double> processed = group;
        if (!previous.empty()) {
            const std::int64_t e = std::min({previous_frames, group_frames, blend_t});
            for (std::int64_t f = 0; f < e; ++f) {
                const double alpha = static_cast<double>(f) / static_cast<double>(e);
                for (std::int64_t i = 0; i < frame; ++i) {
                    double& v = processed[static_cast<std::size_t>(f * frame + i)];
                    v = previous[static_cast<std::size_t>((previous_frames - e + f) * frame + i)] *
                            (1 - alpha) +
                        v * alpha;
                }
            }
        }
        const bool last = ti + 1 == times.size();
        std::int64_t emit = last ? group_frames : stride_t * 2 - (ti == 0 ? 1 : 0);
        emit = std::min(emit, frames - static_cast<std::int64_t>(out.size()) / frame);
        out.insert(out.end(), processed.begin(), processed.begin() + emit * frame);
        previous = std::move(group);
        previous_frames = group_frames;
    }
    return out;
}

// ---- Checks ----------------------------------------------------------------------------------

// The FP16 decoder's rounding through its five stages measures 0.10% of the frames' RMS and
// 0.17% of their largest value here; a misrouted stage, window, shuffle, noise row or tile is
// wrong by the frames' full size.
constexpr double kRmsRelative = 1.0 / 128;
constexpr double kMaxRelative = 1.0 / 64;

struct Latent {
    Extents shape{};
    Stored values;                // BF16 [C][F][H][W]
    std::vector<double> rounded;  // each value as the decoder reads it, rounded to FP16
};

Latent make_latent(const Extents& shape) {
    Latent l;
    l.shape = shape;
    l.values = test::normal_values(static_cast<std::size_t>(kLatentChannels * tokens_of(shape)),
                                   1.0f, DType::bf16, 99);
    for (const double v : l.values.values) {
        l.rounded.push_back(test::fp16(v));
    }
    return l;
}

DiffusionVideoDecoder::Options options(std::uint64_t seed = 42) {
    DiffusionVideoDecoder::Options o;
    o.seed = seed;
    o.noise = NoiseBackend::torch_mps;
    o.tiles.tile_frames = 0;
    return o;
}

std::vector<std::uint16_t> decode(runtime::Gpu& gpu, const std::filesystem::path& path,
                                  const Latent& l, const DiffusionVideoDecoder::Options& o,
                                  const DiffusionTilePlan* plan, bool token_major = false) {
    const runtime::SafetensorsFile file(path);
    DiffusionVideoDecoder decoder(gpu, file, o);
    runtime::Buffer buffer = gpu.new_buffer(l.values.bits.size() * 2, runtime::Storage::shared,
                                            runtime::Residency::activations, "latent");
    const std::int64_t pixels = tokens_of(l.shape);
    if (token_major) {
        std::vector<std::uint16_t> tokens(l.values.bits.size());
        for (std::int64_t c = 0; c < kLatentChannels; ++c) {
            for (std::int64_t p = 0; p < pixels; ++p) {
                tokens[static_cast<std::size_t>(p * kLatentChannels + c)] =
                    l.values.bits[static_cast<std::size_t>(c * pixels + p)];
            }
        }
        buffer.bytes().copy_from(std::as_bytes(std::span(tokens)));
    } else {
        buffer.bytes().copy_from(std::as_bytes(std::span(l.values.bits)));
    }
    const runtime::TensorView latent =
        token_major ? ltx2::channels_first_view(
                          runtime::view(buffer, DType::bf16, {pixels, kLatentChannels}), l.shape[0],
                          l.shape[1], l.shape[2])
                    : runtime::view(buffer, DType::bf16,
                                    {kLatentChannels, l.shape[0], l.shape[1], l.shape[2]});
    Collector frames;
    runtime::run_concurrently(decoder.pipeline_builds(l.shape[0], l.shape[1], l.shape[2], plan));
    const std::uint64_t built = runtime::pipeline_builds();
    decoder.decode(latent, frames, plan);
    KINOMTL_EXPECT(runtime::pipeline_builds() == built,
                   "a decode builds no pipeline, " +
                       std::to_string(runtime::pipeline_builds() - built) + " built");
    const std::int64_t total = 1 + (l.shape[0] - 1) * 8;
    KINOMTL_EXPECT(frames.in_order && frames.next == total,
                   "the frames did not arrive once each, in order");
    return frames.bits;
}

void check(runtime::Gpu& gpu, const Model& m, const Latent& l, const DiffusionTilePlan& plan,
           const std::vector<std::uint16_t>& bits, const std::string& name) {
    const std::vector<double> exact = decode_exact(gpu, m, l.rounded, l.shape, plan, 42);
    KINOMTL_EXPECT(bits.size() == exact.size(), name + ": the frames have the wrong size");
    if (bits.size() != exact.size()) {
        return;
    }
    const test::Deviation error =
        test::measure(runtime::HostBytes(std::as_bytes(std::span(bits))), exact);
    std::print(
        "{}: max |error| {:.3g} of max {:.3g} ({:.3g}), rms error {:.3g} of rms {:.3g} "
        "({:.3g})\n",
        name.c_str(), error.max_abs, error.max_ref, error.max_abs / error.max_ref, error.rms,
        error.ref_rms, error.rms / error.ref_rms);
    KINOMTL_EXPECT(error.finite, name + ": a frame is not finite");
    KINOMTL_EXPECT(error.rms <= kRmsRelative * error.ref_rms,
                   name + ": the RMS error is too large");
    KINOMTL_EXPECT(error.max_abs <= kMaxRelative * error.max_ref,
                   name + ": the largest error is too large");
}

// The plans of a 721-frame decode, and refusals, without the GPU's work.
void check_plans(runtime::Gpu& gpu, const std::filesystem::path& path) {
    const std::vector<std::int64_t> ladder = ltx2::equalized_temporal_tiles(361);
    const std::vector<std::int64_t> expected = {384, 264, 208, 168, 144, 128};
    KINOMTL_EXPECT(ladder.size() >= expected.size() &&
                       std::equal(expected.begin(), expected.end(), ladder.begin()),
                   "721 frames tile in 384, 264, 208, 168, 144 and 128 frames for 2 to 7 tiles");
    const auto three = ltx2::tile_intervals(361, 132, 120, 6);
    KINOMTL_EXPECT(three.size() == 3 && three[1][0] == 120 && three[2][1] == 361,
                   "264-frame tiles overlapping by 24 cut 721 frames in three");
    const auto merged = ltx2::tile_intervals(100, 40, 30, 15);
    KINOMTL_EXPECT(merged.size() == 3 && merged.back()[0] == 60 && merged.back()[1] == 100,
                   "a last tile shorter than the minimum merges into the one before");

    const runtime::SafetensorsFile file(path);
    DiffusionVideoDecoder::Options automatic = options();
    automatic.tiles.tile_frames.reset();
    const DiffusionVideoDecoder decoder(gpu, file, automatic);
    // A 1024x576x721 decode at this small width: one pass needs most, then fewer tiles first.
    const std::int64_t f = 91, h = 18, w = 32;
    const std::size_t one = decoder.buffer_bytes(f, h, w, {});
    KINOMTL_EXPECT(decoder.plan(f, h, w, one) == DiffusionTilePlan{},
                   "with room for one pass the plan is one pass");
    const std::size_t two = decoder.buffer_bytes(f, h, w, {384, 24, 0, 0});
    KINOMTL_EXPECT(two < one && decoder.plan(f, h, w, two) == (DiffusionTilePlan{384, 24, 0, 0}),
                   "just under one pass's need, two 384-frame tiles");
    const std::size_t three_bytes = decoder.buffer_bytes(f, h, w, {264, 24, 0, 0});
    KINOMTL_EXPECT(decoder.plan(f, h, w, three_bytes) == (DiffusionTilePlan{264, 24, 0, 0}),
                   "then three 264-frame tiles");
    test::expect_refused([&] { (void)decoder.plan(f, h, w, 1 << 20); }, "a budget no plan fits",
                         "no tile plan fits the 1 MiB");
    // One pass of a decode whose final stage holds more noise than one draw takes.
    const DiffusionVideoDecoder single(gpu, file, options());
    test::expect_refused([&] { (void)single.plan(200, 60, 60, ~std::size_t{0}); },
                         "an unaddressable one-pass plan", "past what the kernels");
}

void check_overflow(runtime::Gpu& gpu, const std::filesystem::path& directory, const Latent& l) {
    const std::filesystem::path path = directory / "loud_decoder.safetensors";
    write_model(path, 7, {{"conv_out.bias", 1.0e6f}});
    test::expect_refused([&] { decode(gpu, path, l, options(), nullptr); },
                         "an output past FP16's range",
                         "tile 1 of 1 decoded to frames that are not finite; the FP16 decoder "
                         "overflowed. A decode restart with --video-vae conv re-decodes with the "
                         "conv decoder");
}

}  // namespace

int main() {
    return kinomtl::test::run("diffusion_video_decoder", [] {
        const test::TemporaryDirectory directory;
        const std::filesystem::path path = directory.path / "ltx-2.5-video-vae-bf16.safetensors";
        const Model model = write_model(path, 7);
        runtime::Gpu gpu;
        // Smaller than the 3 x 5 x 5 floor on every axis: padded and cropped back.
        const Latent small = make_latent({2, 3, 4});
        const std::vector<std::uint16_t> one = decode(gpu, path, small, options(), nullptr);
        check(gpu, model, small, {}, one, "one pass");
        KINOMTL_EXPECT(decode(gpu, path, small, options(), nullptr, true) == one,
                       "the token-major latent decodes to other bits");
        const DiffusionTilePlan covering{64, 8, 0, 0};
        KINOMTL_EXPECT(decode(gpu, path, small, options(), &covering) == one,
                       "one tile covering the latent decodes to other bits than one pass");
        KINOMTL_EXPECT(decode(gpu, path, small, options(), nullptr) == one,
                       "the seed decodes to other bits a second time");
        KINOMTL_EXPECT(decode(gpu, path, small, options(43), nullptr) != one,
                       "another seed decodes to the same bits");
        // Temporal and spatial tiles at once: two groups of three by three tiles.
        const DiffusionTilePlan tiled{16, 8, 96, 32};
        check(gpu, model, small, tiled, decode(gpu, path, small, options(), &tiled), "tiled");
        check_overflow(gpu, directory.path, small);
        check_plans(gpu, path);
    });
}
