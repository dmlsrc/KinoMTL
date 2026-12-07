#include "engine/models/ltx2/diffusion_video_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "engine/kernels/neighborhood_attention.hpp"
#include "engine/kernels/noise.hpp"
#include "engine/kernels/product.hpp"
#include "engine/kernels/rms_norm.hpp"
#include "engine/kernels/values.hpp"
#include "engine/kernels/winograd.hpp"
#include "engine/layers/linear.hpp"
#include "engine/layers/weights.hpp"
#include "engine/models/ltx2/kernels/diffusion_decoder.hpp"
#include "engine/models/ltx2/kernels/modulation.hpp"
#include "engine/models/ltx2/kernels/vae.hpp"
#include "engine/models/ltx2/model_files.hpp"
#include "engine/models/ltx2/timestep.hpp"
#include "engine/models/ltx2/transformer_weights.hpp"
#include "kinomtl/error.hpp"
#include "kinomtl/text/json.hpp"

namespace kinomtl::ltx2 {

namespace {

using kernels::ChannelPlacement;
using kernels::Extents3;
using kernels::VolumeShape;
using runtime::Buffer;
using runtime::DType;
using runtime::Residency;
using runtime::Signal;
using runtime::Storage;
using runtime::TensorView;
using Kind = text::JsonValue::Kind;

constexpr Require require("LTX diffusion video decoder: ");

constexpr float kNormEps = 1e-6f;
// The modulation rows in shared AdaLN's order: scale, shift and gate of the attention, of the
// SwiGLU, and the context's gate.
constexpr int kModulationRows = 7;
constexpr int kScaleMsa = 0, kShiftMsa = 1, kScaleMlp = 3, kShiftMlp = 4;
// A SwiGLU chunk's gate and up product takes at most this many bytes: 262,144 rows at the final
// stage, where piece 2's measurement found that the products plateau.
constexpr std::int64_t kChunkBytes = std::int64_t{1} << 30;
// The automatic plan's overlaps and lengths, as the reference tiles: 24 frames, 64 pixels;
// temporal tiles of at least 64 frames rank before shorter ones.
constexpr std::int64_t kOverlapFrames = 24;
constexpr std::int64_t kOverlapPixels = 64;
constexpr std::int64_t kShortestTile = 16;
constexpr std::int64_t kShortestRankedTile = 64;
constexpr std::array<std::int64_t, 6> kSpatialTiles = {1024, 768, 512, 256, 128, 64};

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }
std::int64_t tokens_of(const Extents& grid) { return grid[0] * grid[1] * grid[2]; }
Extents3 extents3(const Extents& e) { return {e[0], e[1], e[2]}; }

// Rows [first, first + count) of a dense view's first axis.
TensorView rows_of(const TensorView& view, std::int64_t first, std::int64_t count) {
    std::vector<std::int64_t> shape;
    for (int axis = 0; axis < view.rank; ++axis) {
        shape.push_back(view.dim(axis));
    }
    const std::int64_t row = view.numel() / shape[0];
    shape[0] = count;
    const std::size_t size = runtime::dtype_size(view.dtype);
    const auto offset = static_cast<std::size_t>(first * row) * size;
    return TensorView::dense(
        view.dtype, shape, view.address + offset,
        view.host.size() == 0
            ? runtime::HostBytes()
            : view.host.subspan(offset, static_cast<std::size_t>(count * row) * size));
}

// F16 rows at a GPU address: a signal for the products, a matrix view for the other kernels.
Signal rows_at(std::uint64_t address, std::int64_t rows, std::int64_t channels) {
    Signal signal;
    signal.dtype = DType::f16;
    signal.length = rows;
    signal.channels = channels;
    signal.address = address;
    return signal;
}
TensorView matrix_at(std::uint64_t address, std::int64_t rows, std::int64_t columns) {
    const std::int64_t shape[] = {rows, columns};
    return TensorView::dense(DType::f16, shape, address, runtime::HostBytes());
}

// FP16 frames [count, height, width, 3] from `first` of a shared buffer, for the sink.
TensorView frames_in(const Buffer& buffer, std::size_t offset, std::int64_t first,
                     std::int64_t count, std::int64_t height, std::int64_t width) {
    const auto frame = static_cast<std::size_t>(height * width * 3) * 2;
    const std::int64_t shape[] = {count, height, width, 3};
    const std::size_t start = offset + static_cast<std::size_t>(first) * frame;
    return TensorView::dense(
        DType::f16, shape, buffer.gpu_address() + start,
        buffer.bytes().subspan(start, static_cast<std::size_t>(count) * frame));
}

// The integer setting `name` of a config object, or `fallback` when it is absent.
std::int64_t setting(const text::JsonValue& config, std::string_view name, std::int64_t fallback,
                     const std::string& path) {
    const text::JsonValue* value = config.find(name);
    if (value == nullptr) {
        return fallback;
    }
    require(value->is(Kind::integer),
            path + ": the config's " + std::string(name) + " must be an integer");
    return value->integer();
}

// A list of three integers, a window or a stride.
Extents triple(const text::JsonValue& value, const std::string& what) {
    require(value.is(Kind::array) && value.array().size() == 3,
            what + " must be a list of three integers");
    Extents e{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const text::JsonValue& item = value.array()[axis];
        require(item.is(Kind::integer) && item.integer() > 0,
                what + " must be a list of three positive integers");
        e[axis] = item.integer();
    }
    return e;
}

// A stage's buffer needs: its feature, and its work region (the normalized rows, then Q, K and
// V, or a SwiGLU chunk's gate and up product and its activation).
struct StageNeed {
    std::int64_t feature = 0;
    std::int64_t work = 0;
};
std::int64_t chunk_rows(std::int64_t hidden) {
    return std::max<std::int64_t>(32, kChunkBytes / (4 * hidden));
}
StageNeed stage_need(std::int64_t tokens, std::int64_t channels, std::int64_t hidden) {
    const std::int64_t feature = tokens * channels;
    const std::int64_t chunk = std::min(tokens, chunk_rows(hidden));
    return {feature, feature + std::max(3 * feature, chunk * 3 * hidden)};
}

}  // namespace

std::vector<std::array<std::int64_t, 2>> tile_intervals(std::int64_t length, std::int64_t tile,
                                                        std::int64_t stride,
                                                        std::int64_t min_size) {
    require(length >= 1 && tile >= 1 && stride >= 1,
            "tile intervals need a positive length, tile and stride");
    if (length <= tile) {
        return {{0, length}};
    }
    std::vector<std::int64_t> starts;
    for (std::int64_t start = 0; start < length; start += stride) {
        starts.push_back(start);
    }
    while (starts.size() > 1 && length - starts.back() < min_size) {
        starts.pop_back();
    }
    std::vector<std::array<std::int64_t, 2>> intervals;
    for (std::size_t index = 0; index + 1 < starts.size(); ++index) {
        intervals.push_back({starts[index], std::min(starts[index] + tile, length)});
    }
    intervals.push_back({starts.back(), length});
    return intervals;
}

std::vector<std::int64_t> equalized_temporal_tiles(std::int64_t stage4_frames) {
    // Stage-4 context frames per decoded frame, and the shortest tile stage 4 runs.
    constexpr std::int64_t kScale = 2, kMinTile = 6;
    std::vector<std::int64_t> sizes;
    for (std::int64_t count = 2; count <= stage4_frames; ++count) {
        // The shortest multiple of 8 whose intervals number `count`: the count only falls as
        // the tile grows, so step up from the overlap-free length.
        std::int64_t size = std::max(kShortestTile, ceil_div(2 * stage4_frames, 8 * count) * 8);
        std::size_t tiles = 0;
        while (true) {
            const std::int64_t tile = size / kScale;
            if (tile >= stage4_frames) {
                return sizes;
            }
            const std::int64_t overlap = std::min(kOverlapFrames, size - 8) / kScale;
            tiles = tile_intervals(stage4_frames, tile, tile - overlap, kMinTile).size();
            if (tiles <= static_cast<std::size_t>(count)) {
                break;
            }
            size += 8;
        }
        if (tiles == static_cast<std::size_t>(count) && (sizes.empty() || size < sizes.back())) {
            sizes.push_back(size);
        }
        if (size <= kShortestTile) {
            return sizes;
        }
    }
    return sizes;
}

DiffusionDecoderConfig DiffusionDecoderConfig::from_file(const runtime::SafetensorsFile& file,
                                                         const std::string& prefix) {
    const std::string path = file.path().string();
    DiffusionDecoderConfig c;
    // The shipped checkpoint's shape, which a file without a config takes.
    c.stage_channels = {2048, 1024, 512, 512, 256};
    c.stage_depths = {4, 6, 4, 2, 8};
    c.stage_windows = {{3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}, {11, 11, 11}};
    c.upsamples = {{{1, 2, 2}, 2}, {{2, 1, 1}, 2}, {{2, 2, 2}, 1}, {{2, 2, 2}, 2}};
    const auto found = file.metadata().find("config");
    if (found != file.metadata().end()) {
        const text::JsonValue root = text::parse_json(std::as_bytes(std::span(found->second)));
        const text::JsonValue* vae = root.find("vae");
        const text::JsonValue& top = vae != nullptr ? *vae : root;
        const text::JsonValue* d = top.find("decoder");
        require(d != nullptr && d->is(Kind::object), path + ": the config has no decoder");
        if (const text::JsonValue* type = top.find("model_output_type"); type != nullptr) {
            require(type->is(Kind::string) && type->string() == "x0",
                    path + ": the decoder predicts " +
                        (type->is(Kind::string) ? type->string() : std::string("?")) +
                        ", and KinoMTL's decodes an x0 model");
        }
        require(setting(*d, "default_num_inference_steps", 1, path) == 1,
                path + ": the decoder takes more than one step, and KinoMTL's takes one");
        for (const auto& [name, value] :
             {std::pair<std::string_view, std::string_view>{"resampler_kind", "linear"},
              {"spatial_padding_mode", "zeros"}}) {
            if (const text::JsonValue* v = d->find(name); v != nullptr) {
                require(v->is(Kind::string) && v->string() == value,
                        path + ": the decoder's " + std::string(name) + " is not " +
                            std::string(value));
            }
        }
        c.latent_channels = static_cast<int>(setting(*d, "in_channels", 128, path));
        c.out_channels = static_cast<int>(setting(*d, "out_channels", 3, path));
        c.patch_size = static_cast<int>(setting(*d, "patch_size", 4, path));
        c.head_dim = static_cast<int>(setting(*d, "head_dim", 64, path));
        c.timestep_embedding = static_cast<int>(setting(*d, "t_emb_dim", 384, path));
        if (const text::JsonValue* m = d->find("timestep_scale_multiplier"); m != nullptr) {
            require(m->is(Kind::integer) || m->is(Kind::real),
                    path + ": the timestep multiplier must be a number");
            c.timestep_multiplier = m->real();
        }
        const auto integers = [&](std::string_view name) {
            const text::JsonValue* list = d->find(name);
            require(list != nullptr && list->is(Kind::array),
                    path + ": the decoder's " + std::string(name) + " must be a list");
            std::vector<int> values;
            for (const text::JsonValue& item : list->array()) {
                require(
                    item.is(Kind::integer) && item.integer() > 0,
                    path + ": the decoder's " + std::string(name) + " must be positive integers");
                values.push_back(static_cast<int>(item.integer()));
            }
            return values;
        };
        c.stage_channels = integers("stage_channels");
        c.stage_depths = integers("stage_depths");
        const text::JsonValue* windows = d->find("stage_kernels");
        require(windows != nullptr && windows->is(Kind::array),
                path + ": the decoder's stage_kernels must be a list");
        c.stage_windows.clear();
        for (const text::JsonValue& w : windows->array()) {
            c.stage_windows.push_back(triple(w, path + ": a stage kernel"));
        }
        const text::JsonValue* ups = d->find("upsamples");
        require(ups != nullptr && ups->is(Kind::array), path + ": the decoder needs upsamples");
        c.upsamples.clear();
        for (const text::JsonValue& u : ups->array()) {
            require(u.is(Kind::array) && u.array().size() == 2 && u.array()[1].is(Kind::integer) &&
                        u.array()[1].integer() > 0,
                    path + ": an upsample must be a stride and a reduction");
            c.upsamples.push_back({triple(u.array()[0], path + ": an upsample's stride"),
                                   static_cast<int>(u.array()[1].integer())});
        }
        if (const text::JsonValue* last = d->find("stage5_kernel"); last != nullptr) {
            const Extents window = triple(*last, path + ": stage5_kernel");
            if (c.stage_windows.size() == c.upsamples.size()) {
                c.stage_windows.push_back(window);
            }
            require(c.stage_windows.back() == window,
                    path + ": the final stage's kernel differs from stage5_kernel");
        }
    }
    const std::size_t stages = c.upsamples.size();
    require(stages >= 1 && c.stage_channels.size() == stages + 1 &&
                c.stage_depths.size() == stages + 1 && c.stage_windows.size() == stages + 1,
            path + ": the decoder's stage lists do not have one more entry than its upsamples");
    require(c.head_dim == 64, path + ": the decoder's heads are " + std::to_string(c.head_dim) +
                                  " wide, and its attention takes 64");
    for (std::size_t s = 0; s <= stages; ++s) {
        require(c.stage_channels[s] % c.head_dim == 0,
                path + ": stage " + std::to_string(s + 1) + "'s width is not whole heads");
        for (const std::int64_t k : c.stage_windows[s]) {
            require(k % 2 == 1 && k <= 11, path + ": stage " + std::to_string(s + 1) +
                                               "'s window must be odd and at most 11");
        }
        if (s < stages) {
            require(c.stage_channels[s] % c.upsamples[s].reduction == 0 &&
                        c.stage_channels[s + 1] == c.stage_channels[s] / c.upsamples[s].reduction,
                    path + ": stage " + std::to_string(s + 2) +
                        "'s width is not the stage before's over its upsample's reduction");
            const Extents& st = c.upsamples[s].stride;
            require(st[0] <= 2 && st[1] >= 1 && st[2] >= 1,
                    path + ": an upsample doubles time at most");
        }
    }
    const auto check = [&](const std::string& name, std::vector<std::int64_t> shape) {
        const runtime::TensorInfo* info = file.find(prefix + name);
        require(info != nullptr && info->shape == shape,
                path + ": " + prefix + name + " must be " + runtime::shape_text(shape) +
                    (info == nullptr ? std::string(", and is missing")
                                     : ", not " + runtime::shape_text(info->shape)));
    };
    // The widths the config names, against the tensors that carry them.
    const std::int64_t final_channels = c.final_channels();
    const std::int64_t pixels = std::int64_t{c.out_channels} * c.patch_size * c.patch_size;
    check("conv_in.weight", {c.stage_channels[0], c.latent_channels});
    check("conv_in_x_t.weight", {final_channels, pixels});
    check("conv_out.weight", {pixels, final_channels});
    check("t_embedder.mlp.0.weight", {c.timestep_embedding, 256});
    check("shared_adaln.proj.weight", {kModulationRows * final_channels, c.timestep_embedding});
    return c;
}

int DiffusionDecoderConfig::hidden(std::size_t stage) const {
    return (stage_channels.at(stage) * 4 + 15) / 16 * 16;
}

int DiffusionDecoderConfig::time_scale() const {
    int scale = 1;
    for (const Upsample& u : upsamples) {
        scale *= static_cast<int>(u.stride[0]);
    }
    return scale;
}

int DiffusionDecoderConfig::space_scale() const {
    int scale = patch_size;
    for (const Upsample& u : upsamples) {
        scale *= static_cast<int>(u.stride[1]);
    }
    return scale;
}

Extents DiffusionDecoderConfig::minimum_latent() const {
    Extents cumulative{1, 1, 1}, minimum{1, 1, 1};
    for (std::size_t s = 0; s < upsamples.size(); ++s) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            minimum[axis] =
                std::max(minimum[axis], ceil_div(stage_windows[s][axis], cumulative[axis]));
            cumulative[axis] *= upsamples[s].stride[axis];
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        minimum[axis] =
            std::max(minimum[axis], ceil_div(stage_windows.back()[axis], cumulative[axis]));
    }
    return minimum;
}

int DiffusionDecoderConfig::ghost_frames() const {
    return static_cast<int>(stage_windows.front()[0] / 2 * 2);
}

// A latent's working grids: its content, the padded latent, the deterministic stages' grids over
// the whole clip (the ghost frames included), and the last one's content frames.
struct DiffusionVideoDecoder::Geometry {
    Extents latent{};                                // the content latent
    Extents padded{};                                // to the working floor
    Extents before{};                                // the padding before, per axis (none in time)
    std::int64_t frames = 0, height = 0, width = 0;  // the decoded content
    std::vector<Extents> grids;                      // each deterministic stage's
    std::int64_t context_frames = 0;  // the last deterministic stage's, without the ghost frames
    std::int64_t ghost_cells = 0;     // the ghost frames in the last deterministic stage's grid
};

DiffusionVideoDecoder::Geometry DiffusionVideoDecoder::geometry(std::int64_t latent_frames,
                                                                std::int64_t latent_height,
                                                                std::int64_t latent_width) const {
    const DiffusionDecoderConfig& c = config_;
    require(latent_frames >= 1 && latent_height >= 1 && latent_width >= 1,
            "a latent needs at least one frame, row and column");
    Geometry g;
    g.latent = {latent_frames, latent_height, latent_width};
    const Extents minimum = c.minimum_latent();
    for (std::size_t axis = 0; axis < 3; ++axis) {
        g.padded[axis] = std::max(g.latent[axis], minimum[axis]);
        // Time pads at the tail; rows and columns on both sides, the smaller half first.
        g.before[axis] = axis == 0 ? 0 : (g.padded[axis] - g.latent[axis]) / 2;
    }
    g.frames = 1 + (latent_frames - 1) * c.time_scale();
    g.height = latent_height * c.space_scale();
    g.width = latent_width * c.space_scale();
    Extents grid{g.padded[0] + c.ghost_frames(), g.padded[1], g.padded[2]};
    std::int64_t ghost = c.ghost_frames();
    for (std::size_t s = 0; s < c.deterministic_stages(); ++s) {
        g.grids.push_back(grid);
        if (s + 1 == c.deterministic_stages()) {
            break;
        }
        const Extents& st = c.upsamples[s].stride;
        grid = {grid[0] * st[0] - (st[0] > 1 ? 1 : 0), grid[1] * st[1], grid[2] * st[2]};
        ghost *= st[0];
    }
    g.ghost_cells = ghost;
    g.context_frames = g.grids.back()[0] - ghost;
    return g;
}

namespace {

// One tile of a plan, in the last deterministic stage's cells: frames [t0, t1) (to the grid's end,
// the ghost frames with them, when it is the last in time), rows [y0, y1), columns [x0, x1); and
// its final stage's grid before and after the ghost frames' crop.
struct Tile {
    std::int64_t t0 = 0, t1 = 0, y0 = 0, y1 = 0, x0 = 0, x1 = 0;
    std::size_t time = 0, row = 0, column = 0;
    bool origin = false, trailing = false;
    Extents stage4{};   // the tile's last deterministic stage grid
    Extents context{};  // the final stage's grid as the upsample leaves it, from upsampled cells
    Extents final{};    // after the ghost frames' crop
    std::int64_t upsampled = 0;  // the last deterministic stage's frames the upsample reads
};

struct TileSet {
    std::vector<Tile> tiles;
    std::size_t times = 1, rows = 1, columns = 1;
    std::int64_t stride_t = 0, stride_h = 0, stride_w = 0;             // in cells
    std::int64_t blend_frames = 0, blend_rows = 0, blend_columns = 0;  // in frames and pixels
    std::int64_t scale_t = 0, scale_h = 0, scale_w = 0;
};

}  // namespace

struct DiffusionVideoDecoder::Needs {
    TileSet set;
    std::int64_t features = 0;  // elements of each buffer
    std::int64_t h = 0;
    std::int64_t work = 0;
    std::int64_t context = 0;  // and, before the tiles, stages 1 to 3's h and work regions
    std::int64_t early_h = 0;
    std::int64_t early_work = 0;
    std::int64_t raw = 0;
    std::size_t raws = 0;     // 0: a tile's frames lie in the work region, after its rows
    std::int64_t canvas = 0;  // 0: the tiles' frames are the groups'
    std::int64_t strips = 0;  // the rows above, for each column of tiles
    std::int64_t overlap = 0;
    std::int64_t largest = 0;       // the largest buffer's elements
    std::int64_t final_tokens = 0;  // the final stage's largest tile
    Extents rotary{};               // the largest grid on each axis

    std::size_t bytes() const {
        const std::int64_t elements = features + h + work + context +
                                      raw * static_cast<std::int64_t>(raws) + canvas + strips +
                                      2 * overlap;
        return static_cast<std::size_t>(elements) * 2;
    }
};

namespace {

TileSet make_tiles(const DiffusionDecoderConfig& c, const Extents& stage4_grid,
                   std::int64_t context_frames, const DiffusionTilePlan& plan) {
    const auto& last = c.upsamples.back();
    TileSet set;
    set.scale_t = last.stride[0];
    set.scale_h = last.stride[1] * c.patch_size;
    set.scale_w = last.stride[2] * c.patch_size;
    const std::int64_t height = stage4_grid[1], width = stage4_grid[2];
    const std::int64_t tile_t =
        plan.tile_frames > 0 ? plan.tile_frames / set.scale_t : context_frames;
    set.stride_t =
        plan.tile_frames > 0 ? (plan.tile_frames - plan.overlap_frames) / set.scale_t : tile_t;
    const std::int64_t tile_h = plan.tile_pixels > 0 ? plan.tile_pixels / set.scale_h : height;
    set.stride_h =
        plan.tile_pixels > 0 ? (plan.tile_pixels - plan.overlap_pixels) / set.scale_h : tile_h;
    const std::int64_t tile_w = plan.tile_pixels > 0 ? plan.tile_pixels / set.scale_w : width;
    set.stride_w =
        plan.tile_pixels > 0 ? (plan.tile_pixels - plan.overlap_pixels) / set.scale_w : tile_w;
    require(tile_t >= 1 && set.stride_t >= 1 && tile_h >= 1 && set.stride_h >= 1 && tile_w >= 1 &&
                set.stride_w >= 1,
            "the tiles are too short for their overlaps");
    // A tile at least the last deterministic stage's window and half the final stage's.
    Extents min_size{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        min_size[axis] = std::max(c.stage_windows[c.deterministic_stages() - 1][axis],
                                  ceil_div(c.stage_windows.back()[axis], last.stride[axis]));
    }
    const auto times = tile_intervals(context_frames, tile_t, set.stride_t, min_size[0]);
    const auto rows = tile_intervals(height, tile_h, set.stride_h, min_size[1]);
    const auto columns = tile_intervals(width, tile_w, set.stride_w, min_size[2]);
    set.times = times.size();
    set.rows = rows.size();
    set.columns = columns.size();
    set.blend_frames = (tile_t - set.stride_t) * set.scale_t;
    set.blend_rows = (tile_h - set.stride_h) * set.scale_h;
    set.blend_columns = (tile_w - set.stride_w) * set.scale_w;
    const std::int64_t ghost = std::int64_t{c.ghost_frames()} * c.time_scale();
    for (std::size_t t = 0; t < times.size(); ++t) {
        for (std::size_t y = 0; y < rows.size(); ++y) {
            for (std::size_t x = 0; x < columns.size(); ++x) {
                Tile tile;
                tile.time = t;
                tile.row = y;
                tile.column = x;
                tile.origin = times[t][0] == 0;
                tile.trailing = times[t][1] == context_frames;
                tile.t0 = times[t][0];
                tile.t1 = tile.trailing ? stage4_grid[0] : times[t][1];
                tile.y0 = rows[y][0];
                tile.y1 = rows[y][1];
                tile.x0 = columns[x][0];
                tile.x1 = columns[x][1];
                tile.stage4 = {tile.t1 - tile.t0, tile.y1 - tile.y0, tile.x1 - tile.x0};
                const bool drop = tile.origin && last.stride[0] > 1;
                tile.context = {tile.stage4[0] * last.stride[0] - (drop ? 1 : 0),
                                tile.stage4[1] * last.stride[1], tile.stage4[2] * last.stride[2]};
                tile.final = tile.context;
                if (tile.trailing) {
                    const std::int64_t removable =
                        std::max<std::int64_t>(tile.context[0] - c.stage_windows.back()[0], 0);
                    tile.final[0] = tile.context[0] - std::min(ghost, removable);
                }
                // Only the frames the crop keeps are upsampled: the cells that make them.
                tile.upsampled = std::min(tile.stage4[0],
                                          ceil_div(tile.final[0] + (drop ? 1 : 0), last.stride[0]));
                tile.context[0] = tile.upsampled * last.stride[0] - (drop ? 1 : 0);
                set.tiles.push_back(tile);
            }
        }
    }
    return set;
}

}  // namespace

DiffusionVideoDecoder::Needs DiffusionVideoDecoder::needs(const Geometry& g,
                                                          const DiffusionTilePlan& plan) const {
    const DiffusionDecoderConfig& c = config_;
    Needs n;
    n.set = make_tiles(c, g.grids.back(), g.context_frames, plan);
    const std::size_t stages = c.deterministic_stages();
    const auto grow = [](std::int64_t& value, std::int64_t need) { value = std::max(value, need); };
    const auto rotary = [&](const Extents& grid) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            grow(n.rotary[axis], grid[axis]);
        }
    };
    // Stage 1's input: the denormalized latent, then its padded rows.
    grow(n.early_work,
         tokens_of(g.latent) * c.latent_channels + tokens_of(g.grids.front()) * c.latent_channels);
    // The stages over the whole clip, each upsample's output in the work region on its way to the
    // next stage, the last one's into the resident features. They run in the context buffer,
    // which the tiles have not yet used, so the tiles' buffers are made while they run.
    for (std::size_t s = 0; s + 1 < stages; ++s) {
        const StageNeed need = stage_need(tokens_of(g.grids[s]), c.stage_channels[s], c.hidden(s));
        grow(n.early_h, need.feature);
        grow(n.early_work, need.work);
        if (s + 2 < stages) {
            grow(n.early_work, tokens_of(g.grids[s + 1]) * c.stage_channels[s + 1]);
        }
        rotary(g.grids[s]);
    }
    n.features = tokens_of(g.grids.back()) * c.stage_channels[stages - 1];
    const std::int64_t final_channels = c.final_channels();
    const bool sharpen = options_.sharpening.sharpen != 0.0;
    std::vector<std::int64_t> strip(n.set.columns, 0);
    std::int64_t group_frames = 0;
    for (const Tile& tile : n.set.tiles) {
        const StageNeed four =
            stage_need(tokens_of(tile.stage4), c.stage_channels[stages - 1], c.hidden(stages - 1));
        grow(n.h, four.feature);
        grow(n.work, four.work);
        rotary(tile.stage4);
        const std::int64_t context = tokens_of(tile.context) * final_channels;
        grow(n.context, context);
        if (sharpen) {
            grow(n.work, context);
        }
        const std::int64_t tokens = tokens_of(tile.final);
        const StageNeed five = stage_need(tokens, final_channels, c.hidden(stages));
        grow(n.h, five.feature);
        grow(n.work, five.work);
        grow(n.work, tokens * c.out_channels * c.patch_size * c.patch_size);  // the noise
        grow(n.final_tokens, tokens);
        rotary(tile.final);
        const std::int64_t pixels = tokens * c.patch_size * c.patch_size;
        grow(n.raw, pixels * c.out_channels);
        grow(n.work, five.feature + pixels * c.out_channels);
        grow(group_frames, tile.final[0]);
        if (n.set.rows > 1) {
            const std::int64_t rows = std::min(n.set.blend_rows, tile.final[1] * c.patch_size);
            grow(strip[tile.column],
                 tile.final[0] * rows * tile.final[2] * c.patch_size * c.out_channels);
        }
    }
    n.raws = n.set.columns > 1 ? 2 : 0;
    grow(n.context, n.early_h + n.early_work);
    const std::int64_t frame = g.height * g.width * c.out_channels;
    const bool cropped = g.padded[1] != g.latent[1] || g.padded[2] != g.latent[2];
    if (n.set.rows > 1 || n.set.columns > 1 || cropped) {
        n.canvas = group_frames * frame;
    }
    for (const std::int64_t s : strip) {
        n.strips += s;
    }
    if (n.set.times > 1) {
        n.overlap = n.set.blend_frames * frame;
    }
    n.largest = std::max({n.features, n.h, n.work, n.context, n.raw, n.canvas, n.overlap});
    return n;
}

std::size_t DiffusionVideoDecoder::buffer_bytes(std::int64_t latent_frames,
                                                std::int64_t latent_height,
                                                std::int64_t latent_width,
                                                const DiffusionTilePlan& plan) const {
    return needs(geometry(latent_frames, latent_height, latent_width), plan).bytes();
}

bool DiffusionVideoDecoder::addressable(std::int64_t latent_frames, std::int64_t latent_height,
                                        std::int64_t latent_width,
                                        const DiffusionTilePlan& plan) const {
    const Needs n = needs(geometry(latent_frames, latent_height, latent_width), plan);
    const DiffusionDecoderConfig& c = config_;
    // Every buffer within the device's longest; each tile's noise one draw of fewer than 2^31
    // normals and its frames one finite check of fewer than 2^32 values; the final stage's
    // tokens within the products' and the attention's 32-bit row counts.
    const std::int64_t pixels = std::int64_t{c.out_channels} * c.patch_size * c.patch_size;
    constexpr std::int64_t kI31 = std::numeric_limits<std::int32_t>::max();
    return static_cast<std::size_t>(n.largest) * 2 <= gpu_.max_buffer_length() &&
           n.final_tokens * pixels < kI31 && n.raw < (std::int64_t{1} << 32) &&
           n.final_tokens < kI31 - 32;
}

std::size_t DiffusionVideoDecoder::memory_budget() const {
    return decode_memory_budget(gpu_, options_.tiles.memory_budget);
}

DiffusionTilePlan DiffusionVideoDecoder::plan(std::int64_t latent_frames,
                                              std::int64_t latent_height, std::int64_t latent_width,
                                              std::size_t budget) const {
    const Geometry g = geometry(latent_frames, latent_height, latent_width);
    const auto refuse_unaddressable = [&](const DiffusionTilePlan& p, const std::string& what) {
        require(addressable(latent_frames, latent_height, latent_width, p),
                what + " of a " + std::to_string(g.width) + "x" + std::to_string(g.height) + "x" +
                    std::to_string(g.frames) +
                    " decode is past what the kernels or the device address; decode it in "
                    "shorter tiles");
    };
    if (const std::optional<std::int64_t>& requested = options_.tiles.tile_frames; requested) {
        DiffusionTilePlan p;
        if (*requested > 0) {
            const std::int64_t overlap = options_.tiles.overlap_frames;
            require(*requested >= kShortestTile && *requested % 8 == 0 && overlap >= 0 &&
                        overlap % 8 == 0 && overlap < *requested,
                    "a temporal tile of " + std::to_string(*requested) + " frames overlapping by " +
                        std::to_string(overlap) +
                        " needs at least 16 frames, both multiples of 8, and an overlap shorter "
                        "than the tile");
            p.tile_frames = *requested;
            p.overlap_frames = overlap;
        }
        refuse_unaddressable(p, p.one_pass() ? std::string("one pass")
                                             : std::to_string(p.tile_frames) + "-frame tiles");
        return p;
    }
    // The candidates in the reference's order: one pass, temporal tiles by count, then each
    // spatial size alone and with those temporal tiles.
    std::vector<DiffusionTilePlan> candidates{DiffusionTilePlan{}};
    const std::vector<std::int64_t> temporal = equalized_temporal_tiles(g.context_frames);
    for (const std::int64_t size : temporal) {
        candidates.push_back({size, std::min(kOverlapFrames, size - 8), 0, 0});
    }
    for (const std::int64_t pixels : kSpatialTiles) {
        if (pixels >= std::max(g.padded[1], g.padded[2]) * config_.space_scale()) {
            continue;
        }
        const std::int64_t overlap = std::min(kOverlapPixels, pixels - 32);
        candidates.push_back({0, 0, pixels, overlap});
        for (const std::int64_t size : temporal) {
            candidates.push_back({size, std::min(kOverlapFrames, size - 8), pixels, overlap});
        }
    }
    // One pass whenever it fits; then temporal tiles of at least 64 frames, shorter ones, and
    // spatial tiles; within a tier the plan that computes the fewest final-stage tokens, its
    // overlaps included.
    std::optional<std::pair<std::pair<int, std::int64_t>, DiffusionTilePlan>> best;
    bool any_addressable = false;
    std::size_t least = std::numeric_limits<std::size_t>::max();
    for (const DiffusionTilePlan& p : candidates) {
        if (!addressable(latent_frames, latent_height, latent_width, p)) {
            continue;
        }
        any_addressable = true;
        const Needs n = needs(g, p);
        least = std::min(least, n.bytes());
        if (n.bytes() > budget) {
            continue;
        }
        const int tier = p.one_pass()                           ? 0
                         : p.tile_pixels > 0                    ? 3
                         : p.tile_frames >= kShortestRankedTile ? 1
                                                                : 2;
        std::int64_t tokens = 0;
        for (const Tile& tile : n.set.tiles) {
            tokens += tokens_of(tile.final);
        }
        const std::pair<int, std::int64_t> rank{tier, tokens};
        if (!best || rank < best->first) {
            best.emplace(rank, p);
        }
    }
    require(any_addressable, "no plan of a " + std::to_string(g.width) + "x" +
                                 std::to_string(g.height) + "x" + std::to_string(g.frames) +
                                 " decode is within what the kernels or the device address");
    if (!best) {
        throw Error("LTX diffusion video decoder: no tile plan fits the " +
                    std::to_string(budget >> 20) + " MiB the decode may take; the smallest needs " +
                    std::to_string(least >> 20) + " MiB");
    }
    return best->second;
}

namespace {

// The weights of one block: a deterministic one's, or a final-stage one's with its context
// projection and modulation.
struct Block {
    Block(layers::Linear qk_, layers::Linear v_, layers::Linear proj_, layers::Linear gate_up_,
          layers::Linear down_)
        : qk(std::move(qk_)),
          v(std::move(v_)),
          proj(std::move(proj_)),
          gate_up(std::move(gate_up_)),
          down(std::move(down_)) {}

    layers::Linear qk, v, proj, gate_up, down;
    std::optional<layers::Linear> context;
    TensorView norm1, norm2, q_norm, k_norm;                 // F16
    std::uint64_t gate_msa = 0, gate_mlp = 0, gate_ctx = 0;  // F32 rows, or 0
    std::uint64_t modulation = 0;  // F32 [7][width]: shared AdaLN's rows plus the block's table
};

}  // namespace

struct DiffusionVideoDecoder::Parts {
    // The VAE family for its value and frame kernels; the decoder runs no convolution.
    explicit Parts(runtime::Gpu& gpu)
        : vae(gpu, false),
          products(gpu),
          qk(gpu),
          sharpening(gpu),
          table(gpu),
          finite(gpu, vae.winograd.values) {}

    VaeKernels vae;
    kernels::ProductKernels products;
    DiffusionQk qk;
    ContextSharpening sharpening;
    ModulationTable table;
    kernels::FiniteCheck finite;
    std::optional<kernels::TorchMpsNormal> torch;
    std::optional<kernels::MlxNormal> mlx;
    std::map<int, kernels::RmsNormWeighted> norms;  // by width
    std::optional<Modulate> modulate;
    std::vector<kernels::NeighborhoodAttention> attentions;  // by stage
    std::vector<std::vector<Block>> stages;                  // the final stage's last
    std::vector<layers::Linear> upsamples;
    std::vector<ChannelPlacement> placements;
    std::optional<layers::Linear> conv_in, conv_in_x_t, conv_out;
    ChannelPlacement unpatchify;
    TensorView norm_out;
    Buffer small;       // the F16 norm weights
    Buffer gates;       // the F32 static gates, when the file has them
    Buffer modulation;  // F32 [blocks][7][width]
    Buffer statistics;  // F32 [2][latent channels]
};

std::vector<std::function<void()>> DiffusionVideoDecoder::pipeline_builds(
    runtime::Gpu& gpu, const kernels::ProductKernels& products,
    const runtime::SafetensorsFile& file) {
    const std::string prefix = video_decoder_prefix(file, VideoDecoderKind::diffusion);
    require(!prefix.empty(), file.path().string() +
                                 " has no diffusion video decoder (no conv_in.weight)" +
                                 other_video_decoder_note(file, VideoDecoderKind::diffusion));
    const DiffusionDecoderConfig config = DiffusionDecoderConfig::from_file(file, prefix);
    auto qk = std::make_shared<const DiffusionQk>(gpu);
    return builds_for(products, file, prefix, config, [qk](std::int64_t width) {
        (void)qk->build_for(kernels::LinearLayout::nk, width, width, width, width);
    });
}

std::vector<std::function<void()>> DiffusionVideoDecoder::builds_for(
    const kernels::ProductKernels& products, const runtime::SafetensorsFile& file,
    const std::string& prefix, const DiffusionDecoderConfig& c,
    const std::function<void(std::int64_t width)>& qk) {
    // A call's kinds alone choose its pipeline, so a stand-in residual, gate and placement serve,
    // and a stage's first block stands for its width.
    static const Signal any_rows;
    static const kernels::product::Placement anywhere{};
    constexpr std::uint64_t any_gate = 1;
    const auto layout = [](std::int64_t out) {
        return out > 1024 ? layers::Linear::Layout::nk : layers::Linear::Layout::kn;
    };
    const auto gated = [&](const std::string& key, const char* which) {
        return file.find(prefix + key + "." + which) != nullptr ? any_gate : 0;
    };
    // Shared AdaLN's first, so that none of its builds starts last.
    const std::int64_t final_width = c.final_channels();
    std::vector<std::function<void()>> builds = AdaLn::pipeline_builds(
        products, 256, c.timestep_embedding, std::int64_t{kModulationRows} * final_width);
    const auto product = [&](std::int64_t in, std::int64_t out, bool bias,
                             layers::Linear::Options options, layers::LinearEpilogue epilogue) {
        builds.emplace_back([&products, in, out, bias, options, epilogue] {
            (void)layers::Linear::build_for(products, in, out, bias, options, DType::f16,
                                            DType::f16, epilogue);
        });
    };
    product(c.latent_channels, c.stage_channels[0], true, {.layout = layout(c.stage_channels[0])},
            {});
    const std::size_t stages = c.deterministic_stages();
    std::set<std::pair<std::int64_t, bool>> built;
    for (std::size_t s = 0; s <= stages; ++s) {
        const bool final = s == stages;
        const std::int64_t width = c.stage_channels[s];
        if (built.insert({width, final}).second) {
            const std::string key =
                final ? "diff_blocks.0" : "det_stages." + std::to_string(s) + ".0";
            const std::int64_t hidden = c.hidden(s);
            builds.emplace_back([qk, width] { qk(width); });
            product(width, width, true, {.layout = layout(width)}, {});
            product(width, width, true, {.layout = layout(width)},
                    {.gate = gated(key, "gate_msa"), .residual = &any_rows});
            product(width, 2 * hidden, false, {.layout = layers::Linear::Layout::nk}, {});
            product(hidden, width, false, {.layout = layout(width)},
                    {.gate = gated(key, "gate_mlp"), .residual = &any_rows});
            if (final) {
                product(width, width, true, {.layout = layout(width)},
                        {.gate = gated(key, "gate_ctx"), .residual = &any_rows});
            }
        }
        if (final) {
            break;
        }
        const auto& u = c.upsamples[s];
        const ChannelPlacement placement = ChannelPlacement::depth_to_space(
            static_cast<int>(u.stride[0]), static_cast<int>(u.stride[1]),
            static_cast<int>(u.stride[2]));
        const std::int64_t out = width / u.reduction * placement.factor();
        product(width, out, true, {.layout = layout(out)}, {.placement = &anywhere});
    }
    const std::int64_t pixels = std::int64_t{c.out_channels} * c.patch_size * c.patch_size;
    product(pixels, final_width, true, {.layout = layout(final_width)}, {});
    product(final_width, pixels, true, {}, {.placement = &anywhere});
    return builds;
}

DiffusionVideoDecoder::DiffusionVideoDecoder(runtime::Gpu& gpu,
                                             const runtime::SafetensorsFile& file,
                                             const Options& options)
    : gpu_(gpu), options_(options), parts_(std::make_unique<Parts>(gpu)) {
    const std::string prefix = video_decoder_prefix(file, VideoDecoderKind::diffusion);
    require(!prefix.empty(), file.path().string() +
                                 " has no diffusion video decoder (no conv_in.weight)" +
                                 other_video_decoder_note(file, VideoDecoderKind::diffusion));
    config_ = DiffusionDecoderConfig::from_file(file, prefix);
    const DiffusionDecoderConfig& c = config_;
    const DiffusionDecodeOptions& sharpening = options_.sharpening;
    require(std::isfinite(sharpening.sharpen) && sharpening.sharpen >= 0.0 &&
                sharpening.sharpen <= 10.0 && std::isfinite(sharpening.sharpen_radius) &&
                sharpening.sharpen_radius > 0.0 && sharpening.sharpen_radius <= 8.0,
            "the sharpening amount must be 0 to 10 and its radius above 0 and at most 8 pixels");
    if (sharpening.sharpen != 0.0) {
        // The taps' reach is checked before any GPU work.
        (void)ContextSharpening::taps(sharpening.sharpen_radius / c.patch_size);
    }
    Parts& p = *parts_;
    if (options_.noise == NoiseBackend::mlx) {
        p.mlx.emplace(gpu);
    } else {
        p.torch.emplace(gpu);
    }

    runtime::FileStage stage(gpu, file, Residency::weights);
    stage.read([&](const runtime::TensorInfo& t) { return t.name.starts_with(prefix); });
    const auto tensor = [&](const std::string& name, std::initializer_list<std::int64_t> shape) {
        return layers::float_tensor(stage, prefix + name, shape);
    };
    // Wide outputs read their weight transposed, as the products run them fastest.
    const auto layout = [](std::int64_t out) {
        return out > 1024 ? layers::Linear::Layout::nk : layers::Linear::Layout::kn;
    };
    const auto linear = [&](const std::string& name, std::int64_t out, std::int64_t in, bool bias) {
        return layers::load_linear(gpu, p.products, stage, prefix + name, out, in, bias,
                                   {.layout = layout(out)});
    };
    // Weights the GPU writes before the products prepare theirs from them: the stacked SwiGLU
    // weights, and the upsamples' rows in their placement's order.
    struct Staged {
        Buffer buffer;
        std::vector<TensorView> parts;
        std::vector<std::uint32_t> rows;  // a gather's table, or empty for stacked parts
    };
    std::vector<Staged> staged;
    const auto stage_rows = [&](std::vector<TensorView> parts, std::int64_t rows,
                                std::int64_t columns, std::vector<std::uint32_t> order,
                                const std::string& label) {
        Staged s;
        s.buffer = gpu.new_buffer(static_cast<std::size_t>(rows * columns) * 2, Storage::gpu_only,
                                  Residency::weights, label + " staged");
        s.parts = std::move(parts);
        s.rows = std::move(order);
        staged.push_back(std::move(s));
        return runtime::view(staged.back().buffer, DType::f16, {rows, columns});
    };

    // The small F16 tensors and the F32 static gates, converted together once bound.
    std::vector<std::pair<TensorView, TensorView*>> small;
    std::vector<std::pair<TensorView, std::uint64_t*>> gates;
    std::size_t small_bytes = 0, gate_bytes = 0;
    const auto small_tensor = [&](const std::string& name, std::int64_t n, TensorView* to) {
        small.emplace_back(tensor(name, {n}), to);
        small_bytes += (static_cast<std::size_t>(n) * 2 + 15) / 16 * 16;
    };
    const auto gate = [&](const std::string& key, const char* which, std::int64_t n,
                          std::uint64_t* to) {
        const std::string name = key + "." + which;
        if (file.find(prefix + name) != nullptr) {
            gates.emplace_back(tensor(name, {n}), to);
            gate_bytes += static_cast<std::size_t>(n) * 4;
        }
    };
    std::vector<std::pair<std::size_t, std::size_t>> block_order;  // stage and block, for norms
    const auto make_block = [&](const std::string& key, std::int64_t width, std::int64_t hidden,
                                bool final) {
        const TensorView qkv = tensor(key + ".attn.qkv.weight", {3 * width, width});
        const TensorView qkv_bias = tensor(key + ".attn.qkv.bias", {3 * width});
        const TensorView qk_bias = rows_of(qkv_bias, 0, 2 * width);
        const TensorView v_bias = rows_of(qkv_bias, 2 * width, width);
        const TensorView gate_up = stage_rows({tensor(key + ".mlp.w_gate.weight", {hidden, width}),
                                               tensor(key + ".mlp.w_up.weight", {hidden, width})},
                                              2 * hidden, width, {}, key);
        Block b{
            layers::Linear(gpu, p.products, rows_of(qkv, 0, 2 * width), &qk_bias,
                           {.layout = layers::Linear::Layout::nk}, prefix + key + ".attn.qk"),
            layers::Linear(gpu, p.products, rows_of(qkv, 2 * width, width), &v_bias,
                           {.layout = layout(width)}, prefix + key + ".attn.v"),
            linear(key + ".attn.proj", width, width, true),
            layers::Linear(gpu, p.products, gate_up, nullptr,
                           {.layout = layers::Linear::Layout::nk}, prefix + key + ".mlp.w_gate_up"),
            linear(key + ".mlp.w_down", width, hidden, false)};
        if (final) {
            b.context.emplace(linear(key + ".context_proj", width, width, true));
        }
        return b;
    };

    const std::size_t stages = c.deterministic_stages();
    p.conv_in.emplace(linear("conv_in", c.stage_channels[0], c.latent_channels, true));
    for (std::size_t s = 0; s <= stages; ++s) {
        const bool final = s == stages;
        const std::int64_t width = c.stage_channels[s];
        const int heads = static_cast<int>(width / c.head_dim);
        p.attentions.emplace_back(gpu, heads, extents3(c.stage_windows[s]));
        p.norms.try_emplace(static_cast<int>(width), gpu, static_cast<int>(width));
        std::vector<Block>& blocks = p.stages.emplace_back();
        blocks.reserve(static_cast<std::size_t>(c.stage_depths[s]));
        for (int index = 0; index < c.stage_depths[s]; ++index) {
            const std::string key =
                final ? "diff_blocks." + std::to_string(index)
                      : "det_stages." + std::to_string(s) + "." + std::to_string(index);
            blocks.push_back(make_block(key, width, c.hidden(s), final));
        }
        if (final) {
            break;
        }
        // The pixel shuffle: its outputs' rows in the placement's stored order, so its product
        // writes each where depth-to-space puts it.
        const auto& u = c.upsamples[s];
        const ChannelPlacement placement = ChannelPlacement::depth_to_space(
            static_cast<int>(u.stride[0]), static_cast<int>(u.stride[1]),
            static_cast<int>(u.stride[2]));
        const std::int64_t out = width / u.reduction * placement.factor();
        const std::string key = "upsamples." + std::to_string(s) + ".proj";
        const TensorView weight = stage_rows({tensor(key + ".weight", {out, width})}, out, width,
                                             placement.permutation(static_cast<int>(out)), key);
        const TensorView bias =
            stage_rows({tensor(key + ".bias", {out})}, out, 1,
                       placement.permutation(static_cast<int>(out)), key + " bias");
        const TensorView bias_row = runtime::view(staged.back().buffer, DType::f16, {out});
        p.upsamples.emplace_back(gpu, p.products, weight, &bias_row,
                                 layers::Linear::Options{.layout = layout(out)}, prefix + key);
        (void)bias;
        p.placements.push_back(placement);
    }
    const std::int64_t final_width = c.final_channels();
    const std::int64_t pixels = std::int64_t{c.out_channels} * c.patch_size * c.patch_size;
    p.conv_in_x_t.emplace(linear("conv_in_x_t", final_width, pixels, true));
    p.unpatchify = ChannelPlacement::unpatchify(c.patch_size);
    {
        const std::vector<std::uint32_t> order = p.unpatchify.permutation(static_cast<int>(pixels));
        const TensorView weight = stage_rows({tensor("conv_out.weight", {pixels, final_width})},
                                             pixels, final_width, order, "conv_out");
        stage_rows({tensor("conv_out.bias", {pixels})}, pixels, 1, order, "conv_out bias");
        const TensorView bias_row = runtime::view(staged.back().buffer, DType::f16, {pixels});
        p.conv_out.emplace(gpu, p.products, weight, &bias_row, layers::Linear::Options{},
                           prefix + "conv_out");
    }
    p.modulate.emplace(gpu, static_cast<int>(final_width), Modulate::Norm::rms_weighted);
    const AdaLnWeights adaln(gpu, p.products, stage, prefix + "t_embedder.mlp.0",
                             prefix + "t_embedder.mlp.2", prefix + "shared_adaln.proj",
                             c.timestep_embedding, static_cast<int>(final_width), 256,
                             kModulationRows);

    // The norms, the gates and the modulation tables, block by block.
    std::vector<TensorView> tables;
    for (std::size_t s = 0; s <= stages; ++s) {
        const bool final = s == stages;
        const std::int64_t width = c.stage_channels[s];
        for (std::size_t index = 0; index < p.stages[s].size(); ++index) {
            Block& b = p.stages[s][index];
            const std::string key =
                final ? "diff_blocks." + std::to_string(index)
                      : "det_stages." + std::to_string(s) + "." + std::to_string(index);
            small_tensor(key + ".norm1.weight", width, &b.norm1);
            small_tensor(key + ".norm2.weight", width, &b.norm2);
            small_tensor(key + ".attn.q_norm.weight", c.head_dim, &b.q_norm);
            small_tensor(key + ".attn.k_norm.weight", c.head_dim, &b.k_norm);
            gate(key, "gate_msa", width, &b.gate_msa);
            gate(key, "gate_mlp", width, &b.gate_mlp);
            if (final) {
                gate(key, "gate_ctx", width, &b.gate_ctx);
                tables.push_back(tensor(key + ".scale_shift_table", {kModulationRows, width}));
            }
        }
    }
    small_tensor("norm_out.weight", final_width, &p.norm_out);

    // Everything consumed is bound; what else lies under the prefix is the keyframe embedding the
    // plain decode never reads, or another model's.
    p.small =
        gpu.new_buffer(small_bytes, Storage::shared, Residency::weights, "diffusion decoder norms");
    if (gate_bytes > 0) {
        p.gates = gpu.new_buffer(gate_bytes, Storage::shared, Residency::weights,
                                 "diffusion decoder gates");
    }
    const std::size_t table_bytes = tables.size() * kModulationRows * final_width * 4;
    p.modulation = gpu.new_buffer(table_bytes, Storage::shared, Residency::weights,
                                  "diffusion decoder modulation");
    Buffer table_scratch = gpu.new_buffer(2 * table_bytes, Storage::shared, Residency::activations,
                                          "modulation tables");
    AdaLn path(gpu, adaln, 1);

    // Every product and Q/K pipeline the decode runs, built at once. Metal compiles one it has
    // not cached in 0.2 to 0.3 s; built at their first encodes they would come one at a time,
    // before and between the decode's dispatches.
    runtime::run_concurrently(builds_for(p.products, file, prefix, c, [&p](std::int64_t width) {
        (void)p.qk.build_for(kernels::LinearLayout::nk, width, width, width, width);
    }));

    runtime::CommandBuffer commands = gpu.begin("prepare diffusion decoder weights");
    p.statistics = latent_statistics(gpu, p.vae.winograd.values, commands, file, c.latent_channels);
    for (const Staged& s : staged) {
        if (s.rows.empty()) {
            layers::encode_stacked_rows(
                p.products, commands, s.parts,
                runtime::view(s.buffer, DType::f16,
                              {static_cast<std::int64_t>(s.buffer.size() / 2 / s.parts[0].dim(1)),
                               s.parts[0].dim(1)}));
        } else {
            const TensorView& source = s.parts.front();
            const std::int64_t columns = source.rank == 2 ? source.dim(1) : 1;
            const std::int64_t shape[] = {source.dim(0), columns};
            kernels::encode_map(p.vae.winograd.values, commands,
                                TensorView::dense(source.dtype, shape, source.address, source.host),
                                runtime::view(s.buffer, DType::f16, {source.dim(0), columns}), {},
                                s.rows);
        }
    }
    std::size_t offset = 0;
    for (auto& [source, destination] : small) {
        *destination = runtime::view(p.small, DType::f16, {source.dim(0)}, offset);
        kernels::encode_map(p.vae.winograd.values, commands, source, *destination);
        offset += (static_cast<std::size_t>(source.dim(0)) * 2 + 15) / 16 * 16;
    }
    offset = 0;
    for (auto& [source, destination] : gates) {
        const TensorView widened = runtime::view(p.gates, DType::f32, {source.dim(0)}, offset);
        kernels::encode_map(p.vae.winograd.values, commands, source, widened);
        *destination = widened.address;
        offset += static_cast<std::size_t>(source.dim(0)) * 4;
    }
    p.conv_in->prepare(commands);
    p.conv_in_x_t->prepare(commands);
    p.conv_out->prepare(commands);
    adaln.prepare(commands);
    for (const layers::Linear& u : p.upsamples) {
        u.prepare(commands);
    }
    for (const std::vector<Block>& blocks : p.stages) {
        for (const Block& b : blocks) {
            for (const layers::Linear* l : {&b.qk, &b.v, &b.proj, &b.gate_up, &b.down}) {
                l->prepare(commands);
            }
            if (b.context) {
                b.context->prepare(commands);
            }
        }
    }
    // The final stage's modulation at its one timestep, t = 1: shared AdaLN's rows plus each
    // block's table, the table rounded to FP16 first as the decoder's weights are.
    const float timestep = static_cast<float>(c.timestep_multiplier);
    path.encode(p.products, commands, std::span(&timestep, 1));
    for (std::size_t index = 0; index < tables.size(); ++index) {
        const std::size_t bytes = kModulationRows * final_width * 4;
        const TensorView half_table =
            runtime::view(table_scratch, DType::f16, {kModulationRows, final_width}, index * bytes);
        const TensorView float_table = runtime::view(
            table_scratch, DType::f32, {kModulationRows, final_width}, table_bytes + index * bytes);
        kernels::encode_map(p.vae.winograd.values, commands, tables[index], half_table);
        kernels::encode_map(p.vae.winograd.values, commands, half_table, float_table);
        const TensorView rows = runtime::view(p.modulation, DType::f32,
                                              {1, kModulationRows, final_width}, index * bytes);
        p.table.encode(commands, float_table, path.modulation(), 0, rows);
        p.stages[stages][index].modulation = rows.address;
    }
    gpu.wait(gpu.commit(commands));

    std::size_t weights = p.small.size() + p.gates.size() + p.modulation.size() +
                          p.statistics.size() + p.conv_in->weight_bytes() +
                          p.conv_in_x_t->weight_bytes() + p.conv_out->weight_bytes();
    for (const layers::Linear& u : p.upsamples) {
        weights += u.weight_bytes();
    }
    for (const std::vector<Block>& blocks : p.stages) {
        for (const Block& b : blocks) {
            weights += b.qk.weight_bytes() + b.v.weight_bytes() + b.proj.weight_bytes() +
                       b.gate_up.weight_bytes() + b.down.weight_bytes() +
                       (b.context ? b.context->weight_bytes() : 0);
        }
    }
    memory_.weights = weights;
}

DiffusionVideoDecoder::~DiffusionVideoDecoder() = default;

std::vector<std::function<void()>> DiffusionVideoDecoder::attention_builds(
    const Geometry& g, const Needs& need) const {
    // Each stage's attention compiles in the kind of grid a call runs on, which only the latent
    // and the plan give.
    const DiffusionDecoderConfig& c = config_;
    const Parts& p = *parts_;
    std::vector<std::function<void()>> builds;
    std::set<std::pair<std::size_t, Extents>> grids;
    const auto attention = [&](std::size_t stage, const Extents& grid) {
        if (!grids.insert({stage, grid}).second) {
            return;
        }
        const std::int64_t width = c.stage_channels[stage];
        builds.emplace_back([&p, stage, grid, width] {
            p.attentions[stage].build_for(extents3(grid), {width, width, width, width});
        });
    };
    const std::size_t deterministic = c.deterministic_stages();
    for (std::size_t s = 0; s + 1 < deterministic; ++s) {
        attention(s, g.grids[s]);
    }
    for (const Tile& tile : need.set.tiles) {
        attention(deterministic - 1, tile.stage4);
        attention(deterministic, tile.final);
    }
    return builds;
}

std::vector<std::function<void()>> DiffusionVideoDecoder::pipeline_builds(
    std::int64_t latent_frames, std::int64_t latent_height, std::int64_t latent_width,
    const DiffusionTilePlan* requested) const {
    const Geometry g = geometry(latent_frames, latent_height, latent_width);
    const DiffusionTilePlan plan = requested != nullptr ? *requested
                                                        : this->plan(latent_frames, latent_height,
                                                                     latent_width, memory_budget());
    return attention_builds(g, needs(g, plan));
}

namespace {

// The buffers of one decode, the work region's parts at fixed offsets.
struct Buffers {
    Buffer features, h, work, context, canvas, strips, tail, blended, weights;
    std::array<Buffer, 2> raw;
};

}  // namespace

void DiffusionVideoDecoder::decode(const TensorView& latent, FrameSink& sink,
                                   const DiffusionTilePlan* requested,
                                   std::optional<std::size_t> sampled_budget) {
    const DiffusionDecoderConfig& c = config_;
    Parts& p = *parts_;
    require(readable_latent(latent) && latent.dim(0) == c.latent_channels && latent.numel() > 0 &&
                (latent.dtype == DType::f32 || latent.dtype == DType::bf16 ||
                 latent.dtype == DType::f16),
            "the latent must be F32, BF16 or F16 [" + std::to_string(c.latent_channels) +
                ", F, H, W], dense or token-major, not " + latent.describe());
    const Geometry g = geometry(latent.dim(1), latent.dim(2), latent.dim(3));
    const std::size_t budget = sampled_budget ? *sampled_budget : memory_budget();
    DiffusionTilePlan plan;
    if (requested != nullptr) {
        plan = *requested;
        require(addressable(g.latent[0], g.latent[1], g.latent[2], plan),
                "the requested plan is past what the kernels or the device address");
    } else {
        plan = this->plan(g.latent[0], g.latent[1], g.latent[2], budget);
    }
    const Needs need = needs(g, plan);
    const TileSet& set = need.set;
    // Its attention pipelines at once, before the first dispatch, unless pipeline_builds()'s
    // jobs built them already.
    runtime::run_concurrently(attention_builds(g, need));
    memory_.budget = budget;
    memory_.plan = plan;
    memory_.tiles = set.tiles.size();
    memory_.temporal_tiles = set.times;
    memory_.row_tiles = set.rows;
    memory_.column_tiles = set.columns;
    memory_.buffers = need.bytes();
    memory_.features = static_cast<std::size_t>(need.features) * 2;

    const auto buffer = [&](std::int64_t elements, Storage storage, const char* label) {
        return elements > 0 ? gpu_.new_buffer(static_cast<std::size_t>(elements) * 2, storage,
                                              Residency::activations, label)
                            : Buffer();
    };
    // A new buffer's residency commit takes about 30 ms a GB of the CPU, which encodes nothing
    // meanwhile. Stages 1 to 3 run in the context buffer, so only it is made before the GPU
    // starts; the features, which stage 3's upsample writes first, and the tiles' buffers are
    // made while it runs those stages.
    Buffers b;
    b.context = buffer(need.context, Storage::gpu_only, "diffusion decoder context");
    const auto allocate_tiles = [&] {
        b.features = buffer(need.features, Storage::gpu_only, "diffusion decoder features");
        b.h = buffer(need.h, Storage::gpu_only, "diffusion decoder residual stream");
        // Shared: a tile's frames, handed out from it, lie there after the final stage's rows.
        b.work = buffer(need.work, Storage::shared, "diffusion decoder work");
        for (std::size_t index = 0; index < need.raws; ++index) {
            b.raw[index] = buffer(need.raw, Storage::shared, "diffusion decoder tile frames");
        }
        b.canvas = buffer(need.canvas, Storage::shared, "diffusion decoder group frames");
        b.strips = buffer(need.strips, Storage::gpu_only, "diffusion decoder rows above");
        b.tail =
            buffer(need.overlap, Storage::shared, "diffusion decoder previous group's overlap");
        b.blended = buffer(need.overlap, Storage::shared, "diffusion decoder blended overlap");
        if (need.overlap > 0) {
            b.weights =
                gpu_.new_buffer(static_cast<std::size_t>(2 * set.blend_frames) * sizeof(float),
                                Storage::shared, Residency::activations, "overlap weights");
        }
    };
    const DiffusionRotary rotary(gpu_, need.rotary[0], need.rotary[1], need.rotary[2]);

    // The noise stream, fresh at the request's seed, one draw per tile.
    std::optional<kernels::NoiseStream> stream;
    if (p.mlx) {
        stream.emplace(*p.mlx, options_.seed);
    } else {
        stream.emplace(*p.torch, options_.seed);
    }

    // Where h and the work region lie: in the context buffer for stages 1 to 3, then their own.
    std::uint64_t h_address = b.context.gpu_address();
    std::uint64_t work = h_address + static_cast<std::uint64_t>(need.early_h) * 2;
    const auto& values = p.vae.winograd.values;

    // One block over the `grid` tokens in h. Final-stage blocks add the context's projection
    // first and modulate their norms.
    const auto run_block = [&](runtime::CommandBuffer& commands, std::size_t stage,
                               const Block& block, const Extents& grid, std::uint64_t context) {
        const std::int64_t width = c.stage_channels[stage];
        const std::int64_t tokens = tokens_of(grid);
        const std::int64_t feature = tokens * width;
        const std::uint64_t h = h_address;
        const std::uint64_t x = work, q = work + feature * 2, k = q + feature * 2,
                            v = k + feature * 2;
        const Signal stream_rows = rows_at(h, tokens, width);
        const bool final = block.context.has_value();
        if (final) {
            block.context->encode(p.products, commands, rows_at(context, tokens, width),
                                  stream_rows, {.gate = block.gate_ctx, .residual = &stream_rows});
        }
        const auto normalize = [&](const TensorView& weight, int scale, int shift) {
            if (final) {
                const Modulation sc{
                    block.modulation + static_cast<std::uint64_t>(scale * width * 4), 0, 0};
                const Modulation sh{
                    block.modulation + static_cast<std::uint64_t>(shift * width * 4), 0, 0};
                p.modulate->encode(commands, matrix_at(h, tokens, width),
                                   matrix_at(x, tokens, width), sc, sh, kNormEps, &weight);
            } else {
                p.norms.at(static_cast<int>(width))
                    .encode(commands, matrix_at(h, tokens, width), weight,
                            matrix_at(x, tokens, width), kNormEps, 0.0f);
            }
        };
        normalize(block.norm1, kScaleMsa, kShiftMsa);
        p.qk.encode(commands, matrix_at(x, tokens, width), block.qk.weights(), block.q_norm,
                    block.k_norm, rotary, {grid[0], grid[1], grid[2]}, matrix_at(q, tokens, width),
                    matrix_at(k, tokens, width), kNormEps);
        block.v.encode(p.products, commands, rows_at(x, tokens, width), rows_at(v, tokens, width));
        // The attention's output over its queries, then its projection into h in place.
        p.attentions[stage].encode(commands, matrix_at(q, tokens, width),
                                   matrix_at(k, tokens, width), matrix_at(v, tokens, width),
                                   matrix_at(q, tokens, width), extents3(grid));
        block.proj.encode(p.products, commands, rows_at(q, tokens, width), stream_rows,
                          {.gate = block.gate_msa, .residual = &stream_rows});
        normalize(block.norm2, kScaleMlp, kShiftMlp);
        // The SwiGLU chunk by chunk, each down product adding into h in place, its gate and up
        // product and their activation where Q, K and V were.
        const std::int64_t hidden = c.hidden(stage);
        const std::int64_t chunk = std::min(tokens, chunk_rows(hidden));
        const std::uint64_t gate_up = q;
        const std::uint64_t activated =
            gate_up + static_cast<std::uint64_t>(chunk * 2 * hidden) * 2;
        for (std::int64_t start = 0; start < tokens; start += chunk) {
            const std::int64_t n = std::min(chunk, tokens - start);
            const auto offset = static_cast<std::uint64_t>(start * width) * 2;
            block.gate_up.encode(p.products, commands, rows_at(x + offset, n, width),
                                 rows_at(gate_up, n, 2 * hidden));
            kernels::encode_silu_mul(values, commands, matrix_at(gate_up, n, 2 * hidden),
                                     matrix_at(activated, n, hidden));
            const Signal rows = rows_at(h + offset, n, width);
            block.down.encode(p.products, commands, rows_at(activated, n, hidden), rows,
                              {.gate = block.gate_mlp, .residual = &rows});
        }
    };
    // The tiles' buffers are made once the queue holds three of stages 1 to 3's blocks, its
    // deepest (a commit waits for the command buffer three before it): a block there takes about
    // 90 ms of GPU at 768x448x121, so their 0.2 s of residency commits overlap the GPU's work.
    bool tiles_allocated = false;
    int early_blocks = 0;
    // The features and the tiles' buffers, made at once the first time anything needs them.
    const auto ensure_tiles = [&] {
        if (!tiles_allocated) {
            allocate_tiles();
            tiles_allocated = true;
        }
    };
    const auto run_stage = [&](const std::string& label, std::size_t stage, const Extents& grid,
                               std::uint64_t context) {
        for (std::size_t index = 0; index < p.stages[stage].size(); ++index) {
            runtime::CommandBuffer commands =
                gpu_.begin(label + ": stage " + std::to_string(stage + 1));
            run_block(commands, stage, p.stages[stage][index], grid, context);
            gpu_.commit(commands);
            if (++early_blocks == 3) {
                ensure_tiles();
            }
        }
    };
    // An upsample of the `grid` tokens in h, written where its pixel shuffle places them.
    // `grid`'s frames all, or the first `frames` of them.
    const auto upsample = [&](runtime::CommandBuffer& commands, std::size_t stage, Extents grid,
                              bool drop, std::uint64_t to, std::int64_t frames_read = 0) {
        if (frames_read > 0) {
            grid[0] = frames_read;
        }
        const std::int64_t tokens = tokens_of(grid);
        kernels::product::Placement placement = p.placements[stage].product_placement(
            {grid[0], grid[1], grid[2], c.stage_channels[stage]},
            static_cast<int>(p.upsamples[stage].out_features()));
        if (!drop) {
            placement.drop_frames = 0;
        }
        const std::int64_t frames = grid[0] * c.upsamples[stage].stride[0] - placement.drop_frames;
        p.upsamples[stage].encode(
            p.products, commands, rows_at(h_address, tokens, c.stage_channels[stage]),
            rows_at(to, frames * placement.out_height * placement.out_width, placement.channels),
            {.placement = &placement});
    };

    // Stages 1 to 3 over the whole latent: its frames denormalized, padded to the working floor
    // and followed by the ghost frames, each stage's blocks and upsample.
    const std::size_t stages = c.deterministic_stages();
    {
        runtime::CommandBuffer commands =
            gpu_.begin("decode stages 1 to " + std::to_string(stages - 1) + ": conv_in");
        const std::int64_t C = c.latent_channels;
        const std::int64_t latent_shape[] = {g.latent[0], g.latent[1], g.latent[2], C};
        const TensorView denormalized =
            TensorView::dense(DType::f16, latent_shape, work, runtime::HostBytes());
        encode_latent_in(p.vae, commands, latent, 0,
                         runtime::view(p.statistics, DType::f32, {2, C}), denormalized);
        const Extents& grid = g.grids.front();
        std::vector<std::uint32_t> rows;
        rows.reserve(static_cast<std::size_t>(tokens_of(grid)));
        for (std::int64_t f = 0; f < grid[0]; ++f) {
            const std::int64_t sf = std::min(f, g.latent[0] - 1);
            for (std::int64_t y = 0; y < grid[1]; ++y) {
                const std::int64_t sy =
                    std::clamp(y - g.before[1], std::int64_t{0}, g.latent[1] - 1);
                for (std::int64_t x = 0; x < grid[2]; ++x) {
                    const std::int64_t sx =
                        std::clamp(x - g.before[2], std::int64_t{0}, g.latent[2] - 1);
                    rows.push_back(
                        static_cast<std::uint32_t>((sf * g.latent[1] + sy) * g.latent[2] + sx));
                }
            }
        }
        const std::uint64_t padded = work + static_cast<std::uint64_t>(tokens_of(g.latent) * C) * 2;
        kernels::encode_map(values, commands,
                            matrix_at(denormalized.address, tokens_of(g.latent), C),
                            matrix_at(padded, tokens_of(grid), C), {}, rows);
        if (stages == 1) {
            ensure_tiles();
        }
        const std::uint64_t first = stages == 1 ? b.features.gpu_address() : h_address;
        p.conv_in->encode(p.products, commands, rows_at(padded, tokens_of(grid), C),
                          rows_at(first, tokens_of(grid), c.stage_channels[0]));
        gpu_.commit(commands);
    }
    for (std::size_t s = 0; s + 1 < stages; ++s) {
        const std::string label = "decode stages 1 to " + std::to_string(stages - 1);
        run_stage(label, s, g.grids[s], 0);
        runtime::CommandBuffer commands = gpu_.begin(label + ": upsample " + std::to_string(s + 1));
        if (s + 2 < stages) {
            // Through the work region into h, for the next stage's blocks.
            upsample(commands, s, g.grids[s], true, work);
            const std::int64_t next = tokens_of(g.grids[s + 1]) * c.stage_channels[s + 1];
            kernels::encode_map(values, commands, matrix_at(work, 1, next),
                                matrix_at(h_address, 1, next));
        } else {
            ensure_tiles();
            upsample(commands, s, g.grids[s], true, b.features.gpu_address());
        }
        gpu_.commit(commands);
    }

    ensure_tiles();
    h_address = b.h.gpu_address();
    work = b.work.gpu_address();

    // Stage 4 and the final stage per tile, then the tiles' frames placed, blended and handed out.
    const std::size_t last = stages - 1;
    const std::int64_t C4 = c.stage_channels[last], C5 = c.final_channels();
    const std::int64_t frame_elements = g.height * g.width * c.out_channels;
    const std::int64_t pixels_per_token = std::int64_t{c.patch_size} * c.patch_size;
    const bool direct = need.canvas == 0;
    const Extents& features_grid = g.grids.back();
    std::int64_t emitted = 0;
    std::int64_t tail_frames = 0;
    std::size_t time_index = 0;
    for (std::size_t index = 0; index < set.tiles.size(); ++index) {
        const Tile& tile = set.tiles[index];
        const std::string label =
            "decode tile " + std::to_string(index + 1) + " of " + std::to_string(set.tiles.size());
        {
            // The tile's cells of the resident features, copied into h.
            runtime::CommandBuffer commands =
                gpu_.begin(label + ": stage " + std::to_string(last + 1) + " input");
            const std::int64_t tokens = tokens_of(tile.stage4);
            const bool whole_frames = tile.y0 == 0 && tile.y1 == features_grid[1] && tile.x0 == 0 &&
                                      tile.x1 == features_grid[2];
            const std::int64_t plane = features_grid[1] * features_grid[2];
            if (whole_frames) {
                kernels::encode_map(
                    values, commands,
                    matrix_at(b.features.gpu_address() +
                                  static_cast<std::uint64_t>(tile.t0 * plane * C4) * 2,
                              tokens, C4),
                    matrix_at(h_address, tokens, C4));
            } else {
                std::vector<std::uint32_t> rows;
                rows.reserve(static_cast<std::size_t>(tokens));
                for (std::int64_t f = tile.t0; f < tile.t1; ++f) {
                    for (std::int64_t y = tile.y0; y < tile.y1; ++y) {
                        for (std::int64_t x = tile.x0; x < tile.x1; ++x) {
                            rows.push_back(static_cast<std::uint32_t>(
                                (f * features_grid[1] + y) * features_grid[2] + x));
                        }
                    }
                }
                kernels::encode_map(
                    values, commands,
                    matrix_at(b.features.gpu_address(), tokens_of(features_grid), C4),
                    matrix_at(h_address, tokens, C4), {}, rows);
            }
            gpu_.commit(commands);
        }
        run_stage(label, last, tile.stage4, 0);
        const bool sharpen = options_.sharpening.sharpen != 0.0;
        const std::int64_t tokens = tokens_of(tile.final);
        {
            runtime::CommandBuffer commands =
                gpu_.begin(label + ": upsample " + std::to_string(last + 1));
            const bool drop = tile.origin && c.upsamples[last].stride[0] > 1;
            upsample(commands, last, tile.stage4, drop, sharpen ? work : b.context.gpu_address(),
                     tile.upsampled);
            // The ghost frames' crop keeps a prefix of the frames, so the context needs no copy.
            if (sharpen) {
                p.sharpening.encode(commands, matrix_at(work, tokens, C5),
                                    {tile.final[0], tile.final[1], tile.final[2]},
                                    matrix_at(b.context.gpu_address(), tokens, C5),
                                    options_.sharpening.sharpen_radius / c.patch_size,
                                    static_cast<float>(options_.sharpening.sharpen));
            }
            // The tile's pixel noise, drawn patchified, then its projection into h.
            const kernels::NoisePatches patches{c.out_channels, tile.final[0],
                                                tile.final[1] * c.patch_size,
                                                tile.final[2] * c.patch_size, c.patch_size};
            stream->normal(commands, matrix_at(work, tokens, pixels_per_token * c.out_channels),
                           {.mlx_values = DType::f16, .patches = &patches});
            p.conv_in_x_t->encode(p.products, commands,
                                  rows_at(work, tokens, pixels_per_token * c.out_channels),
                                  rows_at(h_address, tokens, C5));
            gpu_.commit(commands);
        }
        run_stage(label, stages, tile.final, b.context.gpu_address());
        const Buffer& raw = need.raws > 0 ? b.raw[tile.column % 2] : b.work;
        const std::size_t raw_offset =
            need.raws > 0 ? 0 : static_cast<std::size_t>(tokens * C5) * 2;
        const std::int64_t tile_frames = tile.final[0];
        const std::int64_t tile_height = tile.final[1] * c.patch_size;
        const std::int64_t tile_width = tile.final[2] * c.patch_size;
        {
            runtime::CommandBuffer commands = gpu_.begin(label + ": conv_out");
            p.norms.at(static_cast<int>(C5))
                .encode(commands, matrix_at(h_address, tokens, C5), p.norm_out,
                        matrix_at(work, tokens, C5), kNormEps, 0.0f);
            kernels::product::Placement placement =
                p.unpatchify.product_placement({tile.final[0], tile.final[1], tile.final[2], C5},
                                               static_cast<int>(p.conv_out->out_features()));
            p.conv_out->encode(
                p.products, commands, rows_at(work, tokens, C5),
                rows_at(raw.gpu_address() + raw_offset, tokens * pixels_per_token, c.out_channels),
                {.placement = &placement});
            p.finite.encode(
                commands, runtime::view(raw, DType::f16,
                                        {tile_frames * tile_height * tile_width * 3}, raw_offset));
            gpu_.wait(gpu_.commit(commands));
        }
        if (p.finite.first()) {
            throw Error("LTX diffusion video decoder: tile " + std::to_string(index + 1) + " of " +
                        std::to_string(set.tiles.size()) +
                        " decoded to frames that are not finite; the FP16 decoder overflowed. A "
                        "decode restart with --video-vae conv re-decodes with the conv decoder");
        }

        // The tile into its group's frames: the content's crop, and the blends with the tiles
        // above and to the left.
        const Buffer* group = &raw;
        std::size_t group_offset = raw_offset;
        if (!direct) {
            group = &b.canvas;
            group_offset = 0;
            runtime::CommandBuffer commands = gpu_.begin(label + ": place");
            const std::int64_t keep_rows =
                tile.row + 1 < set.rows ? set.stride_h * set.scale_h : tile_height;
            const std::int64_t keep_columns =
                tile.column + 1 < set.columns ? set.stride_w * set.scale_w : tile_width;
            const TensorView frames = runtime::view(
                raw, DType::f16, {tile_frames, tile_height, tile_width, 3}, raw_offset);
            // The strip of the tile above in this column, and the tile to the left as decoded.
            std::int64_t strip_offset = 0;
            for (std::size_t column = 0; column < tile.column; ++column) {
                const Tile& t = set.tiles[column];
                strip_offset += tile_frames * std::min(set.blend_rows, t.final[1] * c.patch_size) *
                                t.final[2] * c.patch_size * 3;
            }
            const std::int64_t strip_rows = std::min(set.blend_rows, tile_height);
            TileNeighbor above;
            if (tile.row > 0) {
                const Tile& upper = set.tiles[index - set.columns];
                const std::int64_t rows = std::min(set.blend_rows, upper.final[1] * c.patch_size);
                above.frames =
                    runtime::view(b.strips, DType::f16, {tile_frames, rows, tile_width, 3},
                                  static_cast<std::size_t>(strip_offset) * 2);
                above.extent = std::min(rows, tile_height);
            }
            TileNeighbor left;
            if (tile.column > 0) {
                const Tile& previous = set.tiles[index - 1];
                const std::int64_t width = previous.final[2] * c.patch_size;
                left.frames = runtime::view(b.raw[(tile.column - 1) % 2], DType::f16,
                                            {tile_frames, tile_height, width, 3});
                left.extent = std::min({width, tile_width, set.blend_columns});
            }
            encode_place_tile(
                p.vae, commands, frames, keep_rows, keep_columns, above, left,
                runtime::view(b.canvas, DType::f16, {tile_frames, g.height, g.width, 3}),
                tile.y0 * set.scale_h - g.before[1] * c.space_scale(),
                tile.x0 * set.scale_w - g.before[2] * c.space_scale());
            if (tile.row + 1 < set.rows) {
                // This tile's last rows, for the tile below.
                std::vector<std::uint32_t> rows;
                for (std::int64_t f = 0; f < tile_frames; ++f) {
                    for (std::int64_t r = tile_height - strip_rows; r < tile_height; ++r) {
                        rows.push_back(static_cast<std::uint32_t>(f * tile_height + r));
                    }
                }
                kernels::encode_map(
                    values, commands,
                    matrix_at(raw.gpu_address() + raw_offset, tile_frames * tile_height,
                              tile_width * 3),
                    matrix_at(b.strips.gpu_address() + static_cast<std::uint64_t>(strip_offset) * 2,
                              tile_frames * strip_rows, tile_width * 3),
                    {}, rows);
            }
            gpu_.wait(gpu_.commit(commands));
        }
        if (index + 1 < set.tiles.size() && set.tiles[index + 1].time == tile.time) {
            continue;
        }

        // The group's frames: blended with the previous group's last ones over the overlap, then
        // handed out up to where the next group starts, or to the end.
        const bool last_group = index + 1 == set.tiles.size();
        std::int64_t emit =
            last_group ? tile_frames
                       : set.stride_t * set.scale_t - (time_index == 0 && set.scale_t == 2 ? 1 : 0);
        emit = std::min(emit, g.frames - emitted);
        std::int64_t blend = 0;
        if (tail_frames > 0) {
            blend = std::min(tail_frames, tile_frames);
            for (std::int64_t f = 0; f < blend; ++f) {
                const float alpha = static_cast<float>(f) / static_cast<float>(blend);
                b.weights.bytes().store<float>(static_cast<std::size_t>(f), 1.0f - alpha);
                b.weights.bytes().store<float>(static_cast<std::size_t>(blend + f), alpha);
            }
            const std::int64_t shape[] = {blend, frame_elements};
            const auto frame_bytes = static_cast<std::uint64_t>(frame_elements) * 2;
            runtime::CommandBuffer commands = gpu_.begin(label + ": blend");
            encode_blend_frames(
                p.vae, commands,
                TensorView::dense(DType::f16, shape,
                                  b.tail.gpu_address() +
                                      static_cast<std::uint64_t>(tail_frames - blend) * frame_bytes,
                                  runtime::HostBytes()),
                TensorView::dense(DType::f16, shape, group->gpu_address() + group_offset,
                                  runtime::HostBytes()),
                runtime::view(b.weights, DType::f32, {2, blend}),
                runtime::view(b.blended, DType::f16, shape));
            gpu_.wait(gpu_.commit(commands));
            const std::int64_t blended = std::min(blend, emit);
            if (blended > 0) {
                sink.consume(frames_in(b.blended, 0, 0, blended, g.height, g.width), emitted);
            }
        }
        if (emit > blend) {
            sink.consume(frames_in(*group, group_offset, blend, emit - blend, g.height, g.width),
                         emitted + blend);
        }
        emitted += std::max<std::int64_t>(emit, 0);
        tail_frames = 0;
        if (!last_group && set.blend_frames > 0) {
            // The group's last frames, unblended, for the next group's blend; copied on the GPU
            // before the next tile overwrites them.
            tail_frames = std::min(tile_frames, set.blend_frames);
            const std::int64_t shape[] = {tail_frames, frame_elements};
            runtime::CommandBuffer commands = gpu_.begin(label + ": tail");
            kernels::encode_map(
                values, commands,
                TensorView::dense(
                    DType::f16, shape,
                    group->gpu_address() + group_offset +
                        static_cast<std::uint64_t>((tile_frames - tail_frames) * frame_elements) *
                            2,
                    runtime::HostBytes()),
                runtime::view(b.tail, DType::f16, shape));
            gpu_.commit(commands);
        }
        ++time_index;
    }
    require(emitted == g.frames, "the tiles handed out " + std::to_string(emitted) + " of " +
                                     std::to_string(g.frames) + " frames");
    noise_state_ = {stream->backend(), stream->seed(), stream->draws(), stream->elements(),
                    stream->philox_blocks()};
}

}  // namespace kinomtl::ltx2
