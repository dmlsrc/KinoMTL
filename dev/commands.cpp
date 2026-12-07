#include "dev/commands.hpp"

#include <algorithm>
#include <array>
#include <optional>

#include "cli/usage.hpp"
#include "kinomtl/ltx2/options.hpp"

namespace kinomtl::dev {

// Each defined in its own file.
extern const Command kKernel, kDecode, kTransformer, kDenoise, kUpscale, kAdain, kGauge, kCoherence,
    kEncodeImage, kEncodeVideo, kEncodeAudio, kNoise, kTokenize, kGemma, kText, kDuration;

std::span<const Command* const> commands() {
    static constexpr std::array<const Command*, 16> kCommands = {
        &kKernel,   &kDecode,    &kTransformer, &kDenoise,     &kUpscale,     &kAdain,
        &kGauge,    &kCoherence, &kEncodeImage, &kEncodeVideo, &kEncodeAudio, &kNoise,
        &kTokenize, &kGemma,     &kText,        &kDuration};
    return kCommands;
}

std::vector<cli::Option> prompt_options(config::PromptSource& source) {
    return {
        cli::value("--prompt", "TEXT",
                   "the prompt, whitespace stripped from both ends; an empty one is refused",
                   [&source](std::string_view text) { source.text = std::string(text); }),
        cli::path("--prompt-file", "PATH",
                  "one complete prompt from a UTF-8 file: a leading ~ expanded, one BOM dropped, "
                  "\\r\\n and \\r read as \\n, the ends stripped and the line breaks inside kept; "
                  "an empty file is refused",
                  source.file),
        cli::flag("--prompt-unconditional", "the empty prompt, through the same encoding",
                  source.unconditional),
    };
}

cli::Option rank26_option(bool& feed_forward, bool& projections) {
    constexpr std::array kEvery = {
        ltx2::Rank26Products{true, false}, ltx2::Rank26Products{false, true},
        ltx2::Rank26Products{true, true}, ltx2::Rank26Products{false, false}};
    std::string spellings, listed;
    for (std::size_t i = 0; i < std::size(kEvery); ++i) {
        const std::string name(kEvery[i].name());
        spellings += (i == 0 ? "" : "|") + name;
        listed += (i == 0 ? "" : i + 1 == std::size(kEvery) ? " or " : ", ") + name;
    }
    return cli::value(
        "--rank26", spellings,
        "the products that run through AlphaTensor's rank-26 block products where they pay: "
        "feed-forward, the video feed-forward from 512 video tokens; projections, the video "
        "attention projections from their floors (512 to 4,096 tokens); all, both (the default); "
        "or off, neither",
        [&feed_forward, &projections, listed](std::string_view text) {
            const std::optional<ltx2::Rank26Products> products = ltx2::Rank26Products::parse(text);
            if (!products) {
                throw cli::UsageError("--rank26 takes " + listed + ", not " + std::string(text));
            }
            feed_forward = products->feed_forward;
            projections = products->projections;
        });
}

cli::Option hidden_states_option(std::string_view help, runtime::DType& target) {
    return cli::choice("--hidden-states", help,
                       {{"f16", runtime::DType::f16}, {"f32", runtime::DType::f32}}, target);
}

std::vector<int> read_blocks(std::string_view option, std::string_view text) {
    std::vector<int> blocks;
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        const std::string_view item = text.substr(0, comma);
        text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
        const std::size_t dash = item.find('-');
        const int first = cli::read_count<int>(option, item.substr(0, dash));
        const int last = dash == std::string_view::npos
                             ? first
                             : cli::read_count<int>(option, item.substr(dash + 1));
        if (last < first) {
            throw cli::UsageError(std::string(option) + ": the range " + std::string(item) +
                                  " runs backward");
        }
        for (int block = first; block <= last; ++block) {
            blocks.push_back(block);
        }
    }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    return blocks;
}

}  // namespace kinomtl::dev
