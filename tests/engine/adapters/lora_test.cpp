// Ordinary checkpoint parsing preserves target names and alpha, inventories full differences and
// B biases in every standard spelling, and refuses incomplete, ambiguous or structurally
// unsupported factors. Model admission owns unrelated tensor names.
#include "engine/adapters/lora.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "engine/runtime/tensor.hpp"
#include "kinomtl/error.hpp"
#include "tests/support/checkpoint_writer.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl;
using runtime::DType;

void names_and_alpha(const std::filesystem::path& directory) {
    const std::array<std::pair<std::string, std::string>, 4> spellings{{
        {"lora_A.weight", "lora_B.weight"},
        {"lora_down.weight", "lora_up.weight"},
        {"lora_A", "lora_B"},
        {"lora_down", "lora_up"},
    }};
    std::vector<test::Entry> tensors;
    std::map<std::string, float> fill;
    for (std::size_t i = 0; i < spellings.size(); ++i) {
        const std::string target = "block." + std::to_string(i) + ".projection";
        const auto& [down, up] = spellings[i];
        tensors.push_back({target + "." + down, DType::bf16, {2, 3}});
        tensors.push_back({target + "." + up, DType::f32, {5, 2}});
        if (i > 0) {
            tensors.push_back({target + ".alpha", DType::f32, {1}});
            fill[target + ".alpha"] = i == 1 ? 0.0f : i == 2 ? 3.0f : -2.0f;
        }
    }
    tensors.push_back({"unrelated.weight", DType::f32, {2, 3}});
    tensors.push_back({"block.0.projection.lora_B.bias", DType::f32, {5}});
    const auto path = directory / "names.safetensors";
    test::write_checkpoint(path, tensors, 1701, fill);
    const adapters::LoraFile file(path);
    KINOMTL_EXPECT(file.entries().size() == 4, "all four target pairs are inventoried");
    KINOMTL_EXPECT(file.unrecognized_tensors().size() == 1 &&
                       file.unrecognized_tensors()[0] == "unrelated.weight",
                   "unrelated tensors remain visible for model admission and receipts");
    for (const adapters::LoraEntry& entry : file.entries()) {
        KINOMTL_EXPECT(entry.inputs == 3 && entry.outputs == 5 && entry.rank == 2,
                       "logical matrix dimensions come from the factors");
        if (entry.target == "block.0.projection") {
            KINOMTL_EXPECT(entry.up_bias_key == "block.0.projection.lora_B.bias",
                           "the optional B bias is inventoried independently of its weight pair");
            KINOMTL_EXPECT(!entry.alpha,
                           "missing alpha stays distinguishable from an explicit one");
        } else if (entry.target == "block.1.projection") {
            KINOMTL_EXPECT(entry.alpha == 0.0, "the saved zero-alpha convention is preserved");
        } else if (entry.target == "block.2.projection") {
            KINOMTL_EXPECT(entry.alpha == 3.0, "fractional intrinsic alpha/rank is retained");
        } else {
            KINOMTL_EXPECT(entry.target == "block.3.projection" && entry.alpha == -2.0,
                           "negative alpha is meaningful and target prefixes are unchanged");
        }
    }
}

void differences(const std::filesystem::path& directory) {
    // ComfyUI's and LyCORIS's spellings, alone or beside a pair, and kohya's B bias.
    const auto path = directory / "differences.safetensors";
    test::write_checkpoint(path,
                           {{"block.0.norm.diff", DType::f32, {4}},
                            {"block.1.norm.w_norm", DType::bf16, {4}},
                            {"block.2.table.diff", DType::bf16, {2, 4}},
                            {"block.3.projection.diff_b", DType::f32, {5}},
                            {"block.4.projection.b_norm", DType::f32, {5}},
                            {"block.5.projection.lora_A.weight", DType::f32, {2, 3}},
                            {"block.5.projection.lora_B.weight", DType::f32, {5, 2}},
                            {"block.5.projection.lora_up.bias", DType::f32, {5}},
                            {"block.6.projection.lora_down.weight", DType::f32, {2, 3}},
                            {"block.6.projection.lora_up.weight", DType::f32, {5, 2}},
                            {"block.6.projection.diff_b", DType::bf16, {5}}},
                           1703);
    const adapters::LoraFile file(path);
    std::map<std::string, const adapters::DifferenceEntry*> found;
    for (const adapters::DifferenceEntry& difference : file.differences()) {
        found[difference.key] = &difference;
    }
    using adapters::DifferencePart;
    const auto inventoried = [&](const std::string& key, const std::string& target,
                                 DifferencePart part, const std::vector<std::int64_t>& shape) {
        const auto at = found.find(key);
        return at != found.end() && at->second->target == target && at->second->part == part &&
               at->second->shape == shape;
    };
    KINOMTL_EXPECT(
        found.size() == 6 && file.unrecognized_tensors().empty() &&
            inventoried("block.0.norm.diff", "block.0.norm", DifferencePart::tensor, {4}) &&
            inventoried("block.1.norm.w_norm", "block.1.norm", DifferencePart::tensor, {4}) &&
            inventoried("block.2.table.diff", "block.2.table", DifferencePart::tensor, {2, 4}) &&
            inventoried("block.3.projection.diff_b", "block.3.projection", DifferencePart::bias,
                        {5}) &&
            inventoried("block.4.projection.b_norm", "block.4.projection", DifferencePart::bias,
                        {5}) &&
            inventoried("block.6.projection.diff_b", "block.6.projection", DifferencePart::bias,
                        {5}),
        "every difference spelling is inventoried with its target and the part it updates");
    const auto pair = std::ranges::find(file.entries(), std::string("block.5.projection"),
                                        &adapters::LoraEntry::target);
    KINOMTL_EXPECT(file.entries().size() == 2 && pair != file.entries().end() &&
                       pair->up_bias_key == "block.5.projection.lora_up.bias",
                   "kohya's B bias spelling belongs to its pair, beside a bias difference's pair");
    const auto alone = directory / "difference-alone.safetensors";
    test::write_checkpoint(alone, {{"block.table.diff", DType::f32, {2, 4}}}, 1704);
    const adapters::LoraFile only(alone);
    KINOMTL_EXPECT(only.entries().empty() && only.differences().size() == 1,
                   "a file of differences alone is an adapter");
}

void malformed(const std::filesystem::path& directory) {
    const std::vector<test::Entry> valid{{"p.lora_A.weight", DType::f32, {2, 3}},
                                         {"p.lora_B.weight", DType::bf16, {5, 2}}};
    int fixture = 0;
    const auto refused = [&](std::vector<test::Entry> entries, const std::string& message,
                             const std::map<std::string, float>& fill = {}) {
        const auto path = directory / ("bad-" + std::to_string(fixture++) + ".safetensors");
        test::write_checkpoint(path, std::move(entries), 1702, fill);
        bool caught = false;
        try {
            const adapters::LoraFile file(path);
        } catch (const Error& error) {
            caught = std::string(error.what()).find(message) != std::string::npos;
        }
        KINOMTL_EXPECT(caught, "malformed adapter must report: " + message);
    };
    auto entries = valid;
    entries.pop_back();
    refused(entries, "both down and up");
    entries = valid;
    entries.push_back({"p.lora_down", DType::f32, {2, 3}});
    refused(entries, "duplicate factor role");
    entries = valid;
    entries.push_back({"p.extra", DType::f32, {1}});
    refused(entries, "unsupported semantic tensor");
    entries = valid;
    entries[1].shape = {5, 3};
    refused(entries, "mismatched factor ranks");
    entries = valid;
    entries[0].shape = {2, 3, 1};
    refused(entries, "nonempty matrix");
    entries[0].shape = {0, 3};
    refused(entries, "nonempty matrix");
    entries = valid;
    entries[0].dtype = DType::i32;
    refused(entries, "must be BF16, F16 or F32");
    entries = valid;
    entries.push_back({"p.alpha", DType::f32, {2}});
    refused(entries, "must be a scalar");
    entries.back().shape = {};
    refused(entries, "must be finite", {{"p.alpha", std::numeric_limits<float>::infinity()}});
    refused({}, "no ordinary LoRA factors");
    // One operation on a target's weight, one update to its bias; a difference has no scale of
    // its own; a bias is a vector of the pair's outputs.
    entries = valid;
    entries.push_back({"p.diff", DType::f32, {5, 3}});
    refused(entries, "both LoRA factors and a difference");
    refused({{"q.diff", DType::f32, {4}}, {"q.w_norm", DType::f32, {4}}}, "duplicate factor role");
    refused({{"q.diff_b", DType::f32, {4}}, {"q.b_norm", DType::f32, {4}}},
            "duplicate factor role");
    entries = valid;
    entries.push_back({"p.lora_B.bias", DType::f32, {5}});
    entries.push_back({"p.diff_b", DType::f32, {5}});
    refused(entries, "both a LoRA B bias and a bias difference");
    entries = valid;
    entries.push_back({"p.lora_B.bias", DType::f32, {4}});
    refused(entries, "must have the factors' 5 outputs");
    refused({{"q.diff", DType::f32, {4}}, {"q.alpha", DType::f32, {}}},
            "no meaning for a difference");
    refused({{"q.lora_up.bias", DType::f32, {4}}}, "B bias without its factors");
    refused({{"q.diff_b", DType::f32, {2, 2}}}, "must be a nonempty vector");
    refused({{"q.diff", DType::f32, {2, 2, 2}}}, "nonempty vector or matrix");
    refused({{"q.w_norm", DType::i32, {4}}}, "must be BF16, F16 or F32");
}

}  // namespace

int main() {
    return kinomtl::test::run("lora", [] {
        test::TemporaryDirectory directory;
        names_and_alpha(directory.path);
        differences(directory.path);
        malformed(directory.path);
    });
}
