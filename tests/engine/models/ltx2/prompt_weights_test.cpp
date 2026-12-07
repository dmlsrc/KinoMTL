// Prompt weights: the (TEXT:WEIGHT) syntax read_prompt_weights reads, and the context rows
// row_weights gives a prompt's phrases from its tokens' bytes.
#include "kinomtl/ltx2/prompt_weights.hpp"

#include <string>
#include <vector>

#include "engine/models/ltx2/prompt.hpp"
#include "engine/text/bpe.hpp"
#include "kinomtl/text/numbers.hpp"
#include "tests/support/harness.hpp"

namespace {

using namespace kinomtl::ltx2;
using kinomtl::test::expect_refused;
using kinomtl::text::Token;

std::string describe(const WeightedPrompt& prompt) {
    std::string out = "\"" + prompt.text + "\" [";
    for (std::size_t i = 0; i < prompt.phrases.size(); ++i) {
        const WeightedPhrase& p = prompt.phrases[i];
        out += (i ? ", " : "") + std::to_string(p.first) + "-" + std::to_string(p.end) + " " +
               kinomtl::text::shortest(p.weight) + " " +
               std::string(weighted_streams_name(p.streams));
    }
    return out + "]";
}

void check_reading() {
    struct Case {
        std::string prompt;
        std::string text;
        std::vector<WeightedPhrase> phrases;
        const char* rule;
    };
    const std::vector<Case> cases = {
        {"a small yellow bird", "a small yellow bird", {}, "a prompt without weights"},
        {"A (small yellow bird:3) sits", "A small yellow bird sits", {{2, 19, 3.0}}, "a phrase"},
        {"(a:1)(b:-2)", "ab", {{0, 1, 1.0}, {1, 2, -2.0}}, "phrases side by side"},
        {"x ( two words : -1.5 ) y",
         "x two words y",
         {{2, 11, -1.5}},
         "white space around the phrase and the weight"},
        {"(a:+.5) (b:4.)", "a b", {{0, 1, 0.5}, {2, 3, 4.0}}, "a plus, and points"},
        {"(note: see below)", "(note: see below)", {}, "a colon and no number"},
        {"(see figure)", "(see figure)", {}, "parentheses without a colon"},
        {"a smile :) and (b:2", "a smile :) and (b:2", {}, "parentheses without pairs"},
        {"(a car (vintage) parked:2)",
         "a car (vintage) parked",
         {{0, 22, 2.0}},
         "plain parentheses inside a phrase"},
        {"((red:2) or blue)", "(red or blue)", {{1, 4, 2.0}}, "a phrase in plain parentheses"},
        {"(x:1e3)", "(x:1e3)", {}, "an exponent"},
        {"(x:-)", "(x:-)", {}, "a sign alone"},
        {"(x:1.2.3)", "(x:1.2.3)", {}, "two points"},
        {"(x:.)", "(x:.)", {}, "a point without a digit"},
        {"(x: )", "(x: )", {}, "no weight after the colon"},
        {"(x:--1)", "(x:--1)", {}, "two signs"},
        {"(\xe6\x97\xa5:2)", "\xe6\x97\xa5", {{0, 3, 2.0}}, "UTF-8 text, counted in bytes"},
        {"(a:0)", "a", {{0, 1, 0.0}}, "a weight of 0"},
        {"(a:128)(b:-128)", "ab", {{0, 1, 128.0}, {1, 2, -128.0}}, "the largest weights"},
        {"(time 10:30)", "time 10", {{0, 7, 30.0}}, "any (text:number) is a weight"},
        {"a (black crow:3:v) caws",
         "a black crow caws",
         {{2, 12, 3.0, WeightedStreams::video}},
         "the video's alone"},
        {"(rain:-2:a)", "rain", {{0, 4, -2.0, WeightedStreams::audio}}, "the audio's alone"},
        {"( rain : 2 : a )",
         "rain",
         {{0, 4, 2.0, WeightedStreams::audio}},
         "white space around the stream"},
        {"(a:1:v)(b:2)(c:3:a)",
         "abc",
         {{0, 1, 1.0, WeightedStreams::video}, {1, 2, 2.0}, {2, 3, 3.0, WeightedStreams::audio}},
         "streams side by side"},
        {"(x:3:b)", "(x:3:b)", {}, "another stream"},
        {"(x:3:V)", "(x:3:V)", {}, "a capital stream"},
        {"(x:v)", "(x:v)", {}, "a stream without a weight"},
        {"(3:v)", "(3:v)", {}, "a stream after a number and no phrase"},
        {"(v:2)", "v", {{0, 1, 2.0}}, "a phrase named v"},
        {"(10:30:v)",
         "10",
         {{0, 2, 30.0, WeightedStreams::video}},
         "a stream after any (text:number)"},
    };
    for (const Case& c : cases) {
        const WeightedPrompt read = read_prompt_weights(c.prompt);
        const WeightedPrompt expected{c.text, c.phrases};
        KINOMTL_EXPECT(read.text == c.text && read.phrases == c.phrases,
                       std::string(c.rule) + ": " + describe(read) + ", not " + describe(expected));
    }
}

void check_reading_refusals() {
    expect_refused([] { read_prompt_weights("((a:2) b:3)"); }, "a weighted phrase in another");
    expect_refused([] { read_prompt_weights("x (y (a:2) b:3)"); }, "one deeper in another");
    expect_refused([] { read_prompt_weights("(:3)"); }, "a phrase with no text");
    expect_refused([] { read_prompt_weights("( \t:3)"); }, "a phrase of white space");
    expect_refused([] { read_prompt_weights("(a:128.5)"); }, "a weight beyond 128");
    expect_refused([] { read_prompt_weights("(a:-129)"); }, "a weight below -128");
    expect_refused([] { read_prompt_weights("(a:" + std::string(400, '9') + ")"); },
                   "a weight past a double's range");
}

std::string describe(const std::vector<float>& weights) {
    std::string out = "[";
    for (std::size_t i = 0; i < weights.size(); ++i) {
        out += (i ? ", " : "") + kinomtl::text::shortest(weights[i]);
    }
    return out + "]";
}

void check_rows() {
    // "A small yellow bird sits" as a Gemma tokenizer splits it: the BOS, then each word with the
    // space before it.
    const std::vector<Token> tokens = {{2, 0, 0},   {10, 0, 1},   {11, 1, 7},
                                       {12, 7, 14}, {13, 14, 19}, {14, 19, 24}};
    const WeightedPrompt bird{"A small yellow bird sits", {{2, 19, 3.0}}};
    std::vector<PromptWeightReport> reports;
    const RowWeights weights = row_weights(tokens, bird, 8, reports);
    KINOMTL_EXPECT((weights.video == std::vector<float>{0, 0, 3, 3, 3, 0, 0, 0}) &&
                       weights.audio == weights.video,
                   "each of the phrase's tokens' rows, and no other, in both streams: " +
                       describe(weights.video) + ", " + describe(weights.audio));
    KINOMTL_EXPECT(reports.size() == 1 && reports[0].phrase == "small yellow bird" &&
                       reports[0].weight == 3.0 && reports[0].first_row == 2 &&
                       reports[0].end_row == 5,
                   "the phrase's report");

    // One token, "sunflower", for two phrases: each takes the token it touches, and the token's
    // row adds their weights.
    const std::vector<Token> one = {{2, 0, 0}, {20, 0, 9}};
    const WeightedPrompt halves{"sunflower", {{0, 3, 2.0}, {3, 9, -0.5}}};
    std::vector<PromptWeightReport> both;
    const RowWeights summed = row_weights(one, halves, 3, both);
    KINOMTL_EXPECT((summed.video == std::vector<float>{0, 1.5f, 0}), "a shared token adds both");
    KINOMTL_EXPECT(both.size() == 2 && both[0].first_row == 1 && both[0].end_row == 2 &&
                       both[1].first_row == 1 && both[1].end_row == 2,
                   "both phrases name the shared row");

    // A phrase past the cut to the most tokens has no rows.
    const std::vector<Token> cut = {{2, 0, 0}, {10, 0, 1}};
    std::vector<PromptWeightReport> none;
    const RowWeights zero = row_weights(cut, bird, 4, none);
    KINOMTL_EXPECT((zero.video == std::vector<float>{0, 0, 0, 0}) && zero.audio == zero.video &&
                       none.size() == 1 && none[0].first_row == 0 && none[0].end_row == 0,
                   "a phrase the cut left out weights nothing and has an empty range");

    expect_refused(
        [&] {
            std::vector<PromptWeightReport> r;
            row_weights(tokens, bird, 5, r);
        },
        "more tokens than context rows");
    expect_refused(
        [&] {
            std::vector<PromptWeightReport> r;
            row_weights(one, WeightedPrompt{"sunflower", {{0, 3, 100.0}, {3, 9, 100.0}}}, 3, r);
        },
        "a row whose weights add up beyond 128");

    // A stream's phrases weight that stream's rows alone, and a row adds only its own stream's;
    // so two phrases of different streams on one token stay within 128 each.
    const WeightedPrompt split{"A small yellow bird sits",
                               {{2, 7, 2.0, WeightedStreams::video},
                                {8, 14, -1.0, WeightedStreams::audio},
                                {15, 19, 4.0}}};
    std::vector<PromptWeightReport> streams;
    const RowWeights each = row_weights(tokens, split, 6, streams);
    KINOMTL_EXPECT((each.video == std::vector<float>{0, 0, 2, 0, 4, 0}) &&
                       (each.audio == std::vector<float>{0, 0, 0, -1, 4, 0}),
                   "each stream's rows: " + describe(each.video) + ", " + describe(each.audio));
    KINOMTL_EXPECT(streams.size() == 3 && streams[0].streams == WeightedStreams::video &&
                       streams[1].streams == WeightedStreams::audio &&
                       streams[2].streams == WeightedStreams::both,
                   "each phrase's report names its streams");
    std::vector<PromptWeightReport> apart;
    const RowWeights within = row_weights(one,
                                          WeightedPrompt{"sunflower",
                                                         {{0, 3, 100.0, WeightedStreams::video},
                                                          {3, 9, 100.0, WeightedStreams::audio}}},
                                          3, apart);
    KINOMTL_EXPECT(within.video[1] == 100.0f && within.audio[1] == 100.0f,
                   "phrases of different streams on one token do not add");
}

}  // namespace

int main() {
    return kinomtl::test::run("prompt_weights", [] {
        check_reading();
        check_reading_refusals();
        check_rows();
    });
}
