// Prompt weights: a phrase of a prompt written (TEXT:WEIGHT) is read as TEXT, and the text
// attention of both streams adds WEIGHT to the logits of the context rows TEXT's tokens fill, for
// every token, in every block and step (GenerateRequest::prompt_weights); written
// (TEXT:WEIGHT:v) or (TEXT:WEIGHT:a), the video's alone or the audio's alone. A weight is in
// natural-log units: +3 multiplies the phrase's attention by e^3 before the softmax renormalizes,
// a negative weight lowers it.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace kinomtl::ltx2 {

// The streams whose text attention a weighted phrase weights.
enum class WeightedStreams { both, video, audio };

// A weighted phrase: bytes [first, end) of a prompt's plain text, its weight and its streams.
struct WeightedPhrase {
    std::size_t first = 0;
    std::size_t end = 0;
    double weight = 0.0;
    WeightedStreams streams = WeightedStreams::both;

    bool operator==(const WeightedPhrase&) const = default;
};

// A prompt with its weights read: the plain text its text encoder reads, and its weighted phrases
// in order.
struct WeightedPrompt {
    std::string text;
    std::vector<WeightedPhrase> phrases;
};

// The largest weight's magnitude: the dense attention's largest key bias.
inline constexpr double kMaxPromptWeight = 128.0;

// "both", "video" or "audio".
std::string_view weighted_streams_name(WeightedStreams streams) noexcept;

// Reads the weights of `prompt`: each (TEXT:WEIGHT), TEXT any text and WEIGHT a decimal number
// with an optional sign (3, -4, +1.5, .5), becomes TEXT without the white space at its ends,
// weighted by WEIGHT in both streams; (TEXT:WEIGHT:v) in the video's alone and (TEXT:WEIGHT:a)
// in the audio's alone. White space around the weight and the stream is allowed. The parentheses,
// the colons, the weight and the stream leave the text. Parentheses whose text does not end so
// stay as they are, as does a parenthesis without its pair, and a weighted phrase may hold such
// parentheses. Throws kinomtl::Error for a weighted phrase inside another, a phrase with no text,
// or a weight beyond kMaxPromptWeight in magnitude.
WeightedPrompt read_prompt_weights(std::string_view prompt);

}  // namespace kinomtl::ltx2
