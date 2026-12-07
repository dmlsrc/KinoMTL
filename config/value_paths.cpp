#include "config/value_paths.hpp"

#include <string_view>
#include <utility>

#include "kinomtl/text/value.hpp"

namespace kinomtl::config {

const text::Value* value_at(const text::Value& root, std::string_view name) {
    return root.find(name);
}

// A value at a path when it is set and not cleared.
const text::Value* given(const text::Value& root, std::string_view path) {
    const text::Value* value = value_at(root, path);
    return value != nullptr && !value->is(VKind::null) ? value : nullptr;
}

void set_at(text::Value& root, std::string_view name, text::Value value) {
    root.set(name, std::move(value));
}

}  // namespace kinomtl::config
