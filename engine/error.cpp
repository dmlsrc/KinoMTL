#include "kinomtl/error.hpp"

#include <string>
#include <string_view>

namespace kinomtl {

void Require::fail(std::string_view message) const {
    throw Error(std::string(prefix_) + std::string(message));
}

}  // namespace kinomtl
