#include "kinomtl/leftovers.hpp"

#include <utility>

namespace kinomtl {

Leftover::Leftover(Leftovers* host, const std::filesystem::path& path, Leftovers::Kind kind)
    : host_(host), registration_(host != nullptr ? host->add(kind, path, {}) : -1) {}

Leftover::Leftover(Leftovers* host, const std::filesystem::path& staged,
                   const std::filesystem::path& target)
    : host_(host),
      registration_(host != nullptr ? host->add(Leftovers::Kind::move, staged, target) : -1) {}

Leftover::Leftover(Leftover&& other) noexcept
    : host_(std::exchange(other.host_, nullptr)),
      registration_(std::exchange(other.registration_, -1)) {}

Leftover& Leftover::operator=(Leftover&& other) noexcept {
    if (this != &other) {
        if (registration_ >= 0) {
            host_->withdraw(registration_);
        }
        host_ = std::exchange(other.host_, nullptr);
        registration_ = std::exchange(other.registration_, -1);
    }
    return *this;
}

Leftover::~Leftover() {
    if (registration_ >= 0) {
        host_->withdraw(registration_);
    }
}

}  // namespace kinomtl
