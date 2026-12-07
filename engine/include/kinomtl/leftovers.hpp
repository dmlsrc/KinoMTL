// What a run leaves behind if its process ends without unwinding: the partial files and working
// directories it is writing, and the staged files it would put in place. A run removes them itself
// as it unwinds, after an error or a stop; a program that also handles signals passes a host
// (Leftovers), with which every writer registers what it writes, so a signal that ends the
// process removes it too. The command line's host is cli::SignalCleanup. A writer given no host
// registers nothing.
#pragma once

#include <filesystem>

namespace kinomtl {

class Leftovers {
   public:
    enum class Kind { file, directory, move };

    virtual ~Leftovers() = default;
    // Registers a file, or a directory that is removed only when empty, or for a move the staged
    // file `path` that replaces `target`. Returns the registration, which withdraw() takes, or -1
    // when the host could not register it.
    virtual int add(Kind kind, const std::filesystem::path& path,
                    const std::filesystem::path& target) = 0;
    // Withdraws a registration, removing nothing.
    virtual void withdraw(int registration) noexcept = 0;
};

// One registration with a host, withdrawn when this is destroyed or assigned over.
class Leftover {
   public:
    Leftover() = default;
    // Registers `path` with `host`; with no host, nothing.
    Leftover(Leftovers* host, const std::filesystem::path& path, Leftovers::Kind kind);
    // Registers the staged file `staged` to replace `target`, the same way.
    Leftover(Leftovers* host, const std::filesystem::path& staged,
             const std::filesystem::path& target);
    Leftover(Leftover&& other) noexcept;
    Leftover& operator=(Leftover&& other) noexcept;
    Leftover(const Leftover&) = delete;
    Leftover& operator=(const Leftover&) = delete;
    ~Leftover();

   private:
    Leftovers* host_ = nullptr;
    int registration_ = -1;
};

}  // namespace kinomtl
