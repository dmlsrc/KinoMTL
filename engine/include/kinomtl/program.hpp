// What the C runtime hands the program: the arguments main receives and the environment, each
// read through the one place its raw pointers become bounded views.
#pragma once

#include <span>
#include <string_view>
#include <vector>

namespace kinomtl {

// The arguments main receives, argv[0] first: argc pointers to NUL-terminated strings, which the
// C runtime keeps through main.
std::span<char* const> program_arguments(int argc, char** argv);

// The environment's NAME=VALUE entries, as the C runtime holds them. Nothing may change the
// environment while they are in use, so read them before threads start.
std::vector<std::string_view> environment_entries();

}  // namespace kinomtl
