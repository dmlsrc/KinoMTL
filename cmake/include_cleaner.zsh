#!/bin/zsh
# Unused includes, found by LLVM's clang-tidy through its misc-include-cleaner check, the engine
# behind clangd's unused-include warnings: a sweep before a commit, not a gate. Xcode ships no
# clang-tidy; Homebrew's keg-only llvm formula does. Its clang reads the SDK's libc++ here, the
# headers the build compiles against, rather than its own.
#
#   cmake/include_cleaner.zsh [--fix] [--all] [BUILD_DIR]
#
# By default it checks the files that differ from HEAD, untracked ones included: in a few seconds,
# where checking every file parses each with all it includes, about 40 s. --all checks every
# translation unit and header. A header change can leave an include unused in a file that did not
# change, when a declaration moves to another header; only --all finds that.
#
# misc-include-cleaner turns itself off for Objective-C, as clangd's unused-include warnings do,
# so the .mm files and the headers that import a framework go to LLVM's clang-include-cleaner, on
# the same library. That cannot tie Objective-C uses to Apple's framework headers (an @"..." literal
# to NSString, a message to its class, AVFAudio's classes to the AVFoundation umbrella that
# imports them), so in those files a framework import, <Name/...>, is never reported.
#
# BUILD_DIR (default build) holds the compile_commands.json that CMake writes when configured with
# -DCMAKE_EXPORT_COMPILE_COMMANDS=ON. Headers are not translation units, so they get a pass of
# their own, parsed as C++ headers with the build's include paths. <mach/mach.h> is Apple's
# documented umbrella header for the Mach calls and stays where the check would name its parts;
# <sys/types.h>, POSIX's header for pid_t, stays where it would name Apple's private one.
# The check's other half, adding missing direct includes, is off. --fix removes what it finds;
# rebuild after, since a file may have used a removed header's own includes.
set -eu
setopt pipefail

fix=()
all=0
while [[ ${1:-} == --* ]]; do
  case $1 in
    --fix) fix=(--fix) ;;
    --all) all=1 ;;
    *)
      print -u2 "unknown option $1; usage: include_cleaner.zsh [--fix] [--all] [BUILD_DIR]"
      exit 2
      ;;
  esac
  shift
done
root=${0:A:h:h}
build=${1:-build}
llvm=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
[[ -x $llvm/clang-tidy ]] || {
  print -u2 "no clang-tidy in $llvm (brew install llvm, or set LLVM_BIN)"
  exit 2
}
[[ -f $root/$build/compile_commands.json ]] || {
  print -u2 "no $build/compile_commands.json: configure with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
  exit 2
}
sdk=$(xcrun --show-sdk-path)
libcxx="-stdlib++-isystem$sdk/usr/include/c++/v1"
config="{CheckOptions: {misc-include-cleaner.MissingIncludes: false,"
config+=" misc-include-cleaner.IgnoreHeaders: 'mach/mach\.h;sys/types\.h'}}"
report=$(mktemp -t include_cleaner)
trap 'rm -f "$report"' EXIT

cd "$root"
# The files to check. Untracked ones count, so a new file is checked before its first commit.
parts='^(engine|config|cli|runner|dev|tests)/'
if (( all )); then
  sources=(${(f)"$(git ls-files --cached --others --exclude-standard '*.mm' |
      grep -E "$parts" || true)"})
  sources=(${sources:#})
  headers=$(git ls-files --cached --others --exclude-standard 'engine/*.hpp' 'config/*.hpp' \
      'cli/*.hpp' 'runner/*.hpp' 'dev/*.hpp' 'tests/*.hpp')
  scope="every translation unit and header"
else
  changed=$({
    git diff --name-only --diff-filter=d HEAD
    git ls-files --others --exclude-standard
  } | sort -u)
  sources=(${(f)"$(print -r -- "$changed" | grep -E "$parts.*\.(cpp|mm)\$" || true)"})
  sources=(${sources:#})
  headers=$(print -r -- "$changed" | grep -E "$parts.*\.hpp\$" || true)
  count_headers=$(print -r -- "$headers" | grep -c . || true)
  counted() { (( $1 == 1 )) && print -r -- "$1 $2" || print -r -- "$1 ${2}s"; }
  scope="$(counted ${#sources} 'changed source') and $(counted $count_headers 'changed header')"
  scope+="; --all checks every file"
  if (( ${#sources} == 0 && count_headers == 0 )); then
    print "no changed sources or headers; --all checks every file"
    exit 0
  fi
fi

# C++ translation units as the build compiles them: all of compile_commands.json's with --all,
# else the entries whose paths match the changed sources. Objective-C++ ones go below.
cxx_sources=(${(M)sources:#*.cpp})
objc_sources=(${(M)sources:#*.mm})
if (( all || ${#cxx_sources} )); then
  matches=()
  (( all )) && matches=('\.cpp$')
  for source in $cxx_sources; do
    matches+=("^$(print -r -- "$root/$source" | sed 's/[^A-Za-z0-9_/]/\\&/g')\$")
  done
  "$llvm/run-clang-tidy" -p "$build" -clang-tidy-binary "$llvm/clang-tidy" \
    -clang-apply-replacements-binary "$llvm/clang-apply-replacements" \
    -checks='-*,misc-include-cleaner' -config="$config" -extra-arg="-isysroot$sdk" \
    -extra-arg="$libcxx" -extra-arg=-Wno-error -quiet ${fix:+-fix} $matches >> "$report" 2>&1 ||
    true
fi
# C++ headers each on its own. A header that imports a framework is for Objective-C++ files only,
# and goes below.
objc=$(print -r -- "$headers" | xargs grep -l '^#import' || true)
cxx=$(print -r -- "$headers" | grep -vxF -e "$objc" || true)
print -r -- "$cxx" | xargs -P "$(sysctl -n hw.ncpu)" -I{} \
  "$llvm/clang-tidy" --checks='-*,misc-include-cleaner' --config="$config" --quiet $fix {} \
  -- -xc++-header -std=c++26 -I. -Iengine/include -isysroot "$sdk" "$libcxx" -arch arm64 \
  -mmacosx-version-min=27.0 >> "$report" 2>&1 || true

# Objective-C++ files and headers through clang-include-cleaner, its removals but framework imports
# written as clang-tidy writes its findings. FILE, then the tool's arguments.
objcxx_check() {
  local file=$1
  shift
  "$llvm/clang-include-cleaner" --print=changes --disable-insert \
    --ignore-headers='mach/mach\.h,sys/types\.h' "$@" 2>> "$report" |
    awk -v file="$root/$file" '/^- / && $2 !~ /^<[A-Z][A-Za-z0-9_]*\// {
      header = $2; gsub(/^[<"]|[>"]$/, "", header)
      line = $3; sub(/^@Line:/, "", line)
      print file ":" line ":1: warning: included header " header \
        " is not used directly [clang-include-cleaner]"
    }' >> "$report" || true
}
ncpu=$(sysctl -n hw.ncpu)
started=0
for source in $objc_sources; do
  objcxx_check "$source" -p "$build" --extra-arg="-isysroot$sdk" --extra-arg="$libcxx" \
    --extra-arg=-Wno-error "$source" &
  (( ++started % ncpu )) || wait
done
for header in ${(f)objc}; do
  objcxx_check "$header" "$header" -- -xobjective-c++-header -fobjc-arc -std=c++26 -I. \
    -Iengine/include -isysroot "$sdk" "$libcxx" -arch arm64 -mmacosx-version-min=27.0 &
  (( ++started % ncpu )) || wait
done
wait

findings=$(grep -E 'warning: included header .* is not used directly' "$report" | sort -u || true)
if [[ -n $findings ]]; then
  print -r -- "$findings" | sed "s|^$root/||"
fi
# clang-tidy removed its own findings; clang-include-cleaner's are removed here, each line only
# while it is still an include, the last first in each file so that earlier lines keep their
# numbers.
if (( ${#fix} )); then
  print -r -- "$findings" | { grep -F '[clang-include-cleaner]' || true; } |
    sort -t: -k1,1 -k2,2nr | while IFS=: read -r source_file line _; do
      # Not `path`, which zsh ties to PATH.
      if sed -n "${line}p" "$source_file" | grep -qE '^#(include|import) '; then
        sed -i '' "${line}d" "$source_file"
      else
        print -u2 "${source_file#$root/}:$line is no longer an include; left as it is"
      fi
    done
fi
count=$(print -r -- "$findings" | grep -c . || true)
print "unused includes: $count${fix:+ (removed)}, in $scope"
[[ $count -eq 0 || ${#fix} -gt 0 ]]
