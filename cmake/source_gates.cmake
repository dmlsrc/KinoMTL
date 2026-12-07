# KinoMTL's source gates: its architecture rules, checked in every file git would commit (the
# tracked files and the untracked ones that are not ignored). CTest runs this script as the
# source_gates test; `cmake -P cmake/source_gates.cmake` runs it by hand. Every violation is
# printed with its file and the offending line, and any violation fails the run.
#
#   classic Metal  The Metal 4 command model only: no classic queue, command buffer or encoder,
#                  except in the files of CLASSIC_METAL_ALLOWLIST.
#   MLX            No MLX include, no MLX or metal-cpp namespace, no MLX package or library.
#   Python         No embedded interpreter, no Python source or script, no Python build step.
#   layout         The parts depend one way. The engine includes no configuration, command
#                  line, program or test; configuration no command line, program or test; the
#                  command line no program or test; the runner and the developer commands
#                  neither each other nor a test. Configuration, the command line, the runner
#                  and the public headers reach the engine through its public headers alone.
#                  Shared engine code, test support and the shared code's tests include no
#                  model, its code, tests or public headers (kinomtl/MODEL/; kinomtl/text/
#                  is shared code, no model's), and no model includes another's. No
#                  kernel family, shared or a model's, includes a
#                  shared layer (engine/layers/), which run on them. Generic configuration
#                  includes no model's configuration (config/MODEL/) but in its catalog,
#                  config/models.cpp, and no model's public headers; the command line includes
#                  neither; the runner's generic code
#                  includes neither, nor a model's command (runner/MODEL/) but in its catalog,
#                  runner/main.cpp. A model's configuration and command include no other
#                  model's configuration, command or public headers. Includes name paths from
#                  the repository root, never climbing with "..", and the public headers as
#                  kinomtl/....
#
# Machine paths, personal names, AI attribution and non-ASCII text are checked before each
# commit, outside this repository.

# Files that may use the classic command model. It is empty; adding a file is an owner decision,
# recorded here with its reason.
set(CLASSIC_METAL_ALLOWLIST "")

cmake_path(GET CMAKE_CURRENT_LIST_DIR PARENT_PATH root)
find_program(git_command git REQUIRED)
execute_process(
  COMMAND "${git_command}" -C "${root}" -c core.quotepath=off
          ls-files --cached --others --exclude-standard
  OUTPUT_VARIABLE listing
  ERROR_VARIABLE error
  RESULT_VARIABLE status)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "source gates: git cannot list the files of ${root}: ${error}")
endif()
string(REPLACE "\n" ";" files "${listing}")
# This script names what it forbids, so it does not scan itself.
list(REMOVE_ITEM files "" "cmake/source_gates.cmake")
list(LENGTH files file_count)
if(file_count EQUAL 0)
  message(FATAL_ERROR "source gates: git listed no files in ${root}")
endif()

set(violations 0)

# Reports every line that matches any of the regular expressions after `scope`, in the files
# whose path matches `scope` and, when EXCEPT names an expression, does not match that.
function(gate rule scope)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "EXCEPT" "")
  list(JOIN arg_UNPARSED_ARGUMENTS "|" regex)
  foreach(path IN LISTS files)
    if(NOT path MATCHES "${scope}" OR NOT EXISTS "${root}/${path}")
      continue()
    endif()
    if(DEFINED arg_EXCEPT AND path MATCHES "${arg_EXCEPT}")
      continue()
    endif()
    if(rule STREQUAL "classic Metal" AND path IN_LIST CLASSIC_METAL_ALLOWLIST)
      continue()
    endif()
    file(STRINGS "${root}/${path}" lines REGEX "${regex}")
    foreach(line IN LISTS lines)
      string(STRIP "${line}" line)
      message("${rule}: ${path}: ${line}")
      math(EXPR violations "${violations} + 1")
    endforeach()
  endforeach()
  set(violations ${violations} PARENT_SCOPE)
endfunction()

set(code "\\.(h|hpp|c|cc|cpp|m|mm|metal)$")
set(cmake "(^|/)CMakeLists\\.txt$|\\.cmake$")
set(any ".")
set(nid "[^A-Za-z0-9_]")  # a character that cannot be part of an identifier

# Type names match whole identifiers, so the MTL4 types and the classic error domain stay usable;
# the queue factory matches as a prefix, so its With...: forms fail too.
gate("classic Metal" "${code}"
     "(^|${nid})MTLCommandQueue(${nid}|$)"
     "(^|${nid})MTLCommandBuffer(${nid}|$)"
     "(^|${nid})MTLComputeCommandEncoder(${nid}|$)"
     "(^|${nid})MTLBlitCommandEncoder(${nid}|$)"
     "(^|${nid})newCommandQueue"
     "(^|${nid})commandBufferWithUnretainedReferences(${nid}|$)"
     "computeCommandEncoderWithDispatchType:")

# An include of a path with an mlx component, the mlx and metal-cpp namespaces; in CMake, the MLX
# package or library.
gate("MLX" "${code}"
     "#[ \t]*(include|import)[ \t]*[<\"]([^>\"]*/)?mlx[-/._>\"]"
     "(^|${nid})(mlx|MTL|MTL4)::")
gate("MLX" "${cmake}"
     "find_package\\([ \t]*(MLX|mlx)"
     "(^|${nid})mlx(${nid}|$)"
     "-lmlx"
     "libmlx")

# The embedded interpreter and its binding layers; in CMake, finding, running or linking Python;
# anywhere, a Python script.
gate("Python" "${code}"
     "Python\\.h"
     "(^|${nid})Py_[A-Z]"
     "pybind11"
     "nanobind")
gate("Python" "${cmake}"
     "find_package\\([ \t]*Python"
     "Python[23]?_EXECUTABLE|PYTHON_EXECUTABLE"
     "(^|[ \t\"(])python[0-9.]*([ \t\")]|$)"
     "-framework[ \t]+Python|Python\\.framework|libpython")
gate("Python" "${any}" "^#!.*python")
foreach(path IN LISTS files)
  if(path MATCHES "\\.pyi?$")
    message("Python: ${path}: a Python source file")
    math(EXPR violations "${violations} + 1")
  endif()
endforeach()

# An include or import, quoted or angled; the path it names follows.
set(include "#[ \t]*(include|import)[ \t]*[<\"]")

# The engine is below the rest, configuration below the command line, the command line below
# the programs, and the runner and the developer commands stand apart. No product code includes
# a test.
gate("layout" "^engine/.*${code}" "${include}(config|cli|runner|dev|tests)/")
gate("layout" "^config/.*${code}" "${include}(cli|runner|dev|tests)/")
gate("layout" "^cli/.*${code}" "${include}(runner|dev|tests)/")
gate("layout" "^runner/.*${code}" "${include}(dev|tests)/")
gate("layout" "^dev/.*${code}" "${include}(runner|tests)/")

# The engine's API is its public headers, kinomtl/...: configuration, the command line and the
# runner include nothing else of the engine, and neither do the public headers themselves. The
# developer commands run the engine's parts alone, so they reach inside it.
gate("layout" "^(config|cli|runner|engine/include)/.*${code}" "${include}engine/")

# The models: each directory of engine/models/ and its tests, and each directory of the public
# headers, kinomtl/, but text/, which is the text code everything shares.
set(shared_api_directories text)
set(models "")
foreach(path IN LISTS files)
  if(path MATCHES "^(tests/)?engine/models/([^/]+)/")
    list(APPEND models "${CMAKE_MATCH_2}")
  elseif(path MATCHES "^engine/include/kinomtl/([^/]+)/"
         AND NOT CMAKE_MATCH_1 IN_LIST shared_api_directories)
    list(APPEND models "${CMAKE_MATCH_1}")
  endif()
endforeach()
list(REMOVE_DUPLICATES models)
list(JOIN models "|" model_names)

# Shared engine code knows no model, and neither do test support and the shared code's tests:
# no model's code or tests, and no model's public headers, kinomtl/MODEL/.
set(model_api "kinomtl/(${model_names})/")
gate("layout" "^engine/.*${code}" EXCEPT "^engine/(models|include/kinomtl/(${model_names}))/"
     "${include}engine/models/" "${include}${model_api}")
gate("layout" "^tests/(support|engine)/.*${code}" EXCEPT "^tests/engine/models/"
     "${include}(tests/)?engine/models/" "${include}${model_api}")

# The shared layers run on the kernel families, so no family, shared or a model's, includes a
# layer.
gate("layout" "^engine/(kernels|models/[^/]+/kernels)/.*${code}" "${include}engine/layers/")

# One model never includes another, in its code, its tests or its public headers.
foreach(model IN LISTS models)
  foreach(other IN LISTS models)
    if(NOT other STREQUAL model)
      gate("layout" "^((tests/)?engine/models|engine/include/kinomtl)/${model}/.*${code}"
           "${include}((tests/)?engine/models|kinomtl)/${other}/")
    endif()
  endforeach()
endforeach()

# Generic configuration knows no model: only its catalog, config/models.cpp, includes a model's
# configuration, config/MODEL/, and none of it includes a model's public headers. The command line
# knows no model either. The runner's generic code knows no model's configuration or public
# headers, and only its catalog, runner/main.cpp, includes a model's command, runner/MODEL/.
gate("layout" "^config/[^/]+${code}" EXCEPT "^config/models\\.cpp$"
     "${include}config/[^/\">]+/")
gate("layout" "^config/[^/]+${code}" "${include}${model_api}")
gate("layout" "^cli/.*${code}" "${include}config/[^/\">]+/" "${include}${model_api}")
gate("layout" "^runner/[^/]+${code}" "${include}config/[^/\">]+/" "${include}${model_api}")
gate("layout" "^runner/[^/]+${code}" EXCEPT "^runner/main\\.cpp$"
     "${include}runner/[^/\">]+/")

# A model's configuration and command include no other model's configuration, command or public
# headers.
set(config_models "")
set(runner_models "")
foreach(path IN LISTS files)
  if(path MATCHES "^config/([^/]+)/")
    list(APPEND config_models "${CMAKE_MATCH_1}")
  elseif(path MATCHES "^runner/([^/]+)/")
    list(APPEND runner_models "${CMAKE_MATCH_1}")
  endif()
endforeach()
list(REMOVE_DUPLICATES config_models)
list(REMOVE_DUPLICATES runner_models)
set(every_model ${models} ${config_models} ${runner_models})
list(REMOVE_DUPLICATES every_model)
foreach(part IN ITEMS config runner)
  foreach(model IN LISTS ${part}_models)
    foreach(other IN LISTS every_model)
      if(NOT other STREQUAL model)
        gate("layout" "^${part}/${model}/.*${code}" "${include}(config|runner|kinomtl)/${other}/")
      endif()
    endforeach()
  endforeach()
endforeach()

# Includes name paths from the repository root, never climbing with "..", and the public
# headers as kinomtl/..., the path the engine's include directory gives them.
gate("layout" "${code}" "${include}[^\">]*\\.\\./" "${include}engine/include/")

if(violations GREATER 0)
  message(FATAL_ERROR "source gates: ${violations} violation(s) in ${file_count} files")
endif()
message("source gates: ${file_count} files, no violations")
