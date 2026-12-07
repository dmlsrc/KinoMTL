# The core suite's guard, which CTest runs as the first and the last test of every run:
#
#   cmake -DPHASE=start -DSTAMP=<file> -P core_suite_guard.cmake
#   cmake -DPHASE=finish -DSTAMP=<file> -P core_suite_guard.cmake
#
# start refuses to let the suite run while another job holds the workspace GPU lock,
# $SHARED_TEMP_DIR/gpu.lock, and records the start time in STAMP. A job that takes the lock writes
# "pid <its process ID>" first in gpu.lock/owner, and a run it starts itself (that process is an
# ancestor of this one) goes ahead.
#
# finish fails the run when it took longer than the 30 s budget, in High Power mode on a machine
# with the workspace's variables (SHARED_TEMP_DIR set); elsewhere the budget is not enforced.
# Speed up, move or remove tests rather than raising the budget.

set(budget_seconds 30)

if(NOT DEFINED STAMP)
  message(FATAL_ERROR "core suite guard: STAMP is not set")
endif()

if(PHASE STREQUAL "start")
  # A refused run leaves no start time behind, so the budget check has nothing to time.
  file(REMOVE "${STAMP}")
  set(lock "$ENV{SHARED_TEMP_DIR}/gpu.lock")
  if(DEFINED ENV{SHARED_TEMP_DIR} AND IS_DIRECTORY "${lock}")
    set(holder "no owner file")
    set(started_by_holder FALSE)
    if(EXISTS "${lock}/owner")
      file(READ "${lock}/owner" owner)
      string(STRIP "${owner}" owner)
      string(REPLACE "\n" "; " holder "${owner}")
      if(owner MATCHES "^pid ([0-9]+)")
        set(owner_pid "${CMAKE_MATCH_1}")
        # This script's process, then its ancestors.
        execute_process(COMMAND sh -c "echo $PPID" OUTPUT_VARIABLE pid
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
        while(pid GREATER 1)
          if(pid EQUAL owner_pid)
            set(started_by_holder TRUE)
            break()
          endif()
          execute_process(COMMAND ps -o ppid= -p "${pid}" OUTPUT_VARIABLE pid
                          OUTPUT_STRIP_TRAILING_WHITESPACE)
          string(STRIP "${pid}" pid)
          if(NOT pid MATCHES "^[0-9]+$")
            break()
          endif()
        endwhile()
      endif()
    endif()
    if(NOT started_by_holder)
      message(FATAL_ERROR "${lock} is held (${holder}); tests do not run while it is")
    endif()
    message("core suite: the GPU lock is held by the job that started this run")
  endif()
  string(TIMESTAMP now "%s%f" UTC)
  file(WRITE "${STAMP}" "${now}\n")
elseif(PHASE STREQUAL "finish")
  if(NOT EXISTS "${STAMP}")
    message("core suite: the lock check did not start the run, so there is nothing to time")
    return()
  endif()
  file(READ "${STAMP}" started)
  string(STRIP "${started}" started)
  string(TIMESTAMP now "%s%f" UTC)
  math(EXPR elapsed_ms "(${now} - ${started}) / 1000")
  math(EXPR budget_ms "${budget_seconds} * 1000")
  math(EXPR whole "${elapsed_ms} / 1000")
  math(EXPR tenths "(${elapsed_ms} % 1000) / 100")
  set(elapsed "${whole}.${tenths}")
  if(elapsed_ms GREATER budget_ms AND DEFINED ENV{SHARED_TEMP_DIR})
    execute_process(COMMAND pmset -g OUTPUT_VARIABLE power)
    if(power MATCHES "(^|\n)[ \t]*powermode[ \t]+2[ \t]*(\n|$)")
      message(FATAL_ERROR "core suite took ${elapsed} s; its budget is ${budget_seconds} s in "
                          "High Power mode. Speed up, move or remove tests rather than raising "
                          "the budget.")
    endif()
  endif()
  message("core suite: ${elapsed} s of its ${budget_seconds} s budget")
else()
  message(FATAL_ERROR "core suite guard: PHASE must be start or finish, not '${PHASE}'")
endif()
