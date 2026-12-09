# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(rubigi VERSION 0)

include(FetchContent)

cmake_host_system_information(
    RESULT NCPU
    QUERY NUMBER_OF_LOGICAL_CORES
)

# Optional: Add a message to confirm the detection
message(STATUS "Detected ${NCPU} cores.")

set(Z3_MIN_VERSION "4.15.3")
# Portable nvlitmus: fully static, with z3 from libz3.a
option(NVLITMUS_STATIC "Link nvlitmus statically (needs libz3.a)" OFF)
if(NVLITMUS_STATIC)
  find_library(Z3_STATIC_LIBRARY libz3.a REQUIRED)
  add_library(z3::libz3 STATIC IMPORTED)
  set_target_properties(z3::libz3 PROPERTIES IMPORTED_LOCATION ${Z3_STATIC_LIBRARY})
endif()
# Adapted from Z3's README-CMake.md (MIT); see THIRD_PARTY_NOTICES.md.
# First, try to find Z3 on the system
find_package(Z3 ${Z3_MIN_VERSION} CONFIG QUIET)
if(Z3_FOUND)
  message(STATUS "Found system Z3 version ${Z3_VERSION_STRING}")
  # Z3_LIBRARIES will contain z3::libz3
else()
  message(STATUS "System Z3 not found or version too old, fetching Z3 ${Z3_MIN_VERSION}")

  # Fallback to FetchContent
  include(FetchContent)
  FetchContent_Declare(Z3
    GIT_REPOSITORY https://github.com/Z3Prover/z3
    GIT_TAG        z3-${Z3_MIN_VERSION}
    )
  FetchContent_MakeAvailable(Z3)

  # Add the C++ API include directory for z3++.h
  if(TARGET libz3)
    target_include_directories(libz3 INTERFACE
      $<BUILD_INTERFACE:${z3_SOURCE_DIR}/src/api/c++>
    )
  endif()

  # Create an alias to match the system install target name
  if(NOT TARGET z3::libz3)
    add_library(z3::libz3 ALIAS libz3)
  endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FORCE_COLOR "Force colored compiler output" OFF)

set(FLAGS "-Wall;-Werror;-fno-rtti;-Wimplicit-fallthrough")
if(FORCE_COLOR)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    list(APPEND FLAGS "-fcolor-diagnostics")
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND FLAGS "-fdiagnostics-color=always")
  endif()
endif()

# scripts/clang-tidy.sh reads compile_commands.json, which lists only the
# targets defined after CMAKE_EXPORT_COMPILE_COMMANDS is set.
find_program(CLANG_TIDY NAMES clang-tidy)
if(CLANG_TIDY)
  execute_process(
    COMMAND ${CLANG_TIDY} --list-checks --checks=-*,misc-include-cleaner
    OUTPUT_VARIABLE CLANG_TIDY_INCLUDE_CLEANER_CHECKS
    ERROR_QUIET)
endif()
if(CLANG_TIDY_INCLUDE_CLEANER_CHECKS MATCHES "misc-include-cleaner")
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

add_library(rubigi INTERFACE)
target_compile_options(rubigi INTERFACE ${FLAGS})
target_include_directories(rubigi INTERFACE src)
target_link_libraries(rubigi INTERFACE z3::libz3 pthread)

if (CMAKE_COMPILER_IS_GNUCC AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(rubigi INTERFACE stdc++fs)
endif()

target_sources(rubigi INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/relation.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/relation.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/graphviz.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/graphviz.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/solver.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/solver.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/telemetry.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/telemetry.cpp
)

################################################################################

add_library(ptx INTERFACE)
target_compile_options(ptx INTERFACE ${FLAGS})
target_include_directories(ptx INTERFACE src)
target_link_libraries(ptx INTERFACE rubigi)
target_sources(ptx INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/ptx.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/ptx.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/inst.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/inst.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/program.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/program.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/parser.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/parser.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/from_cuda.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/from_cuda.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/model.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/model.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/instructions.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/program_to_model.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/program_to_model.cpp

    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/debug.h
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ptx/debug.cpp
)

################################################################################

# Adapted from the CMake Community Wiki "RPATH handling" (CC BY 2.5).
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# the RPATH to be used when installing, but only if it's not a system directory
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_PREFIX}/lib" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
endif("${isSystemDir}" STREQUAL "-1")

add_executable(nvlitmus
    src/tools/nvlitmus/main.cpp
)
target_compile_options(nvlitmus PRIVATE ${FLAGS})
# The commit hash is read when CMake configures, so reconfigure after new commits.
find_package(Git QUIET)
set(NVLITMUS_COMMIT_HASH "unknown")
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short HEAD
    OUTPUT_VARIABLE git_commit_hash
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE git_result)
  if(git_result EQUAL 0)
    set(NVLITMUS_COMMIT_HASH "${git_commit_hash}")
  endif()
endif()
# NVLitmus is only built from source, so its version is the CHANGELOG.md
# release with -dev.
target_compile_definitions(nvlitmus PRIVATE
    NVLITMUS_VERSION="v${PROJECT_VERSION}-dev"
    NVLITMUS_COMMIT_HASH="${NVLITMUS_COMMIT_HASH}")
target_include_directories(nvlitmus PRIVATE src)
target_link_libraries(nvlitmus PRIVATE ptx)
if(NVLITMUS_STATIC)
  target_link_options(nvlitmus PRIVATE -static)
endif()

install(TARGETS nvlitmus DESTINATION bin)
install(FILES include/nvlitmus.h DESTINATION include)
install(FILES LICENSE DESTINATION share/doc/rubigi)

################################################################################

set(CTEST_OUTPUT_ON_FAILURE ON)
include(CTest)
set(NVLITMUS_PATH "${CMAKE_CURRENT_BINARY_DIR}")
set(NVLITMUS_PREFIX "${CMAKE_INSTALL_PREFIX}")
set(NVLITMUS_OUTPUT_PATH "${CMAKE_CURRENT_BINARY_DIR}/Testing")
set(LD_LIBRARY_PATH "${CMAKE_CURRENT_BINARY_DIR}/_deps/z3-build")

find_program(CLANG_FORMAT NAMES clang-format)
if(CLANG_FORMAT)
  file(GLOB_RECURSE NVLITMUS_FORMAT_SOURCES CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/*.cpp ${PROJECT_SOURCE_DIR}/src/*.h)
  set(NVLITMUS_CLANG_FORMAT
    ${CLANG_FORMAT} -style=file:${PROJECT_SOURCE_DIR}/.clang-format)
  # Add target: make format
  add_custom_target(format
    COMMAND ${NVLITMUS_CLANG_FORMAT} -i ${NVLITMUS_FORMAT_SOURCES})
  # Add target: make check-format
  add_custom_target(check-format
    COMMAND ${NVLITMUS_CLANG_FORMAT} --dry-run --Werror ${NVLITMUS_FORMAT_SOURCES})
  # Add a test to check formatting:
  add_test(NAME test_clang_format_quick
    COMMAND ${NVLITMUS_CLANG_FORMAT} --dry-run --Werror ${NVLITMUS_FORMAT_SOURCES})
  set_tests_properties(test_clang_format_quick PROPERTIES LABELS "quick")
endif()

if(CLANG_TIDY_INCLUDE_CLEANER_CHECKS MATCHES "misc-include-cleaner")
  add_custom_target(check-tidy
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/clang-tidy.sh
      ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS nvlitmus
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Checking project include hygiene")
  add_custom_target(tidy
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/clang-tidy.sh
      ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR} --fix
    DEPENDS nvlitmus
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Fixing project include hygiene")
  add_test(NAME test_clang_tidy_quick
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/clang-tidy.sh
      ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(test_clang_tidy_quick PROPERTIES LABELS "quick")
endif()

find_program(RUFF_EXE_PATH NAMES ruff)
if(RUFF_EXE_PATH)
  add_test(NAME test_python_format_quick
      COMMAND ${RUFF_EXE_PATH} check ${CMAKE_CURRENT_SOURCE_DIR} --exclude ${CMAKE_CURRENT_SOURCE_DIR}/build_)
  set_tests_properties(test_python_format_quick PROPERTIES LABELS "quick")
else()
  message(WARNING "The 'ruff' linter was not found in the system PATH. Not Running test_python_format_quick")
endif()

# Regression suite for simpleptx tests
add_test(NAME test_simpleptx_retcode_quick
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_tests.py -t
      ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/simpleptx)
set_tests_properties(test_simpleptx_retcode_quick PROPERTIES LABELS "quick")
set_tests_properties(test_simpleptx_retcode_quick
    PROPERTIES ENVIRONMENT
        PATH=$ENV{PATH}:${NVLITMUS_PATH}
        NVLITMUS_OUTPUT_PATH=${NVLITMUS_OUTPUT_PATH}
        LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${LD_LIBRARY_PATH})

# Output tests: filecheck_runner runs each file's // RUN: command, then filecheck.
find_program(RUBIGI_FILECHECK_PYTHON NAMES python3 python
  DOC "Python 3 interpreter for scripts/filecheck_runner.py")
find_program(FILECHECK_EXE_PATH NAMES filecheck)

function(rubigi_add_filecheck_runner_test test_name timeout_sec)
  set(source_paths)
  foreach(source_subdir IN LISTS ARGN)
    list(APPEND source_paths "${CMAKE_CURRENT_SOURCE_DIR}/${source_subdir}")
  endforeach()
  add_test(NAME ${test_name}
    COMMAND "${RUBIGI_FILECHECK_PYTHON}"
      "${CMAKE_CURRENT_SOURCE_DIR}/scripts/filecheck_runner.py"
      ${source_paths}
      -w "${NCPU}" -t "${timeout_sec}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(${test_name} PROPERTIES LABELS "slow")
  set_tests_properties(${test_name}
    PROPERTIES ENVIRONMENT
      PATH=$ENV{PATH}:${NVLITMUS_PATH}
      NVLITMUS_OUTPUT_PATH=${NVLITMUS_OUTPUT_PATH}
      LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${LD_LIBRARY_PATH})
endfunction()

function(rubigi_add_filecheck_runner_quick_test test_name source_subdir timeout_sec)
  add_test(NAME ${test_name}
    COMMAND "${RUBIGI_FILECHECK_PYTHON}"
      "${CMAKE_CURRENT_SOURCE_DIR}/scripts/filecheck_runner.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/${source_subdir}"
      -w "${NCPU}" -t "${timeout_sec}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(${test_name} PROPERTIES LABELS "quick")
  set_tests_properties(${test_name}
    PROPERTIES ENVIRONMENT
      PATH=$ENV{PATH}:${NVLITMUS_PATH}
      NVLITMUS_OUTPUT_PATH=${NVLITMUS_OUTPUT_PATH}
      LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${LD_LIBRARY_PATH})
endfunction()

if(RUBIGI_FILECHECK_PYTHON AND FILECHECK_EXE_PATH)
  rubigi_add_filecheck_runner_quick_test(test_command_line_output_quick
    src/tests/command_line 120)
  rubigi_add_filecheck_runner_test(test_simpleptx_output_slow 720
    src/tests/simpleptx)
else()
  if(NOT RUBIGI_FILECHECK_PYTHON)
    message(WARNING "Python 3 was not found (python3/python). Not running FileCheck output tests.")
  endif()
  if(NOT FILECHECK_EXE_PATH)
    message(WARNING "The 'filecheck' program was not found in the system PATH. Not running FileCheck output tests.")
  endif()
endif()

# Regression suite for raw ptx tests
add_test(NAME test_ptx_retcode_quick
    COMMAND  ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_tests.py -t ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/ptx)
set_tests_properties(test_ptx_retcode_quick PROPERTIES LABELS "quick")
set_tests_properties(test_ptx_retcode_quick
    PROPERTIES ENVIRONMENT
        PATH=$ENV{PATH}:${NVLITMUS_PATH}
        NVLITMUS_OUTPUT_PATH=${NVLITMUS_OUTPUT_PATH}
        LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${LD_LIBRARY_PATH})

if(RUBIGI_FILECHECK_PYTHON AND FILECHECK_EXE_PATH)
  rubigi_add_filecheck_runner_test(test_ptx_output_slow 60
    src/tests/ptx)
endif()

# Regression suite for cuda tests
add_test(NAME test_cuda_retcode_quick
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_tests.py -t
      ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/cuda)
set_tests_properties(test_cuda_retcode_quick PROPERTIES LABELS "quick")
set_tests_properties(test_cuda_retcode_quick
    PROPERTIES ENVIRONMENT
        PATH=$ENV{PATH}:${NVLITMUS_PATH}
        NVLITMUS_OUTPUT_PATH=${NVLITMUS_OUTPUT_PATH}
        LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${LD_LIBRARY_PATH})

add_test(NAME test_gen_cuda_retcode_slow
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_tests.py -t
      ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/generated/cuda)
set_tests_properties(test_gen_cuda_retcode_slow PROPERTIES LABELS "slow")
set_tests_properties(test_gen_cuda_retcode_slow
    PROPERTIES ENVIRONMENT
        PATH=$ENV{PATH}:${NVLITMUS_PATH}
        NVLITMUS_OUTPUT_PATH=${NVLITMUS_OUTPUT_PATH}
        LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${LD_LIBRARY_PATH})

add_custom_target(
    test-quick
    COMMAND ${CMAKE_CTEST_COMMAND} ${CTEST_FLAGS} --label-regex "quick"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running quick CTest subset."
)

add_custom_target(
    test-slow
    COMMAND ${CMAKE_CTEST_COMMAND} ${CTEST_FLAGS} --label-regex "slow"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running slow CTest subset."
)

add_custom_target(
    test-no-cuda
    COMMAND ${CMAKE_COMMAND} -E env RUBIGI_NO_CUDA=1
            ${CMAKE_CTEST_COMMAND} ${CTEST_FLAGS} --exclude-regex "cuda"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running CTest without the tests that need CUDA."
)

if(RUBIGI_FILECHECK_PYTHON AND FILECHECK_EXE_PATH)
  rubigi_add_filecheck_runner_test(test_cuda_output_slow 720
    src/tests/cuda)
  rubigi_add_filecheck_runner_test(test_gen_cuda_output_slow 720
    src/tests/generated/cuda)
  rubigi_add_filecheck_runner_test(test_gen_simpleptx_output_slow 720
    src/tests/generated/simpleptx)
endif()

if(BUILD_TESTING)
  set(DOCTEST_VERSION "2.5.2")
  FetchContent_Declare(
    doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG        v${DOCTEST_VERSION}
  )
  set(DOCTEST_NO_INSTALL ON CACHE BOOL "Do not install doctest" FORCE)
  FetchContent_MakeAvailable(doctest)

  file(GLOB PTX_FRONTEND_UNIT_TEST_SOURCES CONFIGURE_DEPENDS
    src/tests/unit_tests/ptx_frontend_unit_tests/*.cpp)
  add_executable(ptx_frontend_unit_tests
    src/tests/unit_tests/doctest_main.cpp
    ${PTX_FRONTEND_UNIT_TEST_SOURCES})
  target_compile_options(ptx_frontend_unit_tests PRIVATE ${FLAGS})
  target_include_directories(ptx_frontend_unit_tests PRIVATE
    src
    src/tests/unit_tests
    ${doctest_SOURCE_DIR}
  )
  target_link_libraries(ptx_frontend_unit_tests PRIVATE ptx)

  add_test(NAME test_ptx_frontend_unit_tests COMMAND ptx_frontend_unit_tests)
  set_tests_properties(test_ptx_frontend_unit_tests PROPERTIES LABELS quick)
endif()
