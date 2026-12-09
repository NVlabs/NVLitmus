// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "ptx/from_cuda.h"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <vector>

namespace rubigi {
namespace ptx {

std::string ptxFromCUDA(std::string filename, bool disable_opts) {
    if (verbose_ > 0) {
        out() << "NOTE: NVLitmus analyzes the PTX that this CUDA code has\n"
                 "been compiled into by the specified version of nvcc.  It\n"
                 "does not directly analyze the CUDA source code itself.\n"
                 "Therefore, the analysis is being performed with some\n"
                 "caveats:\n"
              << "* There may be bugs in nvcc itself.\n"
              << "* Bugs in the CUDA code may be covered up during\n"
                 "  translation to PTX.\n"
              << "* There may be other valid PTX translations that have\n"
                 "  different behaviors.\n"
              << "\n";

        out() << "The nvcc version is:\n"
              << "\n";
    }

    std::string version_output;
    const int version_result =
        verbose_ > 0 ? runCommand({"nvcc", "--version"}, false, &version_output)
                     : runCommand({"nvcc", "--version"}, true);
    if (verbose_ > 0) {
        out() << version_output;
    }
    ASSERT_MSG(version_result == 0,
               "nvcc --version failed; check that nvcc is on PATH.");
    if (verbose_ > 0) {
        out() << "\n";
    }

    const std::optional<std::string> temporary_file =
        createTemporaryFile(tempPath() + "/rubigi_nvcc_XXXXXX");
    ASSERT_MSG(temporary_file.has_value(), "Could not create tmpfile");
    const std::string& ptxfile = *temporary_file;
    if (verbose_ > 0) {
        out() << "PTX file is " << ptxfile << "\n";
    }

    static char* c_prefix = getenv("NVLITMUS_PREFIX");
    static std::string prefix = c_prefix ? c_prefix : ".";
    // --x cu allows us to use cu.fail file extensions in the tests
    std::vector<std::string> command = {
        "nvcc",
        "--x",
        "cu",
        "-arch=sm_90",
        "-dc",
        "--ptx",
        "--pre-include",
        prefix + "/include/nvlitmus.h",
        filename,
        "-lineinfo",
        "-ptx",
        "-o",
        ptxfile,
    };
    if (disable_opts) {
        command.push_back("-G");
    }

    const int compile_result = runCommand(command);
    if (compile_result != 0) {
        std::remove(ptxfile.c_str());
    }
    ASSERT_MSG(compile_result == 0, "nvcc failed to compile the CUDA input.");

    return ptxfile;
}

}  // namespace ptx
}  // namespace rubigi
