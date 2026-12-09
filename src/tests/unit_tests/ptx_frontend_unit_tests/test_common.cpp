// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES
#include <doctest/doctest.h>
#include <signal.h>
#include <sys/resource.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "common.h"
#include "graphviz.h"
#include "ptx/from_cuda.h"
#include "test_helpers.h"

namespace {

namespace fs = std::filesystem;

fs::path uniqueTestPath(const std::string& stem) {
    return fs::path("/tmp") /
           (stem + "_" + std::to_string(static_cast<long long>(getpid())));
}

class ScopedTestPath {
  public:
    explicit ScopedTestPath(const std::string& stem)
        : path_(uniqueTestPath(stem)) {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }

    ~ScopedTestPath() {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }

    const fs::path& path() const {
        return path_;
    }

  private:
    fs::path path_;
};

void writeExecutable(const fs::path& path, const std::string& contents) {
    std::ofstream output(path);
    output << contents;
    output.close();
    DOCTEST_REQUIRE(output.good());
    fs::permissions(
        path,
        fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec,
        fs::perm_options::replace);
}

template <typename Fn>
void checkTemporaryCreationFailure(const std::string& test_name, Fn&& action,
                                   const std::string& message) {
    ScopedTestPath blocker("rubigi_invalid_tmpdir");
    std::ofstream output(blocker.path());
    output << "not a directory";
    output.close();
    DOCTEST_REQUIRE(output.good());

    const std::string captured = rubigi::test::capture_stdout_in_fresh_process(
        [&] {
            DOCTEST_REQUIRE(setenv("TMPDIR", blocker.path().c_str(), 1) == 0);
            action();
        },
        test_name);

    DOCTEST_CHECK(captured.find(message) != std::string::npos);
}

}  // namespace

DOCTEST_TEST_CASE("temporary file creation diagnoses an invalid TMPDIR") {
    constexpr const char* name =
        "temporary file creation diagnoses an invalid TMPDIR";
    checkTemporaryCreationFailure(
        name, [] { (void)rubigi::tempFile(); }, "Could not create tmpfile");
}

DOCTEST_TEST_CASE("Graphviz temporary input diagnoses an invalid TMPDIR") {
    constexpr const char* name =
        "Graphviz temporary input diagnoses an invalid TMPDIR";
    checkTemporaryCreationFailure(
        name,
        [] {
            ScopedTestPath output("rubigi_graphviz_invalid_tmpdir.svg");
            (void)rubigi::GVGraph{}.dumpSVG(output.path());
        },
        "Could not create temporary Graphviz input file");
}

DOCTEST_TEST_CASE("CUDA conversion diagnoses an invalid TMPDIR") {
    constexpr const char* name = "CUDA conversion diagnoses an invalid TMPDIR";
    checkTemporaryCreationFailure(
        name,
        [] {
            ScopedTestPath fake_bin("rubigi_nvcc_invalid_tmpdir");
            fs::create_directories(fake_bin.path());
            writeExecutable(fake_bin.path() / "nvcc", "#!/bin/sh\nexit 0\n");
            DOCTEST_REQUIRE(setenv("PATH", fake_bin.path().c_str(), 1) == 0);
            (void)rubigi::ptx::ptxFromCUDA("unused.cu");
        },
        "Could not create tmpfile");
}

DOCTEST_TEST_CASE("dumpSVG diagnoses failure to write its temporary input") {
    ScopedTestPath output_path("rubigi_graphviz_write_failure.svg");

    const std::string output = rubigi::test::capture_stdout([&] {
        signal(SIGXFSZ, SIG_IGN);
        const rlimit no_regular_file_bytes = {0, 0};
        DOCTEST_REQUIRE(setrlimit(RLIMIT_FSIZE, &no_regular_file_bytes) == 0);
        (void)rubigi::GVGraph{}.dumpSVG(output_path.path());
    });

    DOCTEST_CHECK(output.find("Could not write temporary Graphviz input") !=
                  std::string::npos);
}

DOCTEST_TEST_CASE("dumpSVG diagnoses a Graphviz command failure") {
    ScopedTestPath root("rubigi_graphviz_command_failure");
    const fs::path fake_bin = root.path() / "bin";
    fs::create_directories(fake_bin);
    writeExecutable(fake_bin / "dot", "#!/bin/sh\nexit 23\n");

    const std::string output = rubigi::test::capture_stdout([&] {
        DOCTEST_REQUIRE(setenv("PATH", fake_bin.c_str(), 1) == 0);
        (void)rubigi::GVGraph{}.dumpSVG(root.path() / "output.svg");
    });

    DOCTEST_CHECK(output.find("graphviz command failed") != std::string::npos);
}

DOCTEST_TEST_CASE("CUDA conversion diagnoses an unavailable nvcc") {
    ScopedTestPath empty_path("rubigi_missing_nvcc");
    fs::create_directories(empty_path.path());

    const std::string output = rubigi::test::capture_stdout([&] {
        DOCTEST_REQUIRE(setenv("PATH", empty_path.path().c_str(), 1) == 0);
        (void)rubigi::ptx::ptxFromCUDA("unused.cu");
    });

    DOCTEST_CHECK(output.find("nvcc --version failed") != std::string::npos);
}

DOCTEST_TEST_CASE("CUDA conversion diagnoses a compilation failure") {
    ScopedTestPath fake_bin("rubigi_nvcc_compile_failure");
    fs::create_directories(fake_bin.path());
    writeExecutable(fake_bin.path() / "nvcc",
                    "#!/bin/sh\n"
                    "if [ \"$1\" = \"--version\" ]; then exit 0; fi\n"
                    "exit 23\n");

    const std::string output = rubigi::test::capture_stdout([&] {
        DOCTEST_REQUIRE(setenv("PATH", fake_bin.path().c_str(), 1) == 0);
        (void)rubigi::ptx::ptxFromCUDA("unused.cu");
    });

    DOCTEST_CHECK(output.find("nvcc failed to compile the CUDA input.") !=
                  std::string::npos);
}

DOCTEST_TEST_CASE("integerLiteralFits accepts unsigned and signed values") {
    using rubigi::integerLiteralFits;
    DOCTEST_CHECK(integerLiteralFits("0", 10, 1));
    DOCTEST_CHECK(integerLiteralFits("1", 10, 1));
    DOCTEST_CHECK(integerLiteralFits("-1", 10, 1));
    DOCTEST_CHECK(integerLiteralFits("255", 10, 8));
    DOCTEST_CHECK(integerLiteralFits("-128", 10, 8));
    DOCTEST_CHECK(integerLiteralFits("0xFFFFFFFF", 16, 32));
    DOCTEST_CHECK(integerLiteralFits("-1", 10, 32));
    DOCTEST_CHECK(integerLiteralFits("-2147483648", 10, 32));
}

DOCTEST_TEST_CASE("integerLiteralFits rejects values wider than the operand") {
    using rubigi::integerLiteralFits;
    DOCTEST_CHECK_FALSE(integerLiteralFits("2", 10, 1));
    DOCTEST_CHECK_FALSE(integerLiteralFits("3", 10, 1));
    DOCTEST_CHECK_FALSE(integerLiteralFits("-2", 10, 1));
    DOCTEST_CHECK_FALSE(integerLiteralFits("256", 10, 8));
    DOCTEST_CHECK_FALSE(integerLiteralFits("-129", 10, 8));
    DOCTEST_CHECK_FALSE(integerLiteralFits("0x100000000", 16, 32));
    DOCTEST_CHECK_FALSE(integerLiteralFits("-2147483649", 10, 32));
}

DOCTEST_TEST_CASE("integerLiteralFits accepts any 64-bit literal at 64 bits") {
    using rubigi::integerLiteralFits;
    DOCTEST_CHECK(integerLiteralFits("18446744073709551615", 10, 64));
    DOCTEST_CHECK(integerLiteralFits("-9223372036854775808", 10, 64));
    DOCTEST_CHECK(integerLiteralFits("1", 10, 128));
}

DOCTEST_TEST_CASE("integerLiteralFits rejects a literal overflowing 64 bits") {
    using rubigi::integerLiteralFits;
    DOCTEST_CHECK_FALSE(integerLiteralFits("18446744073709551616", 10, 32));
    DOCTEST_CHECK_FALSE(integerLiteralFits("18446744073709551616", 10, 64));
    DOCTEST_CHECK_FALSE(integerLiteralFits("18446744073709551616", 10, 128));
    DOCTEST_CHECK_FALSE(integerLiteralFits("-9223372036854775809", 10, 32));
    DOCTEST_CHECK_FALSE(integerLiteralFits("-9223372036854775809", 10, 64));
}
