// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <errno.h>
#include <unistd.h>
#include <z3++.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace rubigi {

extern void dumpWarnings();

// Detect the base for an integer literal token (PTX ISA 9.4, "Integer
// Constants"): "0x..." is hex, "0b..." binary, "0<digit>..." octal, else
// decimal. A leading '-' (unary minus) is skipped.
// Note: callers feeding this into stollOrUnsigned get -0x... handled correctly
// because strtoull/strtoll accept a leading '-' regardless of base.
inline int intLiteralBase(const std::string& s) {
    size_t i = (!s.empty() && s[0] == '-') ? 1 : 0;
    if (s.size() >= i + 2 && s[i] == '0') {
        char c = s[i + 1];
        if (c == 'x' || c == 'X') {
            return 16;
        }
        if (c == 'b' || c == 'B') {
            return 2;
        }
        if (c >= '0' && c <= '9') {
            return 8;
        }
    }
    return 10;
}

// Parses unsigned 64-bit literals; errno-based because the build is
// `-fno-rtti` and `catch (std::out_of_range&)` is unreliable across libc++.
inline int64_t stollOrUnsigned(const std::string& s, size_t* pos = nullptr,
                               int base = 10) {
    if (base == 2 && intLiteralBase(s) == 2) {  // strtoull skips 0b only in C23
        size_t i = (s[0] == '-') ? 1 : 0;
        int64_t v = stollOrUnsigned(s.substr(0, i) + s.substr(i + 2), pos, 2);
        if (pos && *pos) {
            *pos += 2;
        }
        return v;
    }
    const char* start = s.c_str();
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(start, &end, base);
    if (pos) {
        *pos = (size_t)(end - start);
    }
    if (errno == ERANGE || (end == start)) {
        errno = 0;
        long long sv = std::strtoll(start, &end, base);
        if (pos) {
            *pos = (size_t)(end - start);
        }
        return (int64_t)sv;
    }
    return (int64_t)v;
}

// Whether the integer literal s fits in `bits` bits, either as an unsigned
// value or as a two's-complement signed one (so both -1 and 0xFFFFFFFF fit in
// 32 bits). Literals are parsed into 64 bits, so one that does not fit in 64
// bits never fits, whatever the width.
inline bool integerLiteralFits(const std::string& s, int base, unsigned bits) {
    errno = 0;
    if (!s.empty() && s[0] == '-') {
        long long v = std::strtoll(s.c_str(), nullptr, base);
        bool overflow = errno == ERANGE;
        errno = 0;
        return !overflow && (bits >= 64 || v >= -(1LL << (bits - 1)));
    }
    unsigned long long v = std::strtoull(s.c_str(), nullptr, base);
    bool overflow = errno == ERANGE;
    errno = 0;
    return !overflow && (bits >= 64 || v < (1ULL << bits));
}

std::string toShortString(z3::expr e);
std::string toOneLineString(z3::expr e);
std::string toSignedOrString(z3::expr e);
std::string snippet(std::string s, unsigned pos);

extern std::ofstream outfile_;
extern int verbose_;
extern bool color_;
extern bool dump_init_;
extern bool dump_state_;
extern bool dump_parser_;
extern bool dump_analysis_;
extern bool dump_checks_;
extern bool hex_;
extern bool exhaustive_;
extern bool quiet_;
extern bool simpleptx_;
extern bool succinct_;
extern bool json_;
extern bool ptx_;
extern bool cuda_;
extern bool experimental_;
extern std::set<std::string> warnings_;
void setup_out();
std::ostream& out();
std::ostream& cerr();
extern std::vector<std::string> cuda_code_;
/**
 * Create a temporary file and return the path.
 * If `ext` is empty, use a system temporary file.
 * If `ext` is not empty, use `outputPath()/nvlitmus_XXXXXX.ext`.
 *
 * If ext is not empty but outputPath() is empty, do nothing and return "".
 */
std::string tempFile(std::string ext = "", std::string purpose = "Tmpfile");

/**
 * Create and close a temporary file from an mkstemps-compatible template.
 * The caller owns the returned path and is responsible for removing it.
 */
std::optional<std::string> createTemporaryFile(std::string path_template,
                                               size_t suffix_length = 0);

/**
 * Return the temporary directory root: $TMPDIR, or /tmp when it is unset.
 */
const std::string& tempPath();

/**
 * Return $NVLITMUS_OUTPUT_PATH, or tempPath()/rubigi when it is unset.
 */
const std::string& outputPath();

extern void WARNING(const std::string& x);
extern std::string BOLD(const std::string& x);
extern std::string FAIL(const std::string& x);
extern std::string FAIL_HTML(const std::string& x);
extern std::string PASS(const std::string& x);
extern std::string PASS_HTML(const std::string& x);
extern std::string quote(const std::string& x);
extern std::string jsonEscape(const std::string& x);
extern std::string getCudaCodeAtLine(int cuda_line);
extern std::optional<std::string> readFile(const std::string& path);
extern std::vector<std::string> loadCudaCodeFromFile(std::string filename);
extern std::string trim(std::string code);

/**
 * Run a command directly without invoking a shell. Returns its exit status,
 * 128 plus its terminating signal, 127 (not found) or 126 when it cannot be
 * started, or -1 when process setup/wait fails.
 */
int runCommand(const std::vector<std::string>& arguments,
               bool suppress_output = false,
               std::string* captured_stdout = nullptr);

extern std::string ANSI_COLOR_YELLOW;
extern std::string ANSI_COLOR_GREEN;
extern std::string ANSI_RED_BOLD;
extern std::string ANSI_COLOR_RESET;

// Silence output
class NullBuffer : public std::streambuf {
  public:
    int overflow(int c) override {
        return c;
    }
};

inline std::ostream& cerr() {
    if (quiet_) {
        static NullBuffer null_buf;
        static std::ostream cnull(&null_buf);
        return cnull;
    } else {
        return std::cerr;
    }
}

}  // namespace rubigi

// only print the cpp line number if the debug build is enabled
// only dump IOT instruction trace in debug mode, user gets graceful exit(1)
// (for us) - users don't care about this and shouldn't need to see it.
// also the errno is != 0 if some syscall fails, we want to see this
// if it is 0 then we have called the assert but are failing due to some
// program error which is indicated by ASSERT_MSG.
#ifndef NDEBUG
#define RAISE(x)                                                               \
    do {                                                                       \
        if (rubigi::color_) {                                                  \
            std::cout << "\n"                                                  \
                      << rubigi::ANSI_RED_BOLD                                 \
                      << "[FAIL]: " << rubigi::ANSI_COLOR_RESET << x           \
                      << std::endl;                                            \
        } else {                                                               \
            std::cout << "\n[FAIL]: " << x << std::endl;                       \
        }                                                                      \
        std::cout << "Source line: " << __FILE__ ":" << __LINE__ << std::endl; \
        if (errno != 0) {                                                      \
            std::cout << "Sys error: " << strerror(errno);                     \
        }                                                                      \
        std::cout << std::endl;                                                \
        abort();                                                               \
    } while (0)
#else
#define RAISE(x)                                                     \
    do {                                                             \
        if (rubigi::color_) {                                        \
            std::cout << "\n"                                        \
                      << rubigi::ANSI_RED_BOLD                       \
                      << "[FAIL]: " << rubigi::ANSI_COLOR_RESET << x \
                      << std::endl;                                  \
        } else {                                                     \
            std::cout << "\n[FAIL]: " << x << std::endl;             \
        }                                                            \
        if (errno != 0) {                                            \
            std::cout << "Sys error: " << strerror(errno);           \
        }                                                            \
        std::cout << std::endl;                                      \
        exit(1);                                                     \
    } while (0)
#endif

// message-less asserts still exist but are largely for developer things
// in the long term I'd like to get rid of this kind of assert altogether.
#define ASSERT(x)                       \
    if (!(x)) {                         \
        RAISE("Assertion failed: " #x); \
    }

// As a rule all user-facing asserts must come with an error message
#define ASSERT_MSG(x, msg)          \
    if (!(x)) {                     \
        RAISE(std::string() + msg); \
        dumpWarnings();             \
    }

#define UNIMPLEMENTED(x) RAISE("Code path not implemented!\n" << x)

#define UNREACHABLE(x) RAISE("Reached supposedly unreachable code!\n" << x)
