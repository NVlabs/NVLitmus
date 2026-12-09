// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "common.h"

#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>

#include <cstdio>
#include <filesystem>
#include <limits>

extern char** environ;

namespace rubigi {

void dumpWarnings() {
    for (const std::string& s : warnings_) {
        cerr() << s;
    }
}

std::optional<std::string> readFile(const std::string& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        return std::nullopt;
    }

    std::string contents;
    char buffer[8192];
    while (input) {
        input.read(buffer, sizeof(buffer));
        contents.append(buffer, static_cast<size_t>(input.gcount()));
    }
    if (!input.eof()) {
        return std::nullopt;
    }
    return contents;
}

std::vector<std::string> loadCudaCodeFromFile(std::string filename) {
    // assumes line number is in range and that the file exists
    std::ifstream file(filename);
    ASSERT_MSG(file.is_open(), "Error: Could not open file: " + filename);

    std::string line;
    std::vector<std::string> cuda_code;

    while (std::getline(file, line)) {
        cuda_code.push_back(line);
    }

    file.close();
    return cuda_code;
}

std::string getCudaCodeAtLine(int cuda_line) {
    int code_size = static_cast<int>(cuda_code_.size());
    ASSERT_MSG(cuda_line < code_size,
               "Line of code " + std::to_string(cuda_line) +
                   " exceeds size of CUDA file (" + std::to_string(code_size) +
                   " lines)");
    return cuda_code_[cuda_line];
}

std::string trim(std::string code) {
    // return empty if the input string is all whitespace or empty
    const size_t first = code.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos) {
        return "";
    }
    const size_t last = code.find_last_not_of(" \t\n\r\f\v");
    return code.substr(first, last - first + 1);
}

std::string toShortString(z3::expr e) {
    std::string s;
    if ((e.is_numeral() && e.get_sort().bv_size() > 64) && hex_) {
        // attempt to truncate huge numbers
        // padded with lots of zeros that otherwise make graphs massive
        try {
            std::stringstream ss;
            ss << "#x..." << std::hex << std::uppercase
               << e.simplify().get_numeral_uint64();
            s = ss.str();
        } catch (const z3::exception& z3_e) {
            s = e.simplify().to_string();
        }
    } else if (!hex_ && e.is_numeral()) {
        // assumes all addrs are positive numbers
        try {
            uint64_t v = e.simplify().get_numeral_uint64();
            s = std::to_string(v);
        } catch (const z3::exception& z3_e) {
            s = e.simplify().to_string();
            if (s.size() > 2) {
                // trim hex vals > 128 bits
                size_t i = s.find_first_not_of('0', 2);
                s = "0x" + s.substr(i);
            }
        }
    } else {
        s = e.simplify().to_string();
    }
    if (s.find('\n') == std::string::npos) {
        return s;
    } else {
        return "<expr>";
    }
    return s;
}

std::string toOneLineString(z3::expr e) {
    std::string s = e.simplify().to_string();
    std::string r;
    for (auto c : s) {
        if (c == '\n') {
            r.push_back(' ');
        } else if (c == ' ' && (r.empty() || r.back() == ' ')) {
            // skip
        } else {
            r.push_back(c);
        }
    }
    return r;
}

std::string toSignedOrString(z3::expr e) {
    int64_t n;
    // Fold to a literal first so e.g. a bitfield extract prints as a decimal.
    e = e.simplify();
    if ((e < 0).simplify().is_true() && (-e).simplify().is_numeral_i64(n)) {
        return "-" + std::to_string(n);
    } else if (e.is_numeral_i64(n)) {
        return std::to_string(n);
    } else {
        return toShortString(e);
    }
}

std::string snippet(std::string s, unsigned pos) {
    auto pre = s.rfind('\n', pos);
    if (pre == std::string::npos) {
        pre = 0;
    }
    auto post = s.find('\n', pos);
    if (post == std::string::npos) {
        post = s.size();
    }

    std::string r = s.substr(pre, post - pre);
    for (unsigned i = 0; i < r.size(); i++) {
        if (r[i] == '\t') {
            r[i] = ' ';
        }
    }

    r += '\n';
    for (unsigned i = pre; i + 1 < pos; i++) {
        r += ' ';
    }
    r += "^\n";

    return r;
}

std::ofstream outfile_;
int verbose_ = 0;
bool color_ = true;
bool dump_init_ = false;
bool dump_state_ = false;
bool dump_parser_ = false;
bool dump_analysis_ = false;
bool dump_checks_ = false;
bool hex_ = false;
std::set<std::string> warnings_;
std::string output_path_;
bool exhaustive_ = false;
bool quiet_ = false;
bool simpleptx_ = false;
bool succinct_ = false;
bool json_ = false;
bool cuda_ = true;  // default input is CU files
bool ptx_ = false;
bool experimental_ = false;
std::vector<std::string> cuda_code_;
std::ostream* active_stream = nullptr;

void setup_out() {
    if (quiet_) {
        static NullBuffer null_buf;
        static std::ostream cnull(&null_buf);
        active_stream = &cnull;
    } else {
        active_stream = outfile_.is_open() ? &outfile_ : &std::cout;
    }
}

std::ostream& out() {
    return *active_stream;
}

void mkdir_if_no_exist(const char* path) {
    std::error_code ec;
    std::string path_string(path);
    if (std::filesystem::exists(path_string, ec)) {
        // Path exists, we should check it is a directory.
        if (!std::filesystem::is_directory(path_string, ec)) {
            WARNING("path " + path_string + " exists, but is not a directory");
        }
        return;
    }
    // Path does not exist, try to make it (and any missing parents).
    if (!std::filesystem::create_directories(path_string, ec) && ec) {
        WARNING("Could not create " + path_string + ": " + quote(ec.message()));
    }
}

const std::string& tempPath() {
    static const char* c = getenv("TMPDIR");
    static const std::string s = c ? c : "/tmp";
    mkdir_if_no_exist(s.c_str());
    return s;
}

const std::string& outputPath() {
    static const char* c = getenv("NVLITMUS_OUTPUT_PATH");
    static std::string s = c ? c : tempPath() + std::string("/rubigi");
    mkdir_if_no_exist(s.c_str());
    return s;
}

std::string ANSI_COLOR_YELLOW = "\033[33m";
std::string ANSI_RED_BOLD = "\033[1;31m";
std::string ANSI_COLOR_RESET = "\033[0m";
std::string ANSI_COLOR_GREEN = "\033[32m";

std::string BOLD(const std::string& x) {
    if (rubigi::color_) {
        return "\033[1m" + x + "\033[0m";
    } else {
        return x;
    }
}

void WARNING(const std::string& x) {
    if (rubigi::color_) {
        warnings_.insert((rubigi::ANSI_COLOR_YELLOW +
                          "[WARNING]: " + rubigi::ANSI_COLOR_RESET + x + "\n"));
    } else {
        warnings_.insert("[WARNING]: " + x + "\n");
    }
}

std::string FAIL(const std::string& x) {
    if (rubigi::color_) {
        return rubigi::ANSI_RED_BOLD + "[FAIL]: " + rubigi::ANSI_COLOR_RESET +
               x + "\n";
    }
    return "[FAIL]: " + x + "\n";
}

std::string FAIL_HTML(const std::string& x) {
    return "<p> <span style=\"color:red;\">[FAIL]:</span> " + x + "</p>\n";
}

std::string quote(const std::string& x) {
    return "'" + x + "'";
}

std::string jsonEscape(const std::string& x) {
    std::string out;
    out.reserve(x.size() + 8);
    for (unsigned char c : x) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
        }
    }
    return out;
}

std::string PASS(const std::string& x) {
    if (rubigi::color_) {
        return rubigi::ANSI_COLOR_GREEN +
               "[PASS]: " + rubigi::ANSI_COLOR_RESET + x + "\n";
    }
    return "[PASS]: " + x + "\n";
}

std::string PASS_HTML(const std::string& x) {
    return "<p> <span style=\"color:green;\">[PASS]:</span> " + x + "</p>\n";
}

std::string tempFile(std::string ext, std::string purpose) {
    std::string file_path;
    if (ext.empty()) {
        file_path = tempPath() + std::string("/rubigi_XXXXXX");
    } else {
        if (outputPath().empty()) {
            out() << "No graph filename provided; set NVLITMUS_OUTPUT_PATH\n";
            return "";
        }
        file_path = outputPath() + "/nvlitmus_XXXXXX." + ext;
    }

    const std::optional<std::string> created =
        createTemporaryFile(file_path, ext.empty() ? 0 : ext.size() + 1);
    ASSERT_MSG(created.has_value(),
               "Could not create tmpfile at: " + std::string(file_path));
    file_path = *created;

    if (verbose_ > 1) {
        out() << purpose << ": " << file_path << "\n";
    }

    return file_path;
}

std::optional<std::string> createTemporaryFile(std::string path_template,
                                               size_t suffix_length) {
    if (suffix_length > path_template.size() ||
        suffix_length > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return std::nullopt;
    }

    const int descriptor =
        mkstemps(path_template.data(), static_cast<int>(suffix_length));
    if (descriptor < 0) {
        return std::nullopt;
    }
    if (close(descriptor) != 0) {
        const int close_error = errno;
        std::remove(path_template.c_str());
        errno = close_error;
        return std::nullopt;
    }
    return path_template;
}

int runCommand(const std::vector<std::string>& arguments, bool suppress_output,
               std::string* captured_stdout) {
    if (arguments.empty() || (suppress_output && captured_stdout != nullptr)) {
        errno = EINVAL;
        return -1;
    }
    if (captured_stdout != nullptr) {
        captured_stdout->clear();
    }

    std::vector<char*> argv;
    argv.reserve(arguments.size() + 1);
    for (const std::string& argument : arguments) {
        argv.push_back(const_cast<char*>(argument.c_str()));
    }
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    const int init_error = posix_spawn_file_actions_init(&actions);
    if (init_error != 0) {
        errno = init_error;
        return -1;
    }

    int output_pipe[2] = {-1, -1};
    if (captured_stdout != nullptr && pipe(output_pipe) != 0) {
        const int pipe_error = errno;
        posix_spawn_file_actions_destroy(&actions);
        errno = pipe_error;
        return -1;
    }

    int action_error = 0;
    if (captured_stdout != nullptr) {
        action_error =
            posix_spawn_file_actions_addclose(&actions, output_pipe[0]);
        if (action_error == 0) {
            action_error = posix_spawn_file_actions_adddup2(
                &actions, output_pipe[1], STDOUT_FILENO);
        }
        if (action_error == 0 && output_pipe[1] != STDOUT_FILENO) {
            action_error =
                posix_spawn_file_actions_addclose(&actions, output_pipe[1]);
        }
    } else if (suppress_output) {
        action_error = posix_spawn_file_actions_addopen(
            &actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
        if (action_error == 0) {
            action_error = posix_spawn_file_actions_addopen(
                &actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
        }
    }
    if (action_error != 0) {
        posix_spawn_file_actions_destroy(&actions);
        if (output_pipe[0] >= 0) {
            close(output_pipe[0]);
            close(output_pipe[1]);
        }
        errno = action_error;
        return -1;
    }

    pid_t child = -1;
    const int spawn_error = posix_spawnp(&child, argv.front(), &actions,
                                         nullptr, argv.data(), ::environ);
    posix_spawn_file_actions_destroy(&actions);
    if (captured_stdout != nullptr) {
        close(output_pipe[1]);
    }
    if (spawn_error != 0) {
        if (output_pipe[0] >= 0) {
            close(output_pipe[0]);
        }
        errno = spawn_error;
        if (!suppress_output) {
            std::cerr << arguments.front() << ": " << strerror(spawn_error)
                      << "\n";
            errno = spawn_error;
        }
        return spawn_error == ENOENT ? 127 : 126;
    }

    if (captured_stdout != nullptr) {
        char buffer[4096];
        while (true) {
            const ssize_t count = read(output_pipe[0], buffer, sizeof(buffer));
            if (count > 0) {
                captured_stdout->append(buffer, static_cast<size_t>(count));
                continue;
            }
            if (count == 0) {
                break;
            }
            if (errno != EINTR) {
                const int read_error = errno;
                close(output_pipe[0]);
                while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
                }
                errno = read_error;
                return -1;
            }
        }
        close(output_pipe[0]);
    }

    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) {
            return -1;
        }
    }
    errno = 0;

    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return -1;
}

}  // namespace rubigi
