// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#define DOCTEST_CONFIG_NO_SHORT_MACRO_NAMES

#include <doctest/doctest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>

#ifdef __APPLE__
#include <mach-o/dyld.h>

#include <cstdint>
#endif

namespace rubigi::test {

inline std::string current_executable_path() {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        return "";
    }
    path.resize(path.find('\0'));
    return path;
#else
    return "/proc/self/exe";
#endif
}

template <typename Fn>
std::string capture_stdout(Fn&& fn) {
    std::cout.flush();
    std::cerr.flush();

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return "";
    }

    const pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        DOCTEST_FAIL("fork() failed");
    }

    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        fn();
        _exit(0);
    }

    close(pipefd[1]);

    std::string captured;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0 ||
           (n < 0 && errno == EINTR)) {
        if (n > 0) {
            captured.append(buf, static_cast<size_t>(n));
        }
    }
    close(pipefd[0]);

    int status = 0;
    if (waitpid(pid, &status, 0) != pid) {
        DOCTEST_FAIL("waitpid() failed");
    }

    return captured;
}

template <typename Fn>
std::string capture_stdout_in_fresh_process(Fn&& fn,
                                            const std::string& test_name) {
    constexpr const char* child_env =
        "RUBIGI_TEST_CAPTURE_STDOUT_FRESH_PROCESS";
    const char* child_test = std::getenv(child_env);
    if (child_test != nullptr && test_name == child_test) {
        fn();
        std::cout.flush();
        std::cerr.flush();
        std::exit(EXIT_SUCCESS);
    }

    const std::string executable = current_executable_path();
    return capture_stdout([test_name, executable] {
        if (setenv(child_env, test_name.c_str(), 1) != 0) {
            _exit(EXIT_FAILURE);
        }
        const std::string filter = "--test-case=" + test_name;
        execl(executable.c_str(), executable.c_str(), filter.c_str(),
              static_cast<char*>(nullptr));
        _exit(EXIT_FAILURE);
    });
}

template <typename Fn>
void check_stdout_contains(Fn&& fn, const std::string& expected) {
    std::string captured = capture_stdout(std::forward<Fn>(fn));
    DOCTEST_CHECK_MESSAGE(captured.find(expected) != std::string::npos,
                          "Expected substring not found in captured stdout: \n"
                              << captured);
}

}  // namespace rubigi::test
