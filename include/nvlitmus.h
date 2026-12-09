// SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// __permit/__unreachable mirror CUDA's __assertfail (crt/common_functions.h).

extern "C" __host__ __device__ void __permit(const char* __assertion,
                                             const char* __file,
                                             unsigned int __line,
                                             const char* __function,
                                             size_t charsize);

extern "C" __host__ __device__ void __unreachable(const char* __assertion,
                                                  const char* __file,
                                                  unsigned int __line,
                                                  const char* __function,
                                                  size_t charsize);

#define permit(e)                                                 \
    do {                                                          \
        if (e) {                                                  \
            __permit(#e, __FILE__, __LINE__, __PRETTY_FUNCTION__, \
                     sizeof(char));                               \
        }                                                         \
    } while (0)

#define assume(e)                                                      \
    do {                                                               \
        if (!(e)) {                                                    \
            __unreachable(#e, __FILE__, __LINE__, __PRETTY_FUNCTION__, \
                          sizeof(char));                               \
        }                                                              \
    } while (0)
