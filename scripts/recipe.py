# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# HPCCM defines variables incl environment, baseimage etc...
# linter complains they are not defined. Except this linter
# error in the script
# ruff: noqa: F821

# Dependency versions:
z3_ver = '4.15.3'
cuda_ver = '12.8.1'
ubuntu_ver = '24.04'
cmake_ver = '4.1.0'
gcc_ver = '14'
clang_ver = '23'
nodejs_ver = '16'
with_z3 = True
with_ce = True

# Rubigi development container
Stage0 += baseimage(image=f'nvidia/cuda:{cuda_ver}-devel-ubuntu{ubuntu_ver}')
Stage0 += packages(ospackages=['git', 'python3', 'python3-pip', 'python-is-python3', 'graphviz',
                               'build-essential', 'ca-certificates',
                               'curl', 'gnupg2', 'make', 'software-properties-common', 'wget', 'xz-utils',
                               'cmake', 'filecheck', 'unzip',
])
# hpccm's cmake block picks the installer for its configured CPU (x86_64 by
# default), so fetch the release binary that matches the image instead.
Stage0 += shell(commands=[
    'set -ex',
    'ARCH=$(uname -m)',
    f'wget -q https://github.com/Kitware/CMake/releases/download/v{cmake_ver}/cmake-{cmake_ver}-linux-${{ARCH}}.sh',
    f'/bin/sh cmake-{cmake_ver}-linux-${{ARCH}}.sh --prefix=/usr/local --skip-license',
    f'rm cmake-{cmake_ver}-linux-${{ARCH}}.sh',
])
Stage0 += gnu(version=f'{gcc_ver}', extra_repository=True, fortran=False)
Stage0 += llvm(upstream=True, version=f'{clang_ver}', extra_tools=True, openmp=False)

if with_ce:
    # Install node
    Stage0 += shell(commands=[
        'set -ex',
        f'curl -sL https://deb.nodesource.com/setup_{nodejs_ver}.x | bash -',
    ])
    Stage0 += packages(ospackages=['nodejs'])

# Install z3 from prebuilt binaries (avoids compiling from source under QEMU)
if with_z3:
    z3_base_url = f'https://github.com/Z3Prover/z3/releases/download/z3-{z3_ver}'
    z3_x64 = f'z3-{z3_ver}-x64-glibc-2.39'
    z3_arm64 = f'z3-{z3_ver}-arm64-glibc-2.34'
    z3_cmake_dir = '/usr/local/lib/cmake/z3'
    z3_config = (
        f'set(Z3_VERSION_STRING "{z3_ver}")\\n'
        f'set(Z3_VERSION {z3_ver})\\n'
        'set(Z3_FOUND TRUE)\\n'
        'if(NOT TARGET z3::libz3)\\n'
        '  add_library(z3::libz3 SHARED IMPORTED)\\n'
        '  set_target_properties(z3::libz3 PROPERTIES\\n'
        '    IMPORTED_LOCATION /usr/local/lib/libz3.so\\n'
        '    INTERFACE_INCLUDE_DIRECTORIES /usr/local/include)\\n'
        'endif()\\n'
    )
    z3_version_config = (
        f'set(PACKAGE_VERSION "{z3_ver}")\\n'
        'if("${PACKAGE_FIND_VERSION}" VERSION_LESS_EQUAL "${PACKAGE_VERSION}")\\n'
        '  set(PACKAGE_VERSION_COMPATIBLE TRUE)\\n'
        'else()\\n'
        '  set(PACKAGE_VERSION_COMPATIBLE FALSE)\\n'
        'endif()\\n'
    )
    Stage0 += shell(commands=[
        'set -ex',
        'ARCH=$(dpkg --print-architecture)',
        f'if [ "$ARCH" = "amd64" ]; then Z3_PKG={z3_x64}; else Z3_PKG={z3_arm64}; fi',
        f'wget -q {z3_base_url}/${{Z3_PKG}}.zip',
        'unzip -q ${Z3_PKG}.zip',
        'cp ${Z3_PKG}/bin/z3 /usr/local/bin/',
        'cp ${Z3_PKG}/bin/libz3.* /usr/local/lib/',
        'cp -r ${Z3_PKG}/include/* /usr/local/include/',
        f'mkdir -p {z3_cmake_dir}',
        f'printf \'{z3_config}\' > {z3_cmake_dir}/Z3Config.cmake',
        f'printf \'{z3_version_config}\' > {z3_cmake_dir}/Z3ConfigVersion.cmake',
        'ldconfig',
        'mkdir -p /usr/local/share/doc/z3',
        'cp ${Z3_PKG}/LICENSE.txt /usr/local/share/doc/z3/',
        'rm -rf ${Z3_PKG}.zip ${Z3_PKG}',
    ])
