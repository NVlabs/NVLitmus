#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Checks the open-source release requirements: every commit in BASE..HEAD is
# signed off and adds no secrets, every file carries copyright and licence
# information, and no file names an NVIDIA host or address that is not public.
# Usage: scripts/compliance.sh BASE HEAD
set -uo pipefail
base=$1
head=$2
cd "$(git rev-parse --show-toplevel)" || exit 1
status=0

if git cat-file -e "$base^{commit}" 2>/dev/null; then
    range="$base..$head"
else
    range="$head^!"
fi

# Every non-merge commit has a DCO sign-off (see CONTRIBUTING.md).
bad=$(for c in $(git rev-list --no-merges "$range"); do
    git log -1 --format=%B "$c" | git interpret-trailers --parse |
        grep -q '^Signed-off-by: ' || echo "$c"
done)
echo "Checked $(git rev-list --no-merges --count "$range") commit(s) in $range for a sign-off"
if [ -n "$bad" ]; then
    echo "These commits have no Signed-off-by trailer. Sign off with git commit -s (see CONTRIBUTING.md):"
    git log --no-walk --format='  %h %s' $bad
    status=1
fi

# Every file has SPDX copyright and licence information (https://reuse.software).
if command -v reuse >/dev/null; then
    reuse lint || status=1
else
    docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/data" fsfe/reuse:6 lint || status=1
fi

# Files name only public NVIDIA hosts and addresses.
public_hosts='nvidia\.com|www\.nvidia\.com|docs\.nvidia\.com|developer\.nvidia\.com|research\.nvidia\.com'
public_addresses='nvlitmus_devs@nvidia\.com|psirt@nvidia\.com'
other=$( (git grep -h -o -I -i -E '([a-z0-9-]+\.)*nvidia\.com' |
    tr 'A-Z' 'a-z' | grep -v -x -E "$public_hosts"
    git grep -h -o -I -i -E '[a-z0-9._%+-]+@([a-z0-9-]+\.)*nvidia\.com' |
        tr 'A-Z' 'a-z' | grep -v -x -E "$public_addresses") | sort -u)
if [ -n "$other" ]; then
    echo "These NVIDIA hosts or addresses are not public:"
    for name in $other; do
        git grep -n -I -i -F -e "$name"
    done
    status=1
fi

# No commit adds a secret (https://github.com/gitleaks/gitleaks).
if command -v gitleaks >/dev/null; then
    gitleaks git --log-opts="$range" . || status=1
else
    docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/repo" \
        ghcr.io/gitleaks/gitleaks:v8.30.1 git --log-opts="$range" /repo || status=1
fi

exit $status
