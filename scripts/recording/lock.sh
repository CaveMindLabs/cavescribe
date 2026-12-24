#!/usr/bin/env bash
# File: scripts/recording/lock.sh
# Description: Regenerates recording/requirements.lock (every package, with the hashes of all its files) from recording/requirements.in, inside the pinned Python image.
#
# Needs the network (it reads PyPI), so it runs in a throwaway container of
# the base image, never in the no-network dev container. pip-tools records
# the hashes of every file of each pinned version, so the lock installs on
# both linux/amd64 and linux/arm64.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

PIP_VERSION=26.3        # PyPI, 2026-11-02 (read 2026-11-29)
PIP_TOOLS_VERSION=7.7.0 # PyPI, 2026-11-16 (read 2026-11-29)

IMAGE="$(awk '/^FROM /{print $2; exit}' "$REPO/recording/Dockerfile")"
docker run --rm \
  -v "$REPO/recording:/w" -w /w \
  -e HOME=/tmp \
  --user "$HOST_UID:$HOST_GID" \
  "$IMAGE" \
  sh -c "pip install --no-cache-dir --quiet --user pip==$PIP_VERSION pip-tools==$PIP_TOOLS_VERSION \
    && python -m piptools compile --quiet --generate-hashes --allow-unsafe --strip-extras \
       --output-file requirements.lock requirements.in"
echo "LOCK_EXIT=0: recording/requirements.lock written"
