#!/usr/bin/env bash
# File: scripts/recording/shell.sh
# Description: Opens a bash shell inside the dev container (no network), the repository at /repo and the data folder at /data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

compose build --quiet recording
compose run --rm recording bash
