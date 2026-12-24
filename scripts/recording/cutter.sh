#!/usr/bin/env bash
# File: scripts/recording/cutter.sh
# Description: Runs the cutter command line inside the dev container (no network); its arguments pass through.
#
#   bash scripts/recording/cutter.sh cut /data/recordings/chat.mp4 -o /data/runs/chat
#   bash scripts/recording/cutter.sh synth chat-slow -o /data/runs/synth-chat-slow
#
# /data/recordings is the data folder's recordings/ (read-only), /data/runs
# its runs/.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

compose build --quiet recording
set +e
compose run --rm recording python -m cutter "$@"
code=$?
set -e
echo "CUTTER_EXIT=$code"
exit "$code"
