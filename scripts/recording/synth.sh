#!/usr/bin/env bash
# File: scripts/recording/synth.sh
# Description: Writes a synthetic recording and its truth inside the dev container (no network); its arguments pass to python -m synth.
#
#   bash scripts/recording/synth.sh                                          # list the scenarios
#   bash scripts/recording/synth.sh chat-to-article -o /data/runs/demo       # the MP4 and its truth
#   bash scripts/recording/synth.sh chat-slow -o /data/runs/demo --pages     # also each scene's whole page
#
# /data/runs is the data folder's runs/, outside the repository.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

compose build --quiet recording
compose run --rm recording python -m synth "$@"
