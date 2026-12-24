#!/usr/bin/env bash
# File: scripts/lab.sh
# Description: Runs a command in the model's container, with the graphics card; with --cpu, without it.
#
#   bash scripts/lab.sh --cpu python -m unittest          # no graphics card
#   bash scripts/lab.sh python -m cavescribe.evaluate ours runs/published

source "$(dirname "${BASH_SOURCE[0]}")/recording/_common.sh"

service=lab
if [ "${1:-}" = "--cpu" ]; then service=lab-cpu; shift; fi
compose build --quiet "$service"
set +e
compose run --rm "$service" "$@"
code=$?
set -e
echo "LAB_EXIT=$code"
exit "$code"
