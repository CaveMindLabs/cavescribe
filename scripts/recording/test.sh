#!/usr/bin/env bash
# File: scripts/recording/test.sh
# Description: The gate: builds the dev image if needed, then runs every test inside the container; exits with pytest's code.
#
#   bash scripts/recording/test.sh                    # every test
#   bash scripts/recording/test.sh -k motion          # pytest arguments pass through
#   bash scripts/recording/test.sh --update-golden    # rewrite the golden manifests on purpose
#
# Read the result from the exit code (printed as TEST_EXIT=N), never from a
# piped tail.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

compose build --quiet recording
set +e
compose run --rm recording python -m pytest "$@"
code=$?
set -e
echo "TEST_EXIT=$code"
exit "$code"
