#!/usr/bin/env bash
# File: scripts/door.sh
# Description: Prepares the recording door's test (no graphics card): each single-scene synthetic chat
# recording drawn, cut into screens, and the conversation it shows written; into $DATA_DIR/runs/door/.
#
#   bash scripts/door.sh
#   bash scripts/lab.sh python -m cavescribe.door runs/published  # then, on the card: read, join, measure

source "$(dirname "${BASH_SOURCE[0]}")/recording/_common.sh"

compose build --quiet recording
for path in "$REPO"/testdata/scenarios/chat-*.json; do
  name="$(basename "$path" .json)"
  out="/data/runs/door/$name"
  compose run --rm recording python -m synth "$name" -o "$out" >/dev/null 2>&1 || { echo "$name: not drawn"; continue; }
  if compose run --rm recording python -m synth.conversation "$out/$name.truth.json" 2>/dev/null | tail -1; then
    compose run --rm recording python -m cutter cut "$out/$name.mp4" -o "$out/cut" 2>/dev/null | tail -1
  else
    echo "$name: more than one scene, left out"
  fi
done
