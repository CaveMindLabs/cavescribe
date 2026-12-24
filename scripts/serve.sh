#!/usr/bin/env bash
# File: scripts/serve.sh
# Description: Starts the front (port 8360) and the reader beside it, the reader on the processor by default;
# or, with --public, puts the reader online for a front on a server (deploy/README.md), through its tunnel.
#
#   bash scripts/serve.sh                          # http://127.0.0.1:8360, the reader on the processor
#   bash scripts/serve.sh --gpu                    # the reader on an NVIDIA graphics card
#   bash scripts/serve.sh --front-only             # the front alone: the reader "not connected"
#   bash scripts/serve.sh --public [--gpu]         # the model online for the server's page (deploy/secrets.env)
#   CAVESCRIBE_BIND=0.0.0.0 bash scripts/serve.sh  # reachable from a phone on the same network
#   bash scripts/serve.sh --stop                   # everything off
#
# Once before the first start, the model: bash scripts/lab.sh --cpu python -m cavescribe.fetch

source "$(dirname "${BASH_SOURCE[0]}")/recording/_common.sh"

with_tunnel() {
  docker compose -f "$REPO/compose.yml" -f "$REPO/deploy/reader-tunnel.yml" --project-directory "$REPO" "$@"
}

reader=reader front=front public=""
for arg in "$@"; do
  case "$arg" in
    --gpu) reader=reader-gpu ;;
    --front-only) reader="" ;;
    --public) public=1 front="" ;;
    --stop)  # the tunnel's token is not needed to stop it, only to read its file
      READER_TUNNEL_TOKEN="${READER_TUNNEL_TOKEN:-unused}" with_tunnel rm -sf front reader reader-gpu reader-tunnel
      echo "stopped"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

if [ -n "$public" ]; then
  [ -f "$REPO/deploy/secrets.env" ] || { echo "deploy/secrets.env is missing (deploy/README.md)" >&2; exit 1; }
  # The page's name, the reader's key and its tunnel's token, from the deployment's file (never printed).
  while IFS='=' read -r name value; do export "$name=$value"; done \
    < <(grep -E '^(FRONT_HOST|READER_KEY|READER_TUNNEL_TOKEN)=' "$REPO/deploy/secrets.env" | tr -d '\r')
fi

compose build --quiet lab-cpu ${front:+front}
compose stop reader reader-gpu >/dev/null 2>&1 || true
if [ -n "$reader" ]; then
  compose up -d "$reader"
fi

if [ -n "$public" ]; then
  with_tunnel up -d reader-tunnel
  url="https://${FRONT_HOST:?FRONT_HOST is empty in deploy/secrets.env}"
else
  compose up -d front
  url="http://127.0.0.1:${CAVESCRIBE_PORT:-8360}"
fi
ready='"reader":"online"'            # the model takes up to a minute to load
[ -n "$reader" ] || ready='"reader"'  # the front alone: its first answer is enough
for i in $(seq 1 150); do
  if curl -s "$url/status" | grep -q "$ready"; then break; fi
  sleep 2
done
curl -s "$url/status" || { echo "no answer from $url" >&2; exit 1; }
echo
if [ -n "$public" ]; then
  echo "the model is online for $url; to take it offline again: bash scripts/serve.sh --stop"
else
  echo "open $url"
fi
