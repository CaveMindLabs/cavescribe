#!/usr/bin/env bash
# File: deploy/ship.sh
# Description: Ships the front to the server named in deploy/secrets.env and starts it: the compose file and
# its .env (the front's values, never printed) into SERVER_FOLDER, then the image pulled and the two
# containers started. Nothing else on the server is touched and no port is opened there.
#
#   bash deploy/ship.sh          # ship and start (or update to the CAVESCRIBE_VERSION in secrets.env)
#   bash deploy/ship.sh --down   # stop and remove the two containers (the folder stays)
#
# The server needs Docker, and a login to GitHub's registry when the image is private.
set -euo pipefail
cd "$(dirname "$0")"
[ -f secrets.env ] || { echo "deploy/secrets.env is missing: copy deploy/secrets.env.example, then run deploy/cloudflare.py" >&2; exit 1; }
value() { { grep -E "^$1=" secrets.env || true; } | tail -1 | cut -d= -f2- | tr -d '\r'; }
SERVER="$(value SERVER)"
DIR="$(value SERVER_FOLDER)"; DIR="${DIR:-cavescribe}"
[ -n "$SERVER" ] || { echo "SERVER is empty in deploy/secrets.env" >&2; exit 1; }
SSH="${SSH:-/c/Windows/System32/OpenSSH/ssh.exe}"   # in Git Bash, Windows' own ssh: its agent holds the keys
[ -x "$SSH" ] || SSH=ssh
if [ "${1:-}" = "--down" ]; then
  "$SSH" "$SERVER" "cd $DIR && docker compose down"
  exit 0
fi
[ -n "$(value FRONT_TUNNEL_TOKEN)" ] || { echo "no tunnel yet in deploy/secrets.env: run deploy/cloudflare.py first" >&2; exit 1; }
"$SSH" "$SERVER" "mkdir -p $DIR && chmod 700 $DIR"
tr -d '\r' < server-compose.yml | "$SSH" "$SERVER" "cat > $DIR/compose.yml"
grep -E '^(FRONT_IMAGE|CAVESCRIBE_VERSION|FRONT_TUNNEL_TOKEN|READER_URL|READER_KEY|CF_ACCESS_CLIENT_ID|CF_ACCESS_CLIENT_SECRET|CONTACT|DEMO_URL|MAX_UPLOAD_MB)=' secrets.env \
  | tr -d '\r' | "$SSH" "$SERVER" "umask 077 && cat > $DIR/.env"
"$SSH" "$SERVER" "cd $DIR && docker compose config -q && docker compose pull -q && docker compose up -d && docker compose ps --format '{{.Name}}: {{.Status}}'"
