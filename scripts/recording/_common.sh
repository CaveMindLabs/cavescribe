# File: scripts/recording/_common.sh
# Description: Shared by the scripts of scripts/recording/: the repository, the data folder, the user ids, and the compose command.
#
# Sourced, never run. Works in Git Bash on Windows and in bash on Linux.

set -euo pipefail

# Git Bash rewrites arguments that look like Unix paths (/data/runs/...)
# into Windows paths before docker sees them; the container paths must
# pass untouched. With the rewrite off, the HOST paths must be given in the
# Windows form (C:/Users/...): `pwd -W` in Git Bash, plain `pwd` on Linux.
export MSYS_NO_PATHCONV=1

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && { pwd -W 2>/dev/null || pwd; })"

# The data folder: DATA_DIR from .env when set, else $HOME/cavescribe-data.
# Outside the repository, and never inside OneDrive, which would upload it.
DATA_DIR=""
if [ -f "$REPO/.env" ]; then
  DATA_DIR="$( { grep -E '^DATA_DIR=' "$REPO/.env" || true; } | tail -1 | cut -d= -f2- | tr -d '"'"'"' \r')"
fi
[ -n "$DATA_DIR" ] || DATA_DIR="$HOME/cavescribe-data"
if command -v cygpath >/dev/null 2>&1; then
  DATA_DIR="$(cygpath -m "$DATA_DIR")"   # C:/Users/... for Docker Desktop
fi
case "$DATA_DIR" in
  *OneDrive*) echo "error: DATA_DIR ($DATA_DIR) is inside OneDrive, which uploads it" >&2; exit 1 ;;
esac
mkdir -p "$DATA_DIR/recordings" "$DATA_DIR/runs"
export DATA_DIR

# The container runs as the host user on Linux (no root-owned files on the
# bind mounts); Docker Desktop on Windows needs no mapping.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) HOST_UID=1000; HOST_GID=1000 ;;
  *) HOST_UID="$(id -u)"; HOST_GID="$(id -g)" ;;
esac
export HOST_UID HOST_GID

compose() {
  docker compose -f "$REPO/compose.yml" --project-directory "$REPO" "$@"
}
