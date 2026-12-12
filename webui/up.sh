#!/usr/bin/env bash
# Create the engine container and start the web UI container with rootless Podman. Safe to re-run to upgrade:
# a running engine is left alone unless --recreate-engine is given.
#
#   webui/up.sh [--recreate-engine]
#   MODELS_DIR=/data/models PROFILES_DIR=~/faf-profiles webui/up.sh
set -euo pipefail

die() { echo "up.sh: $*" >&2; exit 1; }

recreate=0
case "${1:-}" in
    "") ;;
    --recreate-engine) recreate=1 ;;
    *) die "usage: up.sh [--recreate-engine]" ;;
esac

MODELS_DIR=${MODELS_DIR:-/models}
PROFILES_DIR=${PROFILES_DIR:-$HOME/.config/fastasfuck/profiles}
root=$(cd "$(dirname "$0")/.." && pwd)
socket=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/podman/podman.sock

command -v podman >/dev/null || die "podman is not installed"
[ -S "$socket" ] || die "no Podman API socket at $socket; enable it with: systemctl --user enable --now podman.socket"
[ -d "$MODELS_DIR" ] || die "MODELS_DIR=$MODELS_DIR is not a directory"
mkdir -p "$PROFILES_DIR"
MODELS_DIR=$(cd "$MODELS_DIR" && pwd)
PROFILES_DIR=$(cd "$PROFILES_DIR" && pwd)

podman image exists fastasfuck:latest || "$root/deploy/container/build-image.sh" "$root" latest
podman build -t fastasfuck-webui:latest -f "$root/webui/Containerfile" "$root"

# A stopped engine container is recreated to pick up a new image or new directories (its old log goes with it).
create=1
if podman container exists fastasfuck; then
    running=$(podman inspect -f '{{.State.Running}}' fastasfuck)
    if [ "$running" = true ] && [ "$recreate" = 0 ]; then
        echo "up.sh: the engine is running; its container is left as it is (--recreate-engine replaces it)"
        create=0
    else
        if [ "$running" = true ]; then podman stop -t 90 fastasfuck >/dev/null; fi
        podman rm fastasfuck >/dev/null
    fi
fi
if [ "$create" = 1 ]; then
    # Not started here: the web UI writes .active.conf and starts it.
    podman create --name fastasfuck \
        --network host \
        --restart no \
        --stop-timeout 90 \
        --device /dev/kfd --device /dev/dri \
        --group-add keep-groups \
        --security-opt seccomp=unconfined \
        --workdir /opt/fastasfuck \
        -v "$MODELS_DIR:/models:rw" \
        -v "$PROFILES_DIR:/profiles:ro" \
        fastasfuck:latest --config /profiles/.active.conf >/dev/null
fi

podman rm --force --ignore fastasfuck-webui >/dev/null
# --uts host: so that http://<this machine's name>:5380 passes the web UI's Host check.
podman run -d --name fastasfuck-webui \
    --network host \
    --uts host \
    --security-opt label=disable \
    -v "$socket:/run/podman.sock" \
    -v "$PROFILES_DIR:/profiles:rw" \
    -v "$MODELS_DIR:/models:ro" \
    fastasfuck-webui:latest >/dev/null

echo "up.sh: web UI on http://$(uname -n):5380/ (no password); profiles in $PROFILES_DIR"
echo "up.sh: logs: podman logs -f fastasfuck-webui"
