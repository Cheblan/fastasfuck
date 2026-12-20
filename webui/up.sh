#!/usr/bin/env bash
# Create the engine container and start the web UI container with Podman or Docker.
# Safe to re-run to upgrade: a running engine is left alone unless --recreate-engine is given.
#
#   webui/up.sh [--runtime podman|docker] [--recreate-engine]
#   MODELS_DIR=/data/models PROFILES_DIR=~/faf-profiles webui/up.sh
set -euo pipefail

die() { echo "up.sh: $*" >&2; exit 1; }

recreate=0
runtime=""
while [ $# -gt 0 ]; do
    case "$1" in
        --recreate-engine) recreate=1 ;;
        --runtime)
            [ $# -ge 2 ] || die "--runtime requires podman or docker"
            runtime=$2
            shift
            ;;
        --runtime=*) runtime=${1#*=} ;;
        -h|--help)
            echo "usage: up.sh [--runtime podman|docker] [--recreate-engine]"
            exit 0
            ;;
        *) die "usage: up.sh [--runtime podman|docker] [--recreate-engine]" ;;
    esac
    shift
done

if [ -z "$runtime" ]; then
    if command -v podman >/dev/null && ! podman --version 2>&1 | grep -qi docker; then
        runtime=podman
    elif command -v docker >/dev/null; then
        runtime=docker
    else
        die "neither podman nor docker is installed"
    fi
fi

case "$runtime" in
    podman|docker) ;;
    *) die "unsupported runtime '$runtime' (expected podman or docker)" ;;
esac

MODELS_DIR=${MODELS_DIR:-/models}
PROFILES_DIR=${PROFILES_DIR:-$HOME/.config/faf/profiles}
root=$(cd "$(dirname "$0")/.." && pwd)

[ -d "$MODELS_DIR" ] || die "MODELS_DIR=$MODELS_DIR is not a directory"
mkdir -p "$PROFILES_DIR"
MODELS_DIR=$(cd "$MODELS_DIR" && pwd)
PROFILES_DIR=$(cd "$PROFILES_DIR" && pwd)

if [ "$runtime" = podman ]; then
    socket=${PODMAN_SOCKET:-${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/podman/podman.sock}
    [ -S "$socket" ] || die "no Podman API socket at $socket; enable it with: systemctl --user enable --now podman.socket"
    cli=podman
    $cli image exists faf:latest || "$root/deploy/container/build-image.sh" "$root" latest
    $cli build -t faf-webui:latest -f "$root/webui/Containerfile" "$root"

    create=1
    if $cli container exists faf; then
        running=$($cli inspect -f '{{.State.Running}}' faf)
        if [ "$running" = true ] && [ "$recreate" = 0 ]; then
            echo "up.sh: the engine is running; its container is left as it is (--recreate-engine replaces it)"
            create=0
        else
            if [ "$running" = true ]; then $cli stop -t 90 faf >/dev/null; fi
            $cli rm faf >/dev/null
        fi
    fi
    if [ "$create" = 1 ]; then
        $cli create --name faf \
            --network host \
            --restart no \
            --stop-timeout 90 \
            --device /dev/kfd --device /dev/dri \
            --group-add keep-groups \
            --security-opt seccomp=unconfined \
            --workdir /opt/faf \
            -v "$MODELS_DIR:/models:rw" \
            -v "$PROFILES_DIR:/profiles:ro" \
            faf:latest --config /profiles/.active.conf >/dev/null
    fi

    $cli rm --force --ignore faf-webui >/dev/null
    $cli run -d --name faf-webui \
        --network host \
        --uts host \
        --security-opt label=disable \
        -v "$socket:/run/podman.sock" \
        -v "$PROFILES_DIR:/profiles:rw" \
        -v "$MODELS_DIR:/models:ro" \
        faf-webui:latest --host 0.0.0.0 --runtime podman --socket /run/podman.sock >/dev/null
else
    cli=docker
    socket=${DOCKER_SOCKET:-/var/run/docker.sock}
    if [ ! -S "$socket" ] && [ -n "${XDG_RUNTIME_DIR:-}" ] && [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
        socket=$XDG_RUNTIME_DIR/docker.sock
    fi
    [ -S "$socket" ] || die "no Docker API socket at $socket; enable Docker or set DOCKER_SOCKET"

    if ! $cli image inspect faf:latest >/dev/null 2>&1; then
        $cli build -t faf:latest -f "$root/deploy/container/Containerfile" "$root"
    fi
    $cli build -t faf-webui:latest -f "$root/webui/Containerfile" "$root"

    create=1
    if $cli container inspect faf >/dev/null 2>&1; then
        running=$($cli inspect -f '{{.State.Running}}' faf)
        if [ "$running" = true ] && [ "$recreate" = 0 ]; then
            echo "up.sh: the engine is running; its container is left as it is (--recreate-engine replaces it)"
            create=0
        else
            if [ "$running" = true ]; then $cli stop -t 90 faf >/dev/null; fi
            $cli rm faf >/dev/null
        fi
    fi
    if [ "$create" = 1 ]; then
        gpu_groups=()
        for g in video render; do
            gid=$(getent group "$g" 2>/dev/null | cut -d: -f3 || true)
            if [ -n "$gid" ]; then
                gpu_groups+=(--group-add "$gid")
            fi
        done
        $cli create --name faf \
            --network host \
            --restart no \
            --stop-timeout 90 \
            --device /dev/kfd --device /dev/dri \
            "${gpu_groups[@]}" \
            --security-opt seccomp=unconfined \
            --workdir /opt/faf \
            -v "$MODELS_DIR:/models:rw" \
            -v "$PROFILES_DIR:/profiles:ro" \
            faf:latest --config /profiles/.active.conf >/dev/null
    fi

    sock_gid=$(stat -c '%g' "$socket" 2>/dev/null || stat -f '%g' "$socket")
    $cli rm -f faf-webui >/dev/null 2>&1 || true
    $cli run -d --name faf-webui \
        --network host \
        --uts host \
        --user "$(id -u):$(id -g)" \
        --group-add "$sock_gid" \
        -v "$socket:/run/docker.sock" \
        -v "$PROFILES_DIR:/profiles:rw" \
        -v "$MODELS_DIR:/models:ro" \
        faf-webui:latest --host 0.0.0.0 --runtime docker --socket /run/docker.sock >/dev/null
fi

echo "up.sh: web UI ($runtime) on http://$(uname -n):5380/ (no password); profiles in $PROFILES_DIR"
echo "up.sh: logs: $cli logs -f faf-webui"
