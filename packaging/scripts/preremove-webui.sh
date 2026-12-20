#!/bin/sh
set -eu

case "${1:-}" in
    remove|0)
        if command -v systemctl >/dev/null 2>&1; then
            systemctl stop faf-webui.service >/dev/null 2>&1 || true
            systemctl disable faf-webui.service >/dev/null 2>&1 || true
        fi
        ;;
esac
