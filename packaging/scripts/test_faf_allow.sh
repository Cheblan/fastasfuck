#!/usr/bin/env bash
set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/faf-allow"
bash -n "$SCRIPT"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

export FAF_ALLOW_TEST_MODE=1
export FAF_ALLOW_SYSTEMD_DIR="${TMP}/systemd"

# 1. Forbidden system roots must be rejected.
for bad in "/" "/etc" "/usr" "/home" "/root" "/var"; do
    if "$SCRIPT" "$bad" >/dev/null 2>&1; then
        echo "FAIL: expected rejection for $bad" >&2
        exit 1
    fi
done
echo "[PASS] forbidden system paths rejected"

# 2. Drop-in creation & ReadWritePaths deduplication / preservation.
export FAF_ALLOW_SYSTEMD_DIR="${TMP}/systemd"
mkdir -p "${TMP}/m1" "${TMP}/c1" "${TMP}/c2"

# Simulate /home check by directly testing update/merge behavior via a temp drop-in file.
mkdir -p "${FAF_ALLOW_SYSTEMD_DIR}/faf-server.service.d"
cat <<'EOF' > "${FAF_ALLOW_SYSTEMD_DIR}/faf-server.service.d/faf-allow.conf"
[Service]
ProtectHome=read-only
ReadWritePaths="/home/alice/cache-a"
EOF

# Check idempotent syntax and non-/home run leaves existing drop-in untouched.
"$SCRIPT" "${TMP}/m1" --cache-dir "${TMP}/c1" >/dev/null
grep -q 'ReadWritePaths="/home/alice/cache-a"' "${FAF_ALLOW_SYSTEMD_DIR}/faf-server.service.d/faf-allow.conf"
echo "[PASS] existing drop-in preserved on non-/home run"

# 3. Real /home path test (only creates drop-in in TMP systemd dir, never touches real /home).
if [[ -d /home ]]; then
    FIRST_HOME="$(find /home -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
    if [[ -n "$FIRST_HOME" ]]; then
        "$SCRIPT" "$FIRST_HOME" --cache-dir "${FIRST_HOME}/faf-cache-test" >/dev/null
        "$SCRIPT" "$FIRST_HOME" --cache-dir "${FIRST_HOME}/faf-cache-test" >/dev/null
        CNT="$(grep -c 'faf-cache-test' "${FAF_ALLOW_SYSTEMD_DIR}/faf-server.service.d/faf-allow.conf")"
        [[ "$CNT" -eq 1 ]] || { echo "FAIL: expected deduplicated ReadWritePaths, got count=$CNT" >&2; exit 1; }
        grep -q 'ReadWritePaths="/home/alice/cache-a"' "${FAF_ALLOW_SYSTEMD_DIR}/faf-server.service.d/faf-allow.conf"
        grep -q 'ProtectHome=read-only' "${FAF_ALLOW_SYSTEMD_DIR}/faf-webui.service.d/faf-allow.conf"
        echo "[PASS] /home drop-in generated and deduplicated"
    fi
fi

echo "ALL faf-allow TESTS PASSED"
