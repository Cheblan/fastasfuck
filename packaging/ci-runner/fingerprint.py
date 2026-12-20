#!/usr/bin/env python3
"""Compute toolchain fingerprint and check existence/freshness of :base and :builder."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

ARCH_PACKAGES = {
    "glibc": "core",
    "gcc-libs": "core",
    "rocm-llvm": "extra",
    "hip-runtime-amd": "extra",
    "hsa-rocr": "extra",
    "comgr": "extra",
    "rocm-device-libs": "extra",
    "go": "extra",
    "nodejs": "extra",
    "cmake": "extra",
    "ninja": "extra",
    "ccache": "extra",
    "patchelf": "extra",
}

GITHUB_REPOS = [
    "actions/runner",
    "goreleaser/nfpm",
]

REPO_FILES = [
    "packaging/ci-runner/Containerfile",
    "webui/go.mod",
    "webui/go.sum",
    "webui/frontend/package-lock.json",
]


def fetch_json(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "faf-ci-fingerprint"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file_or_absent(path):
    if not os.path.exists(path):
        return "absent"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_remote_tag(image, tag, actor, token):
    import shutil
    if shutil.which("skopeo"):
        cmd = ["skopeo", "inspect", "--config"]
        if actor and token:
            cmd.append(f"--creds={actor}:{token}")
        cmd.append(f"docker://{image}:{tag}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return False, ""
        try:
            cfg = json.loads(res.stdout)
            h = cfg.get("config", {}).get("Labels", {}).get("io.faf.toolchain_hash", "")
            return True, h
        except Exception:
            return True, ""

    # Pure-stdlib OCI v2 fallback when skopeo is not installed.
    if not image.startswith("ghcr.io/"):
        return False, ""
    repo = image[len("ghcr.io/"):].lower()
    try:
        tok_headers = {"User-Agent": "faf-ci-fingerprint"}
        if actor and token:
            import base64
            cred = base64.b64encode(f"{actor}:{token}".encode("utf-8")).decode("ascii")
            tok_headers["Authorization"] = f"Basic {cred}"
        tok_data = fetch_json(
            f"https://ghcr.io/token?service=ghcr.io&scope=repository:{repo}:pull",
            headers=tok_headers,
        )
        bearer = tok_data.get("token", "")
        headers = {
            "Authorization": f"Bearer {bearer}",
            "Accept": ",".join([
                "application/vnd.oci.image.index.v1+json",
                "application/vnd.docker.distribution.manifest.list.v2+json",
                "application/vnd.oci.image.manifest.v1+json",
                "application/vnd.docker.distribution.manifest.v2+json",
            ]),
        }
        req = urllib.request.Request(f"https://ghcr.io/v2/{repo}/manifests/{tag}", headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        if "manifests" in manifest and manifest["manifests"]:
            amd64 = [
                m for m in manifest["manifests"]
                if m.get("platform", {}).get("architecture") == "amd64"
                and m.get("platform", {}).get("os") == "linux"
            ]
            target_digest = (amd64[0] if amd64 else manifest["manifests"][0])["digest"]
            req2 = urllib.request.Request(f"https://ghcr.io/v2/{repo}/manifests/{target_digest}", headers=headers)
            with urllib.request.urlopen(req2, timeout=10) as resp2:
                manifest = json.loads(resp2.read().decode("utf-8"))
        cfg_digest = manifest.get("config", {}).get("digest", "")
        if not cfg_digest:
            return True, ""
        cfg_req = urllib.request.Request(
            f"https://ghcr.io/v2/{repo}/blobs/{cfg_digest}",
            headers={"Authorization": f"Bearer {bearer}"},
        )
        with urllib.request.urlopen(cfg_req, timeout=10) as resp:
            cfg = json.loads(resp.read().decode("utf-8"))
        h = cfg.get("config", {}).get("Labels", {}).get("io.faf.toolchain_hash", "")
        return True, h
    except Exception:
        return False, ""


def main():
    parser = argparse.ArgumentParser(description="Compute Arch + GitHub + repo toolchain fingerprint.")
    parser.add_argument("--repo-root", default=".", help="Path to repository root")
    parser.add_argument("--image", default="ghcr.io/cheblan/faf-ci-runner", help="OCI image name without tag")
    parser.add_argument("--skip-registry", action="store_true", help="Skip skopeo registry inspection")
    parser.add_argument("--hash-only", action="store_true", help="Print only the 64-char sha256 hash")
    parser.add_argument("--github-output", default="", help="Optional path to append GitHub Actions outputs")
    args = parser.parse_args()

    arch_versions = {}
    for pkg, repo in sorted(ARCH_PACKAGES.items()):
        data = fetch_json(f"https://archlinux.org/packages/{repo}/x86_64/{pkg}/json/")
        arch_versions[pkg] = f"{data['pkgver']}-{data['pkgrel']}"

    gh_headers = {"User-Agent": "faf-ci-fingerprint", "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        gh_headers["Authorization"] = f"Bearer {token}"

    github_releases = {}
    for repo in sorted(GITHUB_REPOS):
        data = fetch_json(f"https://api.github.com/repos/{repo}/releases/latest", headers=gh_headers)
        github_releases[repo] = data["tag_name"].lstrip("v")

    file_hashes = {}
    for rel in sorted(REPO_FILES):
        file_hashes[rel] = sha256_file_or_absent(os.path.join(args.repo_root, rel))

    payload = {
        "arch_packages": arch_versions,
        "github_releases": github_releases,
        "repo_files": file_hashes,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    toolchain_hash = hashlib.sha256(canonical).hexdigest()

    base_exists = False
    builder_exists = False
    base_hash = ""
    builder_hash = ""
    if not args.skip_registry:
        actor = os.environ.get("GITHUB_ACTOR", "").strip()
        base_exists, base_hash = inspect_remote_tag(args.image, "base", actor, token)
        builder_exists, builder_hash = inspect_remote_tag(args.image, "builder", actor, token)

    missing = not (base_exists and builder_exists)
    outdated = (base_exists and base_hash != toolchain_hash) or (builder_exists and builder_hash != toolchain_hash)
    needs_build = missing or outdated

    result = {
        "toolchain_hash": toolchain_hash,
        "nfpm_version": github_releases["goreleaser/nfpm"],
        "runner_version": github_releases["actions/runner"],
        "base_exists": base_exists,
        "base_hash": base_hash,
        "builder_exists": builder_exists,
        "builder_hash": builder_hash,
        "missing": missing,
        "outdated": outdated,
        "needs_build": needs_build,
        "arch_packages": arch_versions,
        "github_releases": github_releases,
        "repo_files": file_hashes,
    }

    if args.github_output:
        b = lambda v: "true" if v else "false"
        with open(args.github_output, "a", encoding="utf-8") as f:
            f.write(f"toolchain_hash={toolchain_hash}\n")
            f.write(f"nfpm_version={github_releases['goreleaser/nfpm']}\n")
            f.write(f"runner_version={github_releases['actions/runner']}\n")
            f.write(f"base_exists={b(base_exists)}\n")
            f.write(f"builder_exists={b(builder_exists)}\n")
            f.write(f"missing={b(missing)}\n")
            f.write(f"outdated={b(outdated)}\n")
            f.write(f"needs_build={b(needs_build)}\n")

    if args.hash_only:
        print(toolchain_hash)
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
