# faf web UI

Configure the engine and switch models from a browser: edit profiles (one engine `.conf` each, as a form or raw
text, validated by the engine's own option table), start / stop / restart, and see health, metric charts and logs.
It does not download weights.

Supported engine runtimes (`--runtime`):
- `auto` (default): detects Podman socket, Docker socket, or user `systemd`.
- `podman`: controls the engine container through the Podman API unix socket.
- `docker`: controls the engine container through the Docker API unix socket.
- `systemd-user` / `systemd`: controls a bare-metal `faf-server.service` unit via `systemctl` and `journalctl`.

## Run with Podman (rootless)

```sh
systemctl --user enable --now podman.socket
webui/up.sh --runtime podman    # MODELS_DIR=/models  PROFILES_DIR=~/.config/faf/profiles
```

## Run with Docker

```sh
sudo systemctl enable --now docker
webui/up.sh --runtime docker    # MODELS_DIR=/models  PROFILES_DIR=~/.config/faf/profiles
```

In Docker mode, `up.sh` passes the host `video`/`render` GIDs to the engine container and runs `faf-webui`
under your UID plus the Docker socket's GID so profile files stay owned by your user.

## Run natively with systemd (no containers)

Build the static Go binary, `cfgcheck`, and the frontend once on the inference box:

```sh
c++ -std=c++20 -O2 -I. webui/cfgcheck.cpp serve/server_config.cpp -o webui/bin/cfgcheck
(cd webui && go build -o bin/faf-webui .)
(cd webui/frontend && npm ci && npm run build)
```

Point your `faf-server.service` unit at `~/.config/faf/profiles/.active.conf`, then install and enable
`deploy/faf-webui.service` as a user unit (or use `--runtime systemd` for a system-wide unit):

```sh
mkdir -p ~/.config/systemd/user
cp deploy/faf-webui.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now faf-webui.service
```

Then open `http://127.0.0.1:5380/` (native systemd binds `127.0.0.1` by default; tunnel over SSH or pass `--host 0.0.0.0` on a trusted LAN, whereas `Containerfile` / `up.sh` bind `0.0.0.0`).

## What is where

- Profiles are `PROFILES_DIR/<name>.conf`; an empty directory is seeded from `deploy/`. Every save keeps
  `<name>.conf.bak`.
- The engine always reads `PROFILES_DIR/.active.conf`, a copy of the profile named in `.active`, made at each
  start, restart and switch. So an edit applies on the next restart, and `podman start` / `docker start` / `systemctl start`
  runs what ran last.
- In container mode, paths in a profile are paths inside the container: weights must be under `/models` (`MODELS_DIR`).
- Chart history is the engine's `/metrics` sampled every 5 s and kept for 6 hours in memory only: it is empty after
  the web UI restarts.

## Security

**There is no password.** Anyone who can reach port 5380 can read and change the profiles (including `api-key`),
read the engine's logs, and start or stop the engine. In container mode the web UI holds the Podman/Docker API socket,
which is equivalent to host shell access for that user. Keep port 5380 on a trusted LAN and firewall it from
everything else (native runs default to `--host 127.0.0.1` for SSH tunneling; container runs via `Containerfile` / `up.sh` pass `--host 0.0.0.0`).

What is checked protects against web pages open in a LAN user's browser, not against people on the network: the
`Host` header must be an IP address, `localhost`, this machine's name or `*.local` (DNS rebinding); changes need
`Content-Type: application/json` and a matching `Origin` (CSRF). Container/unit names come only from the command
line, profile names are restricted, and request bodies are limited to 1 MB.

## Develop

Go 1.27, standard library only. No GPU or container daemon needed:

```sh
cd webui
go test -race ./...          # compiles cfgcheck.cpp with the local C++ compiler (or set FAF_CFGCHECK)
```

`testdata/help.txt` is the expected `cfgcheck --help`; update it when the engine's options change.
