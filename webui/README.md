# fastasfuck web UI

Configure the engine and switch models from a browser: edit profiles (one engine `.conf` each, as a form or raw
text, validated by the engine's own option table), start / stop / switch, and see health, metric charts and logs.
It does not download weights.

## Run

On the inference box, with rootless Podman:

```sh
systemctl --user enable --now podman.socket
webui/up.sh                     # MODELS_DIR=/models  PROFILES_DIR=~/.config/fastasfuck/profiles
```

Then open `http://<box>:5380/`.

`up.sh` builds the engine image if it is absent (`deploy/container/build-image.sh`), builds the web UI image,
creates the engine container `fastasfuck` (not started) and runs `fastasfuck-webui`. Re-run it to upgrade: a running
engine is left alone. `--recreate-engine` replaces it (stopping it first), which is needed to apply a new engine
image or different directories while it runs. To rebuild the engine image, run
`deploy/container/build-image.sh . latest`, then `webui/up.sh --recreate-engine`.

Neither container comes back by itself after a reboot.

## What is where

- Profiles are `PROFILES_DIR/<name>.conf`; an empty directory is seeded from `deploy/`. Every save keeps
  `<name>.conf.bak`.
- The engine always reads `PROFILES_DIR/.active.conf`, a copy of the profile named in `.active`, made at each
  start, restart and switch. So an edit applies on the next restart, and `podman start fastasfuck` runs what ran last.
- Paths in a profile are paths inside the container: weights must be under `/models` (that is `MODELS_DIR`).
- Both containers use host networking: the engine listens on its profile's `port`, the UI reaches it on loopback.
- Chart history is the engine's `/metrics` sampled every 5 s and kept for 6 hours in memory only: it is empty after
  the web UI restarts.

## Security

**There is no password.** Anyone who can reach port 5380 can read and change the profiles (including `api-key`),
read the engine's logs, and start or stop the engine. The web UI container also holds your rootless Podman API
socket, which is equivalent to a shell as your user: a bug in the web UI is a bug with that much power. Keep the
port on a network you trust, and firewall it from everything else.

What is checked protects against web pages open in a LAN user's browser, not against people on the network: the
`Host` header must be an IP address, `localhost`, this machine's name or `*.local` (DNS rebinding); changes need
`Content-Type: application/json` and a matching `Origin` (CSRF). The container name comes only from the command
line, profile names are restricted, request bodies are limited to 1 MB.

## Develop

Go 1.27, standard library only. No GPU or Podman needed:

```sh
cd webui
go test -race ./...          # compiles cfgcheck.cpp with the local C++ compiler (or set FAF_CFGCHECK)
```

To run the UI against a fake engine (from `webui/`):

```sh
c++ -std=c++20 -I.. cfgcheck.cpp ../serve/server_config.cpp -o /tmp/cfgcheck
go test -c -o /tmp/fake-podman .
FAF_FAKE_PODMAN=/tmp/fake-podman.sock FAF_FAKE_CONFIG=/tmp/faf-profiles/.active.conf /tmp/fake-podman &
go run . --socket /tmp/fake-podman.sock --profiles /tmp/faf-profiles --checker /tmp/cfgcheck \
    --static frontend/dist --docs ../docs/CONFIGURATION.md --seed ../deploy --host 127.0.0.1
```

The fake serves `/health` and `/metrics` on the profile's port, so that port must be free. `npm run dev` in
`frontend/` proxies the API to port 5380.

`testdata/help.txt` is the expected `cfgcheck --help`; update it when the engine's options change.
