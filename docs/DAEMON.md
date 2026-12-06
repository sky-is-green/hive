# Hive daemon service

`hive-daemon` owns the public Studio API and a private Python sidecar. The
systemd unit in `rust/packaging/systemd/hive-daemon.service` runs it as a user
service with restart-on-failure.

## Layout assumed by the unit

```
~/.local/bin/hive-daemon
~/.local/bin/hive-encoder             # optional native encoder service
~/.local/share/hive/webui/            # harness/webui assets
~/.hive/.venv/bin/python              # Python sidecar environment
~/.hive/                              # HIVE_HOME: models, stacks, logs, state
```

Override any path in `~/.config/hive/daemon.env`:

```sh
HIVE_PYTHON=/srv/hive/.venv/bin/python
HIVE_HOME=/srv/hive/data
HARNESS_TOKEN=...          # optional; protects /v1/*
RUST_LOG=hive_daemon=debug

# Native encoder (Phase 3): the daemon starts hive-encoder serve and points
# the sidecar at it; no torch/sentence-transformers is loaded on this path.
# `hive setup` installs the model under $HIVE_HOME/models/encoder, and the
# daemon auto-detects it; these overrides are only for non-default layouts.
# HARNESS_EMBEDDING_BACKEND=rust
# HIVE_ENCODER_DIR=/srv/hive/models/encoder   # onnx/model.onnx + tokenizer.json
# HIVE_ENCODER_PORT=8172
# HIVE_ENCODER_BIN=/srv/hive/bin/hive-encoder
```

With an external `--sidecar-url`, the daemon does not spawn an encoder. Start
`hive-encoder serve --port 8172` yourself and set
`HARNESS_EMBEDDING_BACKEND=rust` plus `HARNESS_EMBEDDING_URL=http://127.0.0.1:8172`
in the sidecar's environment.

`HIVE_PYTHON` is authoritative. If it is set but missing or not executable,
the daemon exits at startup instead of silently choosing another interpreter.

## Install

```sh
cargo build --release --manifest-path rust/Cargo.toml -p hive-cli -p hive-daemon
install -Dm755 rust/target/release/hive-daemon ~/.local/bin/hive-daemon
install -Dm755 rust/target/release/hive-encoder ~/.local/bin/hive-encoder
install -Dm755 rust/target/release/hive ~/.local/bin/hive
mkdir -p ~/.local/share/hive
cp -r harness/webui ~/.local/share/hive/webui

mkdir -p ~/.config/systemd/user
cp rust/packaging/systemd/hive-daemon.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now hive-daemon
```

Check it:

```sh
systemctl --user status hive-daemon
curl -s http://127.0.0.1:8765/health
hive ui status
```

The console is served same-origin on the API port. Each daemon writes a
descriptor under `$HIVE_HOME/harness_state/daemons/<port>.json` (and the
primary `daemon.json`) with its PID and URLs; `hive ui status` reads them all
and reports every live daemon, including non-default ports.
`hive ui web --detach` uses `~/.hive/logs/daemon.log` and
`~/.hive/logs/daemon.pid` when running outside systemd.

## Residency and aliases (v0.3)

```
GET  /v1/residency                     live instances, pins, idle, size, aliases
POST /v1/models/{key}/pin              protect a loaded model from eviction
POST /v1/models/{key}/unpin
POST /v1/residency/evict               {target_gb, exclude, dry_run}
GET  /v1/aliases
POST /v1/aliases                       {name, targets, strategy, pin}
DELETE /v1/aliases/{name}
GET  /v1/aliases/{name}/resolve
```

Eviction selects least-recently-used, unpinned instances with no active
requests; applied-stack tiers and pinned models are excluded.  The curated
OpenAI route (`/v1/openai/chat/completions`) resolves an alias or concrete
loaded key to that instance directly, and brackets the request so eviction
cannot select it mid-flight.  A load that hits an OOM estimate evicts idle
models for the incoming size and retries once.

## OpenAI clients

Point an OpenAI client at `http://127.0.0.1:8765/v1`; the model list and
`chat/completions` are served by the loaded engine with Splinter context. If
`HARNESS_TOKEN` is set, use `Authorization: Bearer <token>` (the legacy
`x-splinter-token` header still works). The curated wire is also available at
`/v1/openai/chat/completions`.

## Operations

```sh
systemctl --user restart hive-daemon
systemctl --user stop hive-daemon
journalctl --user -u hive-daemon -f
```

On stop, the daemon drains local engines (bounded `/slots` wait), terminates
the sidecar's process group, and leaves no model process behind. A crashed
sidecar is restarted with 1s→30s backoff.
