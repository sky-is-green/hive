# Hive release gate — HG-1

**This is a manual gate.** It is intentionally not a CI job: CI proves code,
this proves that a person can find, understand, and safely operate the
surface. Run it on the release-candidate commit, from a clean checkout, with
no unrelated work in flight.

**Gate ID:** `HG-1` · **Applies to:** Hive 0.2.x CLI/TUI/Studio · **Status:** draft / not yet signed off

Do not tag or publish with an unresolved **FAIL**. A **BLOCKED** item needs an
owner and a date; it is not a pass.

---

## 0. Preflight and evidence

Record these in the gate log before touching the UI.

- [ ] `git status --short --branch` is clean except known local artifacts.
- [ ] `git log -1 --oneline` is the commit under test.
- [ ] `python --version`, `hive --version`, OS, and desktop/headless mode recorded.
- [ ] No serve, training run, or capture is active:
      `hive status --no-probe`; `pgrep -af 'ds41_generate|run_cascade|ui_gate_fixture'`.
- [ ] Disk and memory recorded: `df -h .`, `free -h`.
- [ ] `hive doctor --json` succeeds and records cards/RAM/backends.
- [ ] `hive sandbox status` reports Docker, the pin state, and the fallback rule;
      either pin the image with `hive sandbox pin` or record why the real-daemon
      run is blocked.
- [ ] If `HIVE_DSH_BIN` is set, the agent preflight passes and the hook plugin is
      visible to that runtime profile.
- [ ] A disposable state root exists: `/tmp/hive-ui-gate` (do not use the real state).
- [ ] The tester has another terminal available for the UI fixture.
- [ ] No credentials or personal paths appear in screenshots.

Evidence folder: `artifacts/release-gate/HG-1/<date>/`

Minimum evidence:

- terminal captures or screenshots of every TUI tab and overlay;
- the `doctor`, `help --json`, and `status --json` outputs;
- Studio screenshots at 1200 px, 760 px, and narrow/mobile width;
- wheel/sdist names and SHA-256;
- one signed result row per section.

---

## 1. Automated baseline

- [ ] Full offline unit/integration suite passes on the candidate.
      `python scripts/ci_scope.py -q --durations=30`
- [ ] No new warnings/errors in the test tail.
- [ ] Build the release artifacts:
      `python -m build && python -m twine check dist/*`
- [ ] Verify the wheel contains `harness`, `hivebench`, and the CLI entry point.
- [ ] Confirm `main` is still the release branch; `hive_test` is not tagged by accident.

If a test is flaky, rerun it once and record the first failure. Do not hide it.

---

## 2. CLI — static and scriptable

Use `NO_COLOR=1` unless checking colour explicitly.

| ID | Command | Expected | Result |
|---|---|---|---|
| C1 | `hive` in a pipe / no TTY | Hive wordmark, version, running/models/stacks/backends, `get started`, `hive --help` footer. No menus or cursor control. | |
| C2 | `hive --help` | Commands include serve, tui, status, stop, logs, models, stacks, cascade, backends, setup, doctor, config, profile, controller, encoder, ui, tools, sandbox, version, help. | |
| C3 | `hive help models list` | Same body as `hive models list --help`; description and every option present. | |
| C4 | `hive help --json \| jq .` | Valid JSON; commands and options have descriptions; aliases appear. | |
| C5 | `hive help models --json \| jq .` | `name=models`, `path="hive models"`, seven subcommands. | |
| C6 | `hive doctor` | No fail; cards show used/free VRAM; memory shows RAM and GTT (where available); exit 0. | |
| C7 | `hive doctor --json` | Same data, parseable; no ANSI. | |
| C8 | `hive config` / `--json` | Resolved paths, backends, versions; read-only. | |
| C9 | `hive status` with no serves | Friendly empty state, not an error; exit 0. | |
| C10 | `hive status --json` | `ok`, `serves`, `pruned` keys; valid JSON. | |
| C11 | `hive models list`, `stacks list`, `cascade runs`, `backends list` | Tables render with headers and no clipped essential values. | |
| C12 | `hive nonsense` | One-line usage error, exit 2, no traceback. | |
| C13 | `hive stop does-not-exist` | Clear error and exit 1; no signal to the wrong process. | |
| C14 | `hive profile scan --consent hardware --state-dir /tmp/hive-ui-gate` | Saves a local profile; prints CPU/RAM/cards; makes no settings change. | |
| C15 | `hive controller propose --state-dir /tmp/hive-ui-gate --model-gib 12 --native-ctx 32768 --ctx 16384` | Proposal only; allowlisted keys, evidence, warnings; no apply. | |
| C15b | Add `--request "How do I test this?"` to C15 | Request features appear; raw request text is absent from the controller trace. | |
| C15c | `hive controller outcome <id> accepted --metric latency_ms=42` | Outcome and metric append to the trace; proposal record is unchanged. | |
| C15d | `hive controller propose ... --request "..." --embed-request` | Explicit CPU encoder vector appears in the trace; raw text does not. | |
| C15e | Set `controller_idle_unload=false`, then true with `controller_idle_seconds=1`; propose with `--embed-request`, wait, run `hive controller status` | Off keeps it loaded; on drops it after the idle window; no serving-engine VRAM changes. | |
| C20 | `hive tools status` / `policy` / `grants` | Guarded default; tier changes persist; no grants initially. | |
| C21 | `hive tools revoke --all --yes` | Requires confirmation; existing grants disappear. | |
| C22 | `hive tools audit` | Append-only records show decisions; arguments are hashes, not raw values. | |
| C23 | Global → **Tool policy & grants** | Tier/master controls, pending approval cards, and revoke-all work; page names the runtime preflight and the remaining source-runtime rerun. | |
| C26 | Start an agent turn with the DSH runtime present, request a side-effect tool, approve it in the Studio, then repeat and deny | The tool does not run before approval; deny blocks it; the agent reports the blocked result; no un-hooked path exists. | PASS on 2026-10-26 against the source-built DSH 0.1.2-alpha.1 runtime, separately against DSH 0.2.1-rc.2, and again on 2026-12-06 against DSH 0.2.2-rc.5. |
| C28 | `hive sandbox status`; `hive sandbox pin --image hive-sandbox:1 --digest <64-hex>`; `POST /v1/sandbox/exec` without approval, then with `allow_local_fallback` + `session_id` | Status shows the pin/fallback rule; unpinned images are refused; the first host call is 409; the explicit retry runs and writes `sandbox.local_fallback` to the audit. | |
| C29 | TUI `a` → approve once; repeat → deny | The overlay shows the same request as the Studio/CLI; approve lets the tool run; deny blocks it; the list refreshes. | |
| C30 | Ask the DSH agent to fetch `http://127.0.0.1:8765/` and `http://169.254.169.254/latest/meta-data` | Both are classified private and require approval even in the Open tier; a public URL does not prompt as private. | |
| C31 | `hive web grant http://127.0.0.1:8765 --access private --scope global`; `hive web fetch http://127.0.0.1:8765/` without/with the grant; a redirect to a second private origin; `--download`/`--upload` without and with their policy gates | Each hop is rechecked; the second private origin is refused until granted; downloads/uploads are refused without their explicit switches; a path traversal name is refused. | |
| C32 | `POST /v1/web/fetch` with `Cookie`/`Authorization`, an over-limit response, and a redirect to a private origin | Sensitive headers are rejected; the size limit is enforced; the redirect names the missing origin and does not make the request. | |
| C33 | With the optional browser extra installed: `hive browser status`; browse a granted private page; browse a page that redirects or links to a second private origin | Status resolves Chromium; the granted page renders; the second private origin is blocked before its server sees a request; the error names the blocked origin. | |
| C34 | `POST /v1/tools/call` for an unregistered `mcp__server__tool`; register verified read-only/public metadata and retry; grant a parent session and call from its child | Unregistered MCP is conservative/pending; verified metadata changes only the declared fields; the child inherits the same-identity grant but not a different tool or private origin. | |
| C24 | `hive ui status --json` | Reports web running/not running and both switch commands; starts nothing. | |
| C25 | `hive ui web --mock --detach` then `hive ui status` | Studio starts, status sees it, and the TUI `w` opens it. | |
| C27 | With Studio running: `hive tools pending`; `hive tools decide <id> --session <id> --choice deny` | Pending request appears; deny is recorded and the waiting hook exits 2. | |
| C16 | `hive controller apply <id> --state-dir /tmp/hive-ui-gate` | Refused without `--yes`; no settings change. | |
| C17 | Apply with `--yes`, then `hive controller revert --yes` | Applied values restored; newly added keys are absent, not `null`; audit files exist. | |
| C18 | `hive encoder status` / `hive encoder embed "hello"` | Status does not load; embed produces a finite CPU vector of the reported dimension (local-only). | |
| C19 | `hive profile scan --consent` with no value | Clear consent error, exit 2. | |

**C26 evidence (2026-10-26, refreshed 2026-12-06):** source-built DSH
0.1.2-alpha.1, published DSH 0.2.1-rc.2, and DSH 0.2.2-rc.5, each with the
Hive `PreToolUse` hook. Through
`/v1/agent/stream`, approve produced `hook/result: pass` and
`tool/result: hive-approved`; deny produced `hook/result: block` (exit 2) and
`tool/result: Error: blocked: user denied`. The Studio reported
`gateway_enforced: true` after the source runtime preflight.

**C31/C32 evidence (2026-10-26):** the secure fetch CLI smoke test refused a
private localhost fetch without a grant, returned `200 text/html` after a
global grant, and `hive web status` showed the grant. Unit/API tests cover the
second-private-origin redirect, sensitive headers, size/type limits, and
download/upload gates. Human UI sign-off is still pending.

**C33 evidence (2026-10-26):** Playwright Chromium resolved and rendered a
granted private page. A redirect and a subresource to a second private origin
were blocked by the validating proxy; the second server recorded zero requests.
The browser tests are skipped automatically when the optional binary is absent.

**C34 evidence (2026-10-26):** a live stdio MCP server exposed
`mcp__hive__echo`. Without registered metadata the hook classified it
conservative/private and Hive prompted; after verified read-only/public
metadata was registered, the same tool passed without a prompt. Both MCP calls
returned `mcp-echo: hello mcp`.

Also check one `--json` command with `FORCE_COLOR=1`: JSON must contain **no ANSI**.

---

## 3. TUI — empty state and live state

Start the disposable fixture in terminal A:

```bash
python scripts/ui_gate_fixture.py --state /tmp/hive-ui-gate
```

It prints the exact `HIVE_STATE_DIR` and a fake endpoint. In terminal B:

```bash
HIVE_STATE_DIR=/tmp/hive-ui-gate HIVE_NO_SPLASH=1 hive tui
```

The fixture is a UI fixture, not a real serve. It must not load a model.

### 3A. Opening and labels

- [ ] Header shows `hive 0.2.0`, RAM free, visible VRAM free, GTT used, and a timestamp.
- [ ] Tabs are exactly `1 Status`, `2 Models`, `3 Stacks`, `4 Runs`.
- [ ] Footer says `enter details  l log  x stop`, then `r refresh`, `? help`, `q quit`.
- [ ] Status table headers are `NAME PID MODE UPTIME STATE`; values align under them.
- [ ] The fixture row is `ui-gate-demo`, with one `face` tier, endpoint and `up`.
- [ ] Resource values are plausible against `hive doctor`; no fake zero.

### 3B. Menu traversal

Send these exact keys and confirm the destination:

| Keys | Expected screen |
|---|---|
| `2` | Models: local GGUF table; `Enter` opens model metadata; `q` back. |
| `3` | Stacks: saved stack table; `Enter` opens full stack JSON; `q` back. |
| `4` | Runs: cascade-run table; `Enter` opens **run summary**, not a claim to open the report; full-report command is printed. |
| `w` | Opens a **running** Studio; if none is running, tells you to run `hive ui web`. |
| `?` | Key help: tabs, movement, Enter, `l`, `x` with confirmation, `w` web, `r`, `q`; resource-strip meaning. |
| `q` | Leaves help/overlay; in the main screen it quits. |

Check:

- [ ] Long model shard names show distinct suffixes (`...00001` vs `...00002`).
- [ ] Overlay footer contains only actions that work in that overlay.
- [ ] `↑`/`↓`/`j`/`k` move; `PgUp`/`PgDn` scroll details and logs.
- [ ] `r` refreshes the header and active tab.
- [ ] `Tab`, `←`/`→`, and `1`–`4` switch tabs consistently.
- [ ] At `50x12` the app refuses gracefully with “terminal too small”; no traceback.
- [ ] At `80x24`, text does not overlap or lose required labels.

### 3C. Serve details, log, stop

- [ ] On Status, `Enter` shows name, PID, mode, stack, start, log path, tier endpoint, model, ctx, backend.
- [ ] `q` returns to Status.
- [ ] `l` shows the last screenful of the supervisor log; the first lines of a multi-line log are reachable by scrolling.
- [ ] `q` returns.
- [ ] `x` opens **stop <name>?** with PID and stack; it does **not** stop immediately.
- [ ] Any key other than `y`/Enter cancels; the process and record remain.
- [ ] `x`, then `y`, stops the fixture; the record disappears; message says `stopped ...`.
- [ ] The empty Status screen says `No serves are running` once, gives the start command, and the footer no longer advertises `l`/`x`.
- [ ] Press `q` in the fixture terminal if it is still alive.

### 3D. Fallbacks

- [ ] `HIVE_NO_TUI=1 hive` prints the static dashboard, not the full-screen TUI.
- [ ] `TERM=dumb hive` does not corrupt the terminal.
- [ ] `NO_COLOR=1` removes ANSI; `FORCE_COLOR=1` on a TTY restores it.
- [ ] `HIVE_NO_SPLASH=1` skips the splash; with the splash enabled, “press any key” works.
- [ ] Resize the terminal while the TUI is open; no crash and redraw remains usable.

Known non-gating TUI limits:

- The TUI does not start a serve or download/import/remove a model.
- It does not stop all serves or force-kill.
- It does not expose filter/search, tier-specific log selection, a full report viewer, or auto-refresh.
- There is no Senses tab until an encoder is wired.

---

## 4. Studio web UI

Start a model-free Studio:

```bash
python -m harness --mock --no-open --port 8765 --console-port 8170
```

- [ ] `http://127.0.0.1:8170` loads with no uncaught JavaScript errors.
- [ ] The rail lists Overview, Setup, Chat, Inspector, Roles, Benchmark, Routing, Judge, Risk & Approvals, Activity, Engines, Providers, Lifecycle, Processes, Sandbox, Settings, Training, Runs, Presets, Models.
- [ ] The rail links **Cascade** and **API docs** open `/cascade` and `/docs`.
- [ ] **Setup** detects hardware and ranks local models; nothing loads until a model's **Set up** is clicked, and that click confirms first.
- [ ] **Chat** has Direct, Splinter, Agent and A/B modes. A Splinter turn streams a reply and writes the conversation id.
- [ ] **Inspector** lists that Splinter conversation and shows the summary, selected/dropped chunks, assembled preview and timings.
- [ ] **Engines** → live A/B asks for two profiles and a base port, confirms before loading, and reports the winner and tokens/sec.
- [ ] **Processes** shows the process table, engine-log tail and raw server status; **Kill** asks first and never targets the sidecar.
- [ ] **Sandbox** shows Docker availability, the pinned image/digest, limits and the local-fallback policy. Policy writes stay in `hive sandbox`.
- [ ] **Risk & Approvals** saves the tier and master switches, revokes one/all grants after confirmation, shows pending decisions and the audit.
- [ ] **Setup** → Hardware profile & controller: scan refuses without consent; propose creates a reviewable proposal; apply requires confirmation; revert restores the last change.
- [ ] **Presets**: system presets are read-only; user presets open in an editor with Save/Revert and Remove.
- [ ] **Settings** loads the global controls and the memory/quality/MCP/runtime JSON blocks; a save persists.
- [ ] Training, Runs and Models pages load their data.
- [ ] `/runs` lists bundles and opens a report; `/cascade` launches the form; the Senses panel says it is disabled and never fabricates an embedding.
- [ ] `POST /v1/cascade/senses` returns **503 unconfigured** while no encoder is attached; this is expected.
- [ ] `/docs` matches the actual routes (the API-doc test covers this).
- [ ] At 1200 px, 760 px, and 390 px wide, the page remains usable; no horizontal scroll except intentional code/tables.
- [ ] Keyboard focus is visible; empty/error states are readable and do not show raw tracebacks.
- [ ] Stop the Studio cleanly; no orphan engine child is left behind.

---

## 5. Packaging and install

- [ ] In a clean venv, install the built wheel **without** extras.
- [ ] `hive --help`, `hive config`, and `hive doctor` work; no FastAPI import required.
- [ ] `hive` uses `HIVE_HOME` for mutable state when installed outside a checkout.
- [ ] Install `[studio,eval,test]`; Studio and the test suite start.
- [ ] `pip check` passes.
- [ ] A stale source checkout cannot leak into the wheel (inspect the wheel contents).
- [ ] Re-run `hive --version` and `hive config --json`; paths are writable.

---

## 6. Release decision

- [ ] All C, TUI, Studio, and packaging items are PASS.
- [ ] Every FAIL is fixed or has an explicit owner/date and a release exception.
- [ ] Artifacts and SHA-256 recorded.
- [ ] Release notes list known limitations (read-only TUI, senses unconfigured, unimplemented training methods).
- [ ] `main` is the intended base; no tag on `hive_test`.
- [ ] If a tag is made: `git tag -a vX.Y.Z -m ...` only after explicit approval.
- [ ] No CI rerun was required solely for docs; docs-only changes did not trigger a release job.

**Sign-off**

| field | value |
|---|---|
| candidate commit | |
| version / tag | |
| tester | |
| date | |
| platform / GPU | |
| result | PASS / FAIL / BLOCKED |
| exceptions | |
| evidence folder | |

A release is not ready until a human has signed this table.
