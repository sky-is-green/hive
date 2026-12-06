# DSH upstream review

Date: 2026-12-06. Hive is pinned to **DSH 0.2.2-rc.5** in the install docs and
release-gate evidence (raised from 0.2.1-rc.2 on 2026-12-06). Upstream now has:

| Channel | Version | Published |
|---|---|---|
| stable (`latest`) | **0.2.2-rc.5** | 2026-11-18 |
| alpha | **0.2.3-alpha.4** | 2026-12-05 |

Repo: `deepseek-ai/deepseek-harness` (`@deepseek-ai/dsh`).

## Compatibility check

A throwaway install under `/tmp` (not committed) was used to test the two
Hive integration seams:

| Check | 0.2.1-rc.2 | 0.2.2-rc.5 | 0.2.3-alpha.4 |
|---|---|---|---|
| `dsh --version` | pass | pass | pass |
| Hive `PreToolUse` hook import/activation (`preflight_runtime`) | **pass** | **pass** | **pass** |
| Hive SDK `initialize` over stdio JSON-RPC with generated patch | **pass** | **pass** | **pass** |
| Generated patch sets tier route + session root + reasoning row | **pass** | **pass** | **pass** |
| Live approve/deny tool round-trip | — | **pass** | not run |

Local Node is 26.14.0, which satisfies 0.2.3's Node 24.22.3+/26.13.1+
requirement. npm 12 blocked four install scripts (`dsh-subprocess-local`,
`koffi`, `node-pty`, `protobufjs`); the CLI, hook, and SDK seams above worked
without them, but terminal/subprocess tools need those scripts approved.

### Integration issue fixed

Hive used to pass the generated stack profile to DSH through
`DSH_CORDIS_CONFIG` (`harness/agent.py`). **DSH 0.2.1-rc.2, 0.2.2-rc.5, and
0.2.3-alpha.4 all ignore it**; it is not present in any installed package.
The DSH docs call this the removed “private direct-config carrier” and say it
has no fallback parser.

This is not a 0.2.2 change. DSH 0.2.x still uses Cordis; a profile is now a
named composition of bundles plus ordered patch files. The supported layers
are: profile bundles, profile `cordis.patch.yml`, home patch, then `--patch`
overlays. Hive’s generated routing rows must be passed as a real `--patch`
(or written into the profile), not an environment variable.

`DSH_SESSION_ROOT` has the same problem: the profile owns persistence now
(`session-persistence-jsonl` writes under `$DSH_HOME/sessions`), so Hive’s
session-root env and its `harness_state/dsh_sessions` scans can diverge from
where DSH actually writes.

This seam had likely been inactive since the SDK re-base in `97faa37`
(2026-10-20), which added the environment passthrough but did not move the
generated config to `patches`. Evidence:

- `dsh --dump-config` with `DSH_CORDIS_CONFIG` set: **0** occurrences of the
  generated `tier-worker` route.
- The same rows passed as `--patch`: **1** occurrence, and SDK
  `initialize(provider="tier-worker")` succeeds.

Face chat still works because the base SDK profile mounts its own model
adapter. Stack tier routing, `delegate_*` tools, and the `lsc-spawn` provider
are the parts that silently do not mount.

The fix is implemented:

- `generate_runtime_config` writes an **overlay-only** patch (tier routes,
  delegate tools, session root, face reasoning row);
- new rows go inside a DSH `- insert:` block; existing rows
  (`llm-pi-ai`, `session-persistence-jsonl`, `llm-deepseek`) are patched by
  id. Without `insert`, DSH warns "entry not found" and silently drops the
  row;
- the stock `@deepseek-ai/dsh-subagent` service and `spawn` provider are
  reused; the generated `delegate_*` tools set `maxDepth: 1`, which admits
  the child at depth 1 and rejects a grandchild;
- `DshAgentService` passes the file through `DeepSeekHarness(patches=...)`;
- `DSH_CORDIS_CONFIG` and `DSH_SESSION_ROOT` are gone from the runtime env;
- `session-persistence-jsonl.root` points at Hive’s session root;
- generated pi-ai routes resolve `DEEPSEEK_API_KEY`, so a custom tier route
  actually authenticates.

Live evidence on 0.2.2-rc.5:

- **Tool approval:** the fake model requested `bash`, DSH invoked
  `PreToolUse`, the gateway approved, and `echo HIVE-LIVE-OK` returned
  `HIVE-LIVE-OK`. A second run denied the call: `hook/result: block`
  (exit 2) and the marker file was never created.
- **Real delegation:** a fake face called `delegate_worker`; DSH spawned a
  child against a live llama-server on `:1240` using the Conductor 1.7B,
  and the child answered `2+2 = 4` (51 generated tokens, one worker
  request).
- **Persistence:** DSH writes `session.v4.jsonl.zstd` under the patched
  session root. `_prior_transcript` now matches versioned filenames, and a
  real DSH session was read back as `[("(continued)", "PRIOR-ANSWER")]`.
  A new runtime cannot reuse a persisted session id; Hive already uses
  generation-suffixed ids plus transcript handoff, which is the correct
  model.

## What is new

### 0.2.2-rc.5 (adopted)

- **Worktrees and change requests** — run a session in an isolated Git
  worktree, review local/PR diffs, quote selected code back to the agent.
- **Named multi-level subagents and AgentTeam** — per-session team panel,
  nested collaboration, better completion/error reporting.
- **`subagent_oar`** (experimental) — delegate an independent task to a local
  Codex or Claude CLI.
- **Background jobs, scheduled tasks, Continue generating** — better recovery
  from transient failures and less subagent polling.
- **Session recovery records** before model/tool execution.
- **Developer statistics** — per-turn/step context, cache, model, tool timings.
- **Plugin updates** with rollback on a failed hot update.
- **`apply_patch`** (off by default) — multi-file create/edit/delete/move.
- **Cordis 4.1**, Node >= 24.9, pi-ai 1.3.

### 0.2.3-alpha.4 (watch, not yet)

- **Environment plugin (experimental)** — file operations, search, shell, and
  programmatic calls on a remote host over SSH, under the sandbox policy.
- **Session auto-resume** after a restart, with automatic or confirmed resume.
- **MCP on-demand loading** — load MCP tools only when needed, reducing prompt
  context.
- **Session status / timeline / task tree**, read/unread sessions, session
  status panel.
- **MCP OAuth and connector accounts**, official Linear/Notion/Feishu/WeCom/
  Tencent/DingTalk connectors.
- **Plugin market with Git sources**, including private repos.
- **SQLite session store** (opt-in) and session query APIs.
- **Voice input, read-aloud TTS, IM adapters, Office previews, Computer Use**.
- **Breaking changes:** session construction/store packages, tool registry
  (`Native`/`PTC`), worktree/cwd APIs (`enter_worktree`/`exit_worktree`,
  removal of `working_directory`), Cordis 4.2, React 19 for the web client.

## Next steps

1. Deploy the 0.2.2-rc.5 pin through the install docs and re-run one real tier
   delegation against a live llama-server.
2. Verify session resume across a runtime restart now that DSH writes under
   Hive’s session root.
3. **Do not jump to 0.2.3 yet.** Its Environment/SSH and MCP-on-demand features
   are attractive, but the tool/session API migration is large and the release
   is still alpha. Revisit when 0.2.3 reaches rc/stable.
4. Pick from 0.2.2 deliberately:
   - take worktrees, named subagents, background jobs/schedules, and stats;
   - evaluate `subagent_oar` for the Delegate act;
   - skip desktop/mobile/IM/Computer Use until the Linux runtime is stable.
