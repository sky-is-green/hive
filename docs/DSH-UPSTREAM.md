# DSH upstream review

Date: 2026-12-06. Hive is pinned to **DSH 0.2.1-rc.2** in the install docs and
release-gate evidence. Upstream now has:

| Channel | Version | Published |
|---|---|---|
| stable (`latest`) | **0.2.2-rc.5** | 2026-11-18 |
| alpha | **0.2.3-alpha.4** | 2026-12-05 |

Repo: `deepseek-ai/deepseek-harness` (`@deepseek-ai/dsh`).

## Compatibility check

A throwaway install under `/tmp` (not committed) was used to test the two
Hive integration seams:

| Check | 0.2.2-rc.5 | 0.2.3-alpha.4 |
|---|---|---|
| `dsh --version` | pass | pass |
| Hive `PreToolUse` hook import/activation (`preflight_runtime`) | **pass** | **pass** |
| Hive SDK `initialize` over stdio JSON-RPC | **pass** | **pass** |
| Hive generated tier-routing patch applied with `--patch` | **pass** | **pass** |

Local Node is 26.14.0, which satisfies 0.2.3's Node 24.22.3+/26.13.1+
requirement. npm 12 blocked four install scripts (`dsh-subprocess-local`,
`koffi`, `node-pty`, `protobufjs`); the CLI, hook, and SDK seams above worked
without them, but terminal/subprocess tools need those scripts approved.

### Integration issue found

Hive passes the generated stack profile to DSH through
`DSH_CORDIS_CONFIG` (`harness/agent.py`). DSH 0.2.x does **not** consume that
variable; it is not present in the installed packages, and the SDK test suite
explicitly asserts it is unset. The generated routing profile therefore has to
be injected as a real `--patch` (or written into the SDK profile), not an env
var. Passing the same generated rows as `--patch` made tier routing and
`initialize` work on both versions. This is a pre-existing seam bug, but it is
the first thing to fix when touching the DSH pin.

## What is new

### 0.2.2-rc.5 (upgrade candidate)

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

## Recommendation

1. **Upgrade Hive to 0.2.2-rc.5 first**, on a branch, before any Lemonade work
   that depends on delegation. It is the current stable channel, the hook and
   SDK seams already pass, and it is a much smaller migration than 0.2.3.
2. Fix the profile seam as part of that upgrade: pass the generated routing
   rows as `--patch`, and drop `DSH_CORDIS_CONFIG` from the runtime env.
3. Re-run the live approval test (approve/deny a side-effect tool) against
   0.2.2, not just the import preflight.
4. **Do not jump to 0.2.3 yet.** Its Environment/SSH and MCP-on-demand features
   are attractive, but the tool/session API migration is large and the release
   is still alpha. Revisit when 0.2.3 reaches rc/stable.
5. Pick from 0.2.2 deliberately:
   - take worktrees, named subagents, background jobs/schedules, and stats;
   - evaluate `subagent_oar` for the Delegate act;
   - skip desktop/mobile/IM/Computer Use until the Linux runtime is stable.
