# Game battery

The game battery asks a model to build a playable browser game in one
`index.html`, then checks it in Chromium. It is the interactive counterpart to
the code and reasoning batteries: the artifact must load, accept input, change
state, reset, and animate.

The tasks live in [`experiments/game_bench/`](../experiments/game_bench/).

## v2: frozen minimal suite

The v2 suite under `experiments/game_bench/suite/` tests the model, not prompt
craft. Each family has two frozen tasks:

- **A0**: a short brief, the output contract, controls, and the test API.
- **A1**: the same brief plus one short code example.
- Families: brawler, fighter, platformer, puzzle, narrative, shmup.

There is no design document or art-direction prompt in the benchmark. Every
task is hashed; a prompt change is a new task version and requires rerunning
every compared cell.

```sh
python -m experiments.game_bench.cli list
python -m experiments.game_bench.cli validate
python -m experiments.game_bench.cli run --family brawler --level a0 --dry-run
python -m experiments.game_bench.cli report --markdown
python -m experiments.game_bench.cli freeze --out FROZEN-2.6.json --expect-passed 18
python -m experiments.game_bench.cli stability --run results/<run> --repeat 3
python -m experiments.game_bench.cli medic --out handoff/ --base-url \
  http://127.0.0.1:8080/v1/chat/completions
python -m experiments.game_bench.cli handoff --out handoff/ --gate-dir handoff/
python -m experiments.game_bench.cli export
python -m experiments.game_bench.cli compare
python -m experiments.game_bench.cli discipline
python -m experiments.game_bench.cli serve --port 8180
```

Record `--runtime` and `--quant` on real runs; they are stored in `model_meta`
and copied into exported rows.

The local GUI lists tasks, prompts, runs, checks, screenshots, and sandboxed
playable artifacts. It never executes generated code server-side.

`stability` repeats the deterministic checks and fails if the same artifact
produces a different label. `rubric` stores human 0–3 scores separately from
the checker (`rubric-<reviewer>.json`) and aggregates them with inter-rater
agreement. `export` emits one JSONL row per task, including model/runtime
identity, prompt and HTML hashes, checks, failure category, and usage, plus a
manifest with the file hash; pass `--model` for a per-model file. `compare`
pivots results by family/level with one column per model. `discipline` summarizes keyboard input, restart/reset,
packaging, and measured FPS; FPS is diagnostic, not a gate.

`freeze` locks the four Medic families with prompt/HTML hashes and labels.
`medic` implements the `game_medic_request.v1` / `game_medic_response.v1`
teacher contract: exact unique patches, rewrite fallback, strict JSON, recheck
after every attempt, and regression rejection. It records every attempt under
`repairs/<record-id>/` and writes a gate result for the six known failures.
`handoff` assembles the frozen runs, generation export, gate records,
`REPORT.md`, and a hash manifest into one directory.

First frozen matrix (`2026-12-11` arcade, `2026-12-12` puzzle/narrative; 3
seeds, Facet Qwen4 35B A4B, checker 2.6): **A0 12/18, A1 16/18 (28/36)**.
The example helps overall but is not a guarantee. Persistent failures:
brawler A0 runtime errors, fighter A0 one runtime error, platformer A0
syntax/effect failures, platformer A1 spawn safety, puzzle A0 one runtime
error, and puzzle A1 one movement defect. Narrative and shmup are 3/3 at both
levels; all 36 artifacts were stable across three checker runs under `2.6`.
Full table:
[`experiments/game_bench/README.md`](../experiments/game_bench/README.md#first-frozen-matrix).

The older v1 tasks remain in `tasks.json` for compatibility. Richer
assistant-controller briefs live under
[`assistant/`](../experiments/game_bench/assistant/); they are not part of the
benchmark matrix.

## v1 tasks

| id | style |
|---|---|
| `brawler-1shot` | one-shot: one compact canvas example, then a full brawler |
| `fighter-zero` | zero-shot stylised 1v1 fighter |
| `platformer-zero` | zero-shot one-screen platformer |
| `shmup-zero` | zero-shot vertical shooter |

The page contract is `window.__hive` with `ready`, `reset()`, and `state()`.
The reference run uses 128k context and a 96k completion budget per task; a
24k budget was reasoning-bound and is recorded as a failed run.
The checker drives real keyboard events and reads the state; it also fails a
page that makes an external request or logs a page error.

Run it with the Facet/Loom launcher:

```bash
scripts/run-game-bench.sh --out experiments/game_bench/results/my-run
```

Bonsai is deferred: the available Prism-compatible runtime fell back to CPU,
so the full matrix was not practical. The launcher is kept for a future GPU
runtime:

```bash
# deferred until the runtime offloads PTQ1_0
scripts/run-bonsai-game-bench.sh --suite --seed 1234 \
  --out experiments/game_bench/results/bonsai-s1234
```

Reference run: **4/4 tasks, 11/11 checks each** with Facet Qwen4 35B A4B.
Playable gallery: [`experiments/game_bench/showcase/index.html`](../experiments/game_bench/showcase/index.html).

The module README has the full contract, checks, and artifact layout:
[`experiments/game_bench/README.md`](../experiments/game_bench/README.md).

This is not an LLM-judge benchmark. The pass/fail is deterministic; the
screenshots are for human review and for the model card.
