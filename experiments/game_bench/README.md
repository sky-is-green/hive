# Hive game battery

A task battery for **single-file browser games**: the model gets one prompt,
returns one `index.html`, and a real Chromium page checks the result. This is
the visual/interactive counterpart to the text and code batteries — the
artifact has to load, move, fight, reset, and animate, not just compile.

## v2 frozen suite

The v2 suite lives under [`suite/`](suite/). It deliberately tests the model,
not prompt craft:

- **A0**: a short task brief, the output contract, controls, and the test API.
- **A1**: the same brief plus one short code example.
- Families: brawler, fighter, platformer, puzzle, narrative, shmup.
- No style document, no design brief, no extra art direction.

Every task is hashed (`prompt_sha256`, `brief_sha256`, `example_sha256`). A
prompt change is a **new task version**, and every cell that will be compared
must be rerun. Do not edit a prompt mid-matrix.

```sh
python -m experiments.game_bench.cli list
python -m experiments.game_bench.cli validate
python -m experiments.game_bench.cli manifest --out /tmp/game-suite.json
python -m experiments.game_bench.cli run --family brawler --level a0 --dry-run
python -m experiments.game_bench.cli run --family brawler --level a1 --seed 1234
python -m experiments.game_bench.cli run --families brawler,fighter,platformer,shmup \
  --seed 4000 --out results/medic-s4000
python -m experiments.game_bench.cli report --markdown
python -m experiments.game_bench.cli freeze --out FROZEN-2.6.json --expect-passed 18
python -m experiments.game_bench.cli recheck --run results/<run>
python -m experiments.game_bench.cli stability --run results/<run> --repeat 3
python -m experiments.game_bench.cli medic --out handoff/ --base-url \
  http://127.0.0.1:8080/v1/chat/completions
python -m experiments.game_bench.cli medic --run results/medic-s4000 \
  --out results/medic-s4000-repairs --base-url \
  http://127.0.0.1:8080/v1/chat/completions
python -m experiments.game_bench.cli handoff --out handoff/ --gate-dir handoff/
python -m experiments.game_bench.cli rubric --run results/<run> --task brawler-a0 \
  --reviewer alice --scores 2,3,2,1,2,3
python -m experiments.game_bench.cli rubric --report
python -m experiments.game_bench.cli export
python -m experiments.game_bench.cli compare
python -m experiments.game_bench.cli discipline
python -m experiments.game_bench.cli serve --port 8180
```

Pass `--runtime` and `--quant` on real runs so exported rows carry the serving
identity. The CLI copies them into `report.json` as `model_meta`.

The GUI is read-only: it lists tasks, prompts, runs, checks, screenshots, and
sandboxed playable artifacts. It never executes generated code server-side.

Deterministic checks decide pass/fail. Human rubric scores are stored beside
each artifact as `rubric-<reviewer>.json` and aggregated separately; they never
change a checker result. `stability` reruns the deterministic checks N times
and fails if any label changes. `export` writes one JSONL row per task with
model/runtime identity, prompt and HTML hashes, checks, failure category, and
usage, plus a manifest next to the output file. Use `export --model facet` (or
another label) to write a per-model file. `compare` pivots across-seed
results by family/level with one column per model. `discipline` summarizes the
contract-backed keyboard, restart/reset, and packaging checks, plus measured
FPS. Keyboard and QA are required by the briefs; FPS is diagnostic because the
briefs set no frame-rate target.

The older flat `tasks.json` tasks remain for v1 compatibility. Richer briefs
that may guide an assisted run live under [`assistant/`](assistant/); they are
not part of the benchmark matrix.

### v2 families

| family | tests | extra state |
|---|---|---|
| brawler | movement, attacks, hits, score, restart | `enemy`, `attacks`, `hits` |
| fighter | movement, attacks, rounds, timer, restart | `enemy`, `round`, `timer` |
| platformer | movement, jump, coins, lives, spawn safety | `jumps`, `coins`, `coinsTotal` |
| puzzle | grid movement, box push, goals, reset | `boxes`, `goals`, `moves`, `pushes`, `solved` |
| narrative | choices, branching, history, reset | `scene`, `choices`, `chosen`, `history` |
| shmup | movement, firing, hits, waves, restart | `shots`, `hits`, `score` |

### First frozen matrix

`2026-12-11` arcade families and `2026-12-12` puzzle/narrative, seeds
`1234/2345/3456`, Facet Qwen4 35B A4B, frozen A0/A1 prompts, no repairs,
checker `2.6`. The A0/A1 prompts were not edited between seeds; all 36
artifacts were stable across three consecutive checker runs under `2.6`.

| family | A0 pass | A1 pass | persistent failures |
|---|---:|---:|---|
| brawler | 1/3 | 3/3 | A0 runtime/page errors (2/3) |
| fighter | 2/3 | 3/3 | A0 runtime/page error (1/3) |
| narrative | 3/3 | 3/3 | — |
| platformer | 1/3 | 2/3 | A0 syntax error (1/3), jump counter without vertical movement (1/3); A1 spawn loses lives idle (1/3) |
| puzzle | 2/3 | 2/3 | A0 runtime error, `isWall` undefined (1/3); A1 movement rejects interior floor tiles (1/3) |
| shmup | 3/3 | 3/3 | — |

Overall: **A0 12/18, A1 16/18 (28/36)**. The example helps overall, but it is
not a guarantee: the platformer A1 and puzzle A1 failures are real
spawn-safety and movement defects, not checker artifacts. Narrative is
saturated for this model.
The report keeps per-seed cells, across-seed means and standard deviations,
and the primary failure taxonomy. The pre-recheck JSON preserves the first
checker pass; `stability.json` records the three-run stability audit.

## v1 tasks

| id | prompt | style |
|---|---|---|
| `brawler-1shot` | side-scrolling 2D brawler, three enemies, combos, health, score | **one-shot**: one compact example in the prompt |
| `fighter-zero` | stylised 1v1 fighter, rounds, timer, punch/kick/block, AI | zero-shot |
| `platformer-zero` | one-screen platformer, coins, goal, lives, coyote time | zero-shot |
| `shmup-zero` | vertical shooter, waves, power-up, lives, score | zero-shot |

Each task is one attempt. The brawler's one-shot example is a minimal canvas
skeleton with the required test API; the task is to turn it into a real game.
The other three v1 tasks describe the game and the contract without an example.

## Contract

Every page exposes this before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore initial state */ },
  state() {
    return {
      phase, player: {x, y, hp, maxHp}, enemy: {x, y, hp, maxHp},
      score, attacks, hits, gameOver
      // platformer adds jumps, coins, coinsTotal
      // shmup adds shots
      // puzzle adds boxes, goals, moves, pushes, solved
      // narrative uses scene, choices, chosen, history instead of player
    };
  }
};
```

The prompts require a 960x540 2D canvas, inline CSS/JS, no external assets or
network requests, and automatic start.

## Checks

`checker.py` launches headless Chromium, routes every request, and drives real
keyboard events:

- page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` and `state()` are present;
- the move key changes `player.x`;
- the action key increments `attacks` / `shots` / `jumps`;
- an attack lands (`hits` up, enemy HP down, or score up); for the platformer,
  a jump changes `player.y`;
- `reset()` restores HP and counters;
- `R` restores counters, HP, phase, and scene after play;
- two frames differ (the game animates);
- no external request is made.

FPS is sampled as a diagnostic, not a pass gate. `passed` requires the core
checks; `score` is the fraction of all checks that pass, including `reset`,
`restart`, and animation. The checker never raises for a bad game: missing API, syntax errors, and
broken pages become recorded failures.

## Game Medic repair contract

`freeze` writes a reproducible list of the four Medic families: run, seed,
task, prompt hash, HTML hash, checker version, pass/score, and checks.
`medic` sends a failing artifact to a teacher as `game_medic_request.v1` and
expects one `game_medic_response.v1` JSON object.

Allowed actions are `patch` (exact unique search/replace edits), `rewrite`
(complete HTML fallback), and `no_fix`. Markdown fences and non-JSON responses
are rejected. Every candidate is rechecked with the frozen checker; a repair is
accepted only if it passes and no previously passing check regresses. Every
attempt is written under `repairs/<record-id>/` with the request, raw response,
parsed response, apply result, candidate, checks before/after, and final diff.
With `--run` and no `--task`, `medic` repairs every failing task in that run.
The six-failure gate stops if fewer than 2/6 pass in one turn or patch-apply is
below 80%. `handoff` packages the frozen runs, generation export, gate records,
`REPORT.md`, and a manifest of file hashes.

## Budget

Games are long generations. The reference run uses **128k context** and a
**96k completion budget** per task, thinking high. A 24k budget was measured
first and failed: the model spent the whole budget on reasoning and returned
empty content on three of four tasks. That truncation is recorded as a
failure, not silently retried.

## Run

```bash
# starts Loom/Facet on :8080, 128k context, f16 KV, MTP n=2
scripts/run-game-bench.sh --out experiments/game_bench/results/my-run

# Bonsai is deferred: this launcher exists, but the current scion build falls
# back to CPU. Do not run the matrix until it offloads PTQ1_0 on the GPU.
# scripts/run-bonsai-game-bench.sh --suite --seed 1234 \
#   --out experiments/game_bench/results/bonsai-s1234

# or against an already-running server
hive-venv/bin/python -m experiments.game_bench.run \
  --base-url http://127.0.0.1:8080/v1/chat/completions \
  --out experiments/game_bench/results/my-run
```

Useful flags: `--tasks brawler-1shot,fighter-zero`, `--thinking off`,
`--max-tokens`, `--temperature`, `--no-check`.

## Artifacts

Per run:

```
results/<run>/
  report.json          # settings, per-task checks, usage, hashes
  summary.md           # pass/score table
  <task>/
    index.html         # generated game
    response.txt       # raw model response
    reasoning.txt      # if the template returns it
    checks.json        # checks + details
    state-initial.json
    state-final.json
    screenshot.png
    frame-a.png, frame-b.png
```

Generated HTML is ignored by git; copy a curated game into `showcase/` if it
should be published.

## Reference run

Facet Qwen4 35B A4B on Loom v1.0.1, 128k context, 96k completion budget,
thinking high: **4/4 tasks passed, 11/11 checks each**. The playable gallery is
[`showcase/index.html`](showcase/index.html). The earlier 24k-budget run is
preserved as a truncation finding in the results directory (three tasks
returned no content; the fourth was cut off).

## Notes

- The checker uses Playwright's Chromium. Install with
  `pip install 'hivebench[browser]'` and `python -m playwright install chromium`.
- The browser is a plain headless context here, not the Studio's proxied
  browser adapter: the page is a local `file://` artifact with no network.
- The game tasks are intentionally small. They measure whether a model can
  carry a coherent interactive state across a single long generation, not
  whether it can reproduce a commercial game.
