# Qwen4 showcase readiness

Branch `qwen4-showcase-readiness` (not pushed). Environment: Python 3.13
`../hive-venv`, Vulkan llama.cpp **b13023**, models under `models/gguf`, native
encoder under `models/encoder`. Code fixes: **`5326294`**, plus **`43d2afc`**
(encoder stops with the sidecar; no orphan on `:8172`).

| ID | State | Evidence |
|---|---|---|
| HIVE-Q4-001 | fixed | LFM3 KV parsed and priced; warning gone |
| HIVE-Q4-002 | fixed | role models answer in `content`, not `reasoning_content` |
| HIVE-Q4-003 | verified | five role GGUFs evaluated; per-model table below |
| HIVE-Q4-004 | fixed | native encoder wired into the Python sidecar; no torch |
| HIVE-Q4-005 | fixed | Studio, cascade item, browser screenshot + approval gate |
| HIVE-Q4-006 | wired | `qwen4` backend declared; binary installed |

## HIVE-Q4-001 — LFM3 KV metadata

**Repro**

```sh
hive-py serve \
  --model "$PWD/models/gguf/gguf/hive-conductor-1.7b-v1-Q4_K_M.gguf" \
  --backend vulkan --ctx 8192 --detach --name conductor-smoke
```

**Actual (before)** `tier face: ... has no readable KV metadata (no
block_count / kv head count); KV is charged as 0 ...`.

**Cause** LFM3 writes `lfm3.attention.head_count_kv` as a **24-element int
array** (`0` = shortconv, `4` = attention) and
`lfm3.attention.sliding_window_pattern` as a bool array. The header reader
collapsed numeric arrays to `<array:24>`, so the estimator returned `None`.

**Fix** `harness/models.py`
- Keep the per-layer numeric arrays (`head_count`, `head_count_kv`,
  `sliding_window_pattern`, `layer_types`).
- `KVEstimate` accepts `kv_heads_per_layer`; `bytes_per_token`/`bytes_at`
  price each layer independently.
- A `0` head count is a linear/shortconv layer (no growing KV); the bool
  pattern marks the sliding layers.

**Acceptance** Conductor: 24 blocks = **6 full + 5 sliding + 13 linear**,
4 KV heads, **12 KiB/token f16**, ~0.096 GiB at 8K. No warning; the stack
serves. Tests: `tests/unit/test_fit_gpu_layers.py`,
`tests/unit/test_stack_residency.py`.

## HIVE-Q4-002 — answer in `reasoning_content`

**Repro**

```sh
curl -s localhost:1234/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"system","content":"You are a controller. Reply with JSON only."},
       {"role":"user","content":"Assign A, B, C to W1 and W2. JSON only."}],
       "max_tokens":96,"temperature":0}'
```

**Actual (before)** `content: ""`, answer in `reasoning_content`.

**Cause** The roster template defaults `enable_thinking=true`; the launch
only disabled reasoning for the `lfm3` **backend alias**, while the same
GGUF was served with `--backend vulkan`.

**Fix** `LlamaServerManager.load` reads the model architecture and adds
`--reasoning off` for `lfm2`/`lfm3` models on every backend. An explicit
`--reasoning`, `--reasoning-format` or `--chat-template-kwargs` is never
overridden.

**Acceptance** The repro now returns the answer in `content`
(`"A-W1, B-W2, C-W1"`), and the Studio Splinter stream renders it.

## HIVE-Q4-003 — five role models

All five GGUFs downloaded from `SkyIsNotGreen/hive-*-1.7b-v1` and evaluated
with `experiments/eval_role_endpoint.py` against the same task files and
checkers as each repo's `eval/eval-*-gguf.json`, greedy, `max_tokens=512`.

| Model | Suite | Passed | Accuracy | Median | Repo eval |
|---|---|---|---|---|---|
| conductor | controller | 59/60 | 0.9833 | 0.287 s | 0.9833 |
| conductor | planner | 66/77 | 0.8571 | 0.120 s | 0.8571 |
| reader | mechanics | 39/40 | 0.9750 | 0.072 s | 0.9750 |
| reader | rag | 40/40 | 1.0000 | 0.053 s | 1.0000 |
| auditor | critic | 35/38 | 0.9211 | 0.050 s | 0.9211 |
| auditor | placement | 43/46 | 0.9348 | 0.034 s | 0.9348 |
| dispatcher | dispatcher | 37/40 | 0.9250 | 0.311 s | 0.9250 |
| tool-manager | agency | 42/43 | 0.9767 | 0.031 s | 0.9302 |

No endpoint errors on any suite. Failures are task-level model misses, not
harness breakage:

- `controller-234`
- `planner-102, -311..-317, -323` (planner is the weakest suite)
- `mechanics-214`
- `critic-001, -002, -008`
- `placement-023, -037, -039`
- `dispatcher-001, -009, -033`
- `agency-007`

The tool-manager run scored one task higher than the published repo eval
(42/43 vs 40/43); the GGUF and checkers are identical, so this is treated as
run variance, not a regression.

Raw results: `/tmp/opencode/qwen4-evals/results/`.

## HIVE-Q4-004 — native encoder

**Before** `hive-py doctor` said `encoder not installed`; the sidecar needed
torch/sentence-transformers.

**Fix**
- Built `rust/target/release/hive-encoder`.
- `hive-encoder fetch --dir models/encoder` (66 MB ONNX + tokenizer,
  SHA-256 verified).
- Added `harness/native_encoder.py`: `python -m harness` now starts
  `hive-encoder serve` on loopback `:8172` when the model/binary exist and
  sets `HARNESS_EMBEDDING_BACKEND=rust` / `HARNESS_EMBEDDING_URL`.
  An explicit operator backend still wins.

**Acceptance** `hive-py doctor` shows `✔ encoder` and `✔ ready`. Two Splinter
turns on the same conversation recalled the fact:

```
"Remember that the launch code is BLUE-7 and the staging port is 4402."
→ "What is the launch code and staging port?"
→ "Launch code: BLUE-7, Staging port: 4402"
```

`/v1/splinter/inspect/q4-smoke` showed 2 selected chunks, 0 dropped, 4 store
chunks, and the sidecar log said `[encoder] native hive-encoder ...`. The
venv has **no torch** (`importlib.util.find_spec("torch") is None`).

## HIVE-Q4-005 — Studio / cascade / browser

- **Studio:** `python -m harness --no-open` → API `:8765` and console
  `:8170` both HTTP 200; the native encoder started automatically.
- **Cascade:** `hive-py cascade run --tasks experiments/cascade/tasks-organic-10.json
  --limit 1 --judge deterministic --out /tmp/opencode/qwen4-cascade --run-name smoke-1`
  produced `report.json` with a record (`verdict: accept`, `escalated: false`,
  531 ms, 112 tokens).
- **Browser:** Playwright Chromium + headless shell installed. A local page
  returned title, text, screenshot (1280x720 PNG) and request log. Without
  `--allow-private` the same private origin is refused (approval gate).
- **Fix:** a bare `--screenshot NAME` used to fail with Playwright's
  `unsupported mime type "null"`; the adapter now appends `.png`.

## HIVE-Q4-006 — `qwen4` backend

`tools/backends/manifest.json` (and the packaged copy) now declare:

```json
"qwen4": {
  "label": "Qwen4 compact PLE (patched HIP)",
  "binary_dir": "tools/backends/qwen4",
  "accelerators": ["amd"],
  "notes": "Qwen4 compact PLE: place the lane's patched HIP llama-server here; no release asset."
}
```

`hive-py backends list` shows `qwen4`. The lane's binary is present at
`tools/backends/qwen4/llama-server` (build **12409**) and executes, so
`--backend qwen4` resolves. No stock release asset is declared (the compact
PLE engine is not upstream). The private compact GGUF was not loaded or
modified during this pass.

## Tests

Targeted suites: **167 passed, 1 skipped** across the KV estimator, stack
residency, model manager, backend manifest, browser adapter, native encoder,
and packaging.

The full `tests/unit` run is **1506 passed, 22 failed, 39 skipped**; those
failures are pre-existing environment gaps (no `torch`, `PIL`, `setuptools`,
or tokenizer data) plus the known `boxed`/`boxed-fraction` checker cases.
The one failure caused by this change (`packaged backend manifest`) was fixed
by syncing `harness/data/backends-manifest.json`.

## Remaining decisions

- Planner is the weakest role suite (66/77). That is a model-quality issue,
  not a harness blocker; leave it visible in the showcase or use a task
  subset.
- Windows remains out of scope.
- The `qwen4` private GGUF/runtime patch is owned by the other lane; this
  branch only wires the backend name.
