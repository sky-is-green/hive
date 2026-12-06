# Tests

Run the whole tree when you need it; run the area you touched every day.

```sh
scripts/test-suite.sh fast        # unit + integration, minus slow/live/optional
scripts/test-suite.sh serving     # models, stacks, backends, launch, residency
scripts/test-suite.sh agent       # tools, approvals, sandbox, browser, web
scripts/test-suite.sh memory      # store, retrieval, encoder, dedup, compaction
scripts/test-suite.sh cascade     # cascade, roles, validators, gates, benches
scripts/test-suite.sh ui          # Studio, console, TUI, web/CLI surfaces
scripts/test-suite.sh platform    # install, packaging, release, deploy
scripts/test-suite.sh research    # experiments, training, labels, matrices
scripts/test-suite.sh conformance # CLI/daemon/encoder/live conformance
scripts/test-suite.sh slow        # only the slow fixtures
scripts/test-suite.sh live        # only live probes
scripts/test-suite.sh optional    # only optional-dependency/artifact tests
scripts/test-suite.sh all         # everything
```

`HIVE_TEST_PYTHON` selects the interpreter (default: `.venv`, then
`../hive-venv`, then `python3`).  `HIVE_TEST_JOBS=4` adds pytest-xdist.
Extra arguments go to pytest, e.g. `scripts/test-suite.sh serving -k residency -vv`.

## Groups

Markers are assigned automatically from the test-file stem in
`tests/_groups.py` (applied by the root `conftest.py`); every collected test
has exactly one area marker. `pytest -m serving` works directly too.  Current
collection:

| Group | Tests |
|---|---:|
| core | 357 |
| serving | 479 |
| agent | 217 |
| memory | 218 |
| cascade | 285 |
| ui | 106 |
| platform | 44 |
| research | 61 |
| conformance | 100 |

`fast` collects 1588 unit/integration tests after excluding slow/live/optional.

## Environment

The reference local venv is intentionally torch-free (`hive-venv` with
`hivebench[studio,browser,test]`).  Optional-dependency tests skip with a
reason instead of failing:

- `torch` — encoder finetuning, DeepInfer overlay, P5 smoke;
- `tokenizers` — exact tokenizer tests;
- `sentence-transformers` — Python/Rust memory parity;
- Rust binaries (`hive`, `hive-daemon`, `hive-memory`, `hive-encoder`) —
  CLI/daemon/encoder conformance;
- `setuptools` — repository layout packaging check;
- real model/artifact fixtures — r2 heads, Bonsai J-Bench, Qwen3.8 GGUF.

CI installs the CPU torch stack and builds the Rust binaries, so the same
tests run there.  Do not turn a missing optional dependency into a failure;
use `pytest.importorskip` or a marked skip with the dependency named.

## Current baseline

- Full unit suite locally: **1586 passed, 44 skipped, 0 failed**.
- Full unit + integration locally: **1711 passed, 57 skipped, 0 failed**.
- Conformance locally with the Rust binaries built: **81 passed, 19 skipped,
  0 failed**. The skips are the explicit live-engine/Hugging Face opt-ins (17)
  and the sentence-transformers encoder oracle (2); CI installs torch and runs
  the same tree.
- Static audit: `scripts/test_audit.py` reports **0 findings** (no
  assertion-free, placeholder, empty, weak-only, or broad-`Exception` tests).

## Adding tests

- Put the test in `tests/unit` for pure logic, `tests/integration` for a
  cross-component path, and `tests/conformance` for a wire/layout contract.
- Name the file after the area; the marker follows the stem.
- Prefer a real behaviour assertion over a mock-call assertion.  If a mock is
  needed, assert the observable result and at least one failure path.
- A test that requires an optional dependency or an external artifact must
  skip with the dependency/artifact named in the reason.
- Run `scripts/test_audit.py` before adding a new file.
