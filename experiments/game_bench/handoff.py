"""Assemble the Game Medic handoff directory.

This is packaging, not training. It copies the frozen runs, writes the freeze
and generation exports, includes the teacher gate records, hashes every file,
and writes a short report.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from experiments.game_bench import export, freeze, report


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_for_seed(seed) -> Optional[str]:
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        return None
    if seed in (1234, 2345, 3456) or 4200 <= seed <= 4209:
        return "test"
    if 4000 <= seed <= 4029:
        return "train"
    if 4100 <= seed <= 4109:
        return "validation"
    return None


def _run_meta(run: dict) -> dict:
    meta = run.get("model_meta") or {}
    env = run.get("environment") or {}
    return {
        "run": run.get("_name"),
        "seed": (run.get("settings") or {}).get("seed"),
        "model": run.get("model") or meta.get("model"),
        "runtime": meta.get("runtime"),
        "quant": meta.get("quant"),
        "device": env.get("hip_visible_devices")
        or env.get("rocr_visible_devices") or "unknown",
        "checker_version": run.get("checker_version"),
        "suite_version": run.get("suite_version"),
    }


def _copy_runs(results_root: Path, out_dir: Path) -> list[dict]:
    runs_out = out_dir / "runs"
    runs_out.mkdir(parents=True, exist_ok=True)
    metas = []
    for run in report.load_runs(results_root, benchmark="hive-game-bench-v2"):
        tasks = report.summarize(run)["tasks"]
        if not any(task["family"] in freeze.MEDIC_FAMILIES for task in tasks):
            continue
        source = Path(run["_path"])
        destination = runs_out / source.name
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)
        metas.append(_run_meta(run))
    return metas


def _copy_gate(gate_dir: Optional[Path], out_dir: Path) -> None:
    if gate_dir is None:
        return
    gate_dir = gate_dir.resolve()
    if gate_dir == out_dir.resolve():
        return
    for name in ("GATE-2.6.json",):
        source = gate_dir / name
        if source.is_file():
            shutil.copy2(source, out_dir / name)
    if (gate_dir / "repairs").is_dir():
        shutil.copytree(gate_dir / "repairs", out_dir / "repairs",
                        dirs_exist_ok=True)
    for name in ("repairs-attempts.jsonl", "repairs-artifacts.jsonl"):
        source = gate_dir / "exports" / name
        if source.is_file():
            (out_dir / "exports").mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, out_dir / "exports" / name)


def _readme_markdown() -> str:
    return """# Game Medic handoff package

This directory is the data-lane response to `GAME-MEDIC-DATA-HANDOFF.md`.
It contains frozen test artifacts, the generation export, the teacher gate,
and per-attempt repair records. It contains **no training data conversion** and
no model.

## Contents

| path | meaning |
|---|---|
| `FROZEN-2.6.json` | 24 arcade artifacts with prompt/HTML hashes and labels |
| `runs/` | copied raw run directories |
| `exports/generation.jsonl` | one row per task, `split=test` |
| `exports/repairs-attempts.jsonl` | one row per teacher attempt |
| `exports/repairs-artifacts.jsonl` | one row per repaired artifact |
| `repairs/<record-id>/` | request, responses, candidates, checks, diff |
| `GATE-2.6.json` | six-failure gate metrics |
| `REPORT.md` | per-family/level baseline and gate results |
| `manifest.json` | file hashes and run metadata |

## Generation field mapping

| field | source |
|---|---|
| `model`, `runtime`, `quant` | `report.json` model metadata |
| `task_id`, `family`, `level` | frozen suite task |
| `seed` | run settings |
| `prompt_sha256` | frozen task prompt |
| `checker_version` | frozen checker |
| `passed`, `score`, `checks` | checker `2.6` |
| `failure_category`, `failed_checks` | checker taxonomy |
| `check_details`, `page_errors`, `console_errors` | checker evidence |
| `html`, `html_sha256` | generated artifact |
| `split` | `test` for the frozen seeds |

Older Facet runs predate runtime/quant metadata; those fields are null and the
deviation is recorded in `manifest.json`.

## Reproduce

```sh
python -m experiments.game_bench.cli freeze \
  --out FROZEN-2.6.json --expect-passed 18
python -m experiments.game_bench.cli medic --out . \
  --base-url http://127.0.0.1:8080/v1/chat/completions
python -m experiments.game_bench.cli handoff --out . --gate-dir .
```

The teacher gate stops if fewer than 2/6 repairs succeed in one turn or
patch-apply is below 80%. See `GATE-2.6.json` for the result.
"""


def _report_markdown(freeze_payload: dict, gate: Optional[dict],
                     deviations: list[str]) -> str:
    rows = freeze_payload.get("rows") or []
    seeds = sorted({row["seed"] for row in rows if row.get("seed") is not None})
    grouped: dict[tuple, dict] = {}
    for row in rows:
        key = (row["family"], row["level"])
        cell = grouped.setdefault(key, {})
        cell[row["seed"]] = bool(row["passed"])
    lines = [
        "# Game Medic handoff report",
        "",
        f"Checker: `{freeze_payload.get('checker_version')}`  ",
        f"Suite: `{freeze_payload.get('suite_version')}`  ",
        f"Commit: `{freeze_payload.get('git_commit')}`",
        "",
        "## Frozen baseline",
        "",
        f"{freeze_payload['summary']['passed']}/{freeze_payload['summary']['tasks']} "
        f"pass ({freeze_payload['summary']['pass_rate']:.3f}).",
        "",
        "| family | level | " + " | ".join(str(seed) for seed in seeds) + " | total |",
        "|---|---|" + "|".join("---:" for _ in seeds) + "|---:|",
    ]
    for (family, level), cell in sorted(grouped.items()):
        cells = ["PASS" if cell.get(seed) else "fail" for seed in seeds]
        passed = sum(1 for seed in seeds if cell.get(seed))
        lines.append(f"| {family} | {level} | " + " | ".join(cells)
                     + f" | {passed}/{len(seeds)} |")
    lines += ["", "## Failures", "",
              "| run | task | category | failed checks |",
              "|---|---|---|---|"]
    for failure in freeze_payload["summary"].get("failures") or []:
        lines.append(
            f"| {failure['run']} | {failure['task_id']} | "
            f"{failure.get('failure_category') or '—'} | "
            f"{', '.join(failure.get('failed_checks') or [])} |")
    if gate:
        lines += ["", "## Teacher gate", "",
                  f"Gate: {'PASS' if gate.get('passed_gate') else 'FAIL'}  ",
                  f"One-turn: {gate.get('one_turn')}/{gate.get('cases_total')}  ",
                  f"Two-turn: {gate.get('two_turn')}/{gate.get('cases_total')}  ",
                  f"Patch apply: {gate.get('patch_applied')}/"
                  f"{gate.get('patch_attempts')} "
                  f"({gate.get('patch_apply_rate')})  ",
                  f"Regressions: {gate.get('regressions')}  ",
                  f"Completion tokens: {gate.get('completion_tokens')}  ",
                  f"Wall time: {gate.get('wall_s')} s",
                  "", "| run | task | label | attempts | tokens | wall s |",
                  "|---|---|---|---:|---:|---:|"]
        for artifact in gate.get("artifacts") or []:
            lines.append(
                f"| {artifact.get('run')} | {artifact.get('task_id')} | "
                f"{artifact.get('label')} | {artifact.get('attempts')} | "
                f"{artifact.get('completion_tokens')} | "
                f"{artifact.get('wall_s')} |")
        if gate.get("blockers"):
            lines += ["", "Blockers: " + "; ".join(gate["blockers"])]
    if deviations:
        lines += ["", "## Deviations", ""] + [f"- {item}" for item in deviations]
    return "\n".join(lines) + "\n"


def build_handoff(results_root: Path | str, out_dir: Path | str,
                  gate_dir: Optional[Path | str] = None,
                  split: str = "test") -> dict:
    results_root = Path(results_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    freeze_payload = freeze.build_freeze(results_root)
    (out_dir / "FROZEN-2.6.json").write_text(
        json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")

    split_map = {}
    for row in freeze_payload.get("rows") or []:
        row_split = _split_for_seed(row.get("seed")) or split
        if row.get("seed") is not None:
            split_map[int(row["seed"])] = row_split

    (out_dir / "exports").mkdir(parents=True, exist_ok=True)
    export.export_results(results_root, out_dir / "exports" / "generation.jsonl",
                          families=freeze.MEDIC_FAMILIES, split=split,
                          split_map=split_map)

    run_metas = _copy_runs(results_root, out_dir)
    if gate_dir is not None:
        _copy_gate(Path(gate_dir), out_dir)

    gate = None
    gate_path = out_dir / "GATE-2.6.json"
    if gate_path.is_file():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))

    deviations = []
    if any(meta.get("runtime") is None or meta.get("quant") is None
           for meta in run_metas):
        deviations.append(
            "Existing Facet runs predate runtime/quant metadata; those fields "
            "are null in the source reports and generation export.")
    if gate is None:
        deviations.append("Teacher gate has not been run in this package.")

    (out_dir / "REPORT.md").write_text(
        _report_markdown(freeze_payload, gate, deviations), encoding="utf-8")
    (out_dir / "README.md").write_text(_readme_markdown(), encoding="utf-8")

    files = sorted(path for path in out_dir.rglob("*")
                   if path.is_file() and path.name != "manifest.json")
    manifest = {
        "schema": "game_medic_handoff.v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": freeze_payload.get("git_commit"),
        "checker_version": freeze_payload.get("checker_version"),
        "suite_version": freeze_payload.get("suite_version"),
        "families": freeze_payload.get("families"),
        "split": split,
        "seeds": sorted({row["seed"] for row in freeze_payload.get("rows") or []
                         if row.get("seed") is not None}),
        "splits": {
            name: sorted({row["seed"] for row in freeze_payload.get("rows") or []
                          if (row.get("seed") is not None
                              and (_split_for_seed(row.get("seed")) or split) == name)})
            for name in sorted({(_split_for_seed(row.get("seed")) or split)
                                for row in freeze_payload.get("rows") or []
                                if row.get("seed") is not None})
        },
        "runs": run_metas,
        "file_count": len(files),
        "sha256": {str(path.relative_to(out_dir)): _hash_file(path)
                   for path in files},
        "deviations": deviations,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="experiments/game_bench/results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-dir", default="")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    manifest = build_handoff(args.results, args.out,
                             gate_dir=args.gate_dir or None,
                             split=args.split)
    print(json.dumps({key: manifest[key] for key in
                      ("split", "seeds", "file_count", "deviations")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
