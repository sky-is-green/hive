"""Assemble the Game Medic handoff directory.

This is packaging, not training. It copies the frozen runs, writes the freeze
and generation exports, includes the teacher gate records, hashes every file,
and writes a short report.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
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


def _generation_summary(results_root: Path) -> dict:
    splits: dict[str, dict] = {}
    for run in report.load_runs(results_root, benchmark="hive-game-bench-v2"):
        seed = (run.get("settings") or {}).get("seed")
        if seed is None:
            continue
        tasks = [task for task in report.summarize(run)["tasks"]
                 if task["family"] in freeze.MEDIC_FAMILIES]
        if not tasks:
            continue
        name = _split_for_seed(seed) or "unknown"
        cell = splits.setdefault(name, {
            "seeds": set(), "tasks": 0, "passed": 0,
            "by_family_level": {}, "failure_categories": Counter(),
        })
        cell["seeds"].add(int(seed))
        for task in tasks:
            cell["tasks"] += 1
            cell["passed"] += 1 if task["passed"] else 0
            key = f"{task['family']}/{task['level']}"
            level = cell["by_family_level"].setdefault(
                key, {"tasks": 0, "passed": 0})
            level["tasks"] += 1
            level["passed"] += 1 if task["passed"] else 0
            if task.get("failure_category"):
                cell["failure_categories"][task["failure_category"]] += 1
    for cell in splits.values():
        cell["seeds"] = sorted(cell["seeds"])
        cell["pass_rate"] = (round(cell["passed"] / cell["tasks"], 4)
                             if cell["tasks"] else None)
        cell["failure_categories"] = dict(cell["failure_categories"])
    return splits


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
    for name in ("GATE-2.6.json", "GATE-ANALYSIS.md"):
        source = gate_dir / name
        if source.is_file():
            shutil.copy2(source, out_dir / name)
    if (gate_dir / "repairs").is_dir():
        shutil.copytree(gate_dir / "repairs", out_dir / "repairs-test",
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
| `repairs-test/<record-id>/` | gate repairs only; never train on these |
| `repairs-train/<record-id>/` | train repairs only |
| `repairs-validation/<record-id>/` | validation repairs only |
| `GATE-2.6.json` | six-failure gate metrics |
| `GATE-ANALYSIS.md` | why the four gate repairs failed |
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

`FROZEN-2.6.json` is the original 24-artifact test lock
(`1234/2345/3456`). `generation.jsonl` also includes the extra test seeds
`4200–4204`; filter by `split` and seed if you need the frozen set exactly.
`repairs-test/` and the gate are evaluation evidence, never training data.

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


def _copy_repairs(repair_root: Optional[Path], out_dir: Path,
                  subdir: str) -> None:
    if repair_root is None or not repair_root.is_dir():
        return
    repair_root = repair_root.resolve()
    if repair_root == out_dir.resolve():
        return
    for record in sorted(repair_root.glob("*/repairs/*")):
        if not record.is_dir():
            continue
        destination = out_dir / subdir / record.name
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(record, destination)
    for name in ("TRAIN-REPAIR-ANALYSIS.md", "VALIDATION-REPAIR-ANALYSIS.md"):
        analysis = repair_root / name
        if analysis.is_file():
            shutil.copy2(analysis, out_dir / name)
    exports = out_dir / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    for name in ("repairs-attempts.jsonl", "repairs-artifacts.jsonl"):
        incoming = repair_root / "exports" / name
        if not incoming.is_file():
            continue
        current = exports / name
        rows = []
        seen = set()
        for path in (current, incoming):
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row.get("record_id"), row.get("attempt"))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
        current.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8")


def _stamp_repair_splits(out_dir: Path) -> None:
    for name in ("repairs-attempts.jsonl", "repairs-artifacts.jsonl"):
        path = out_dir / "exports" / name
        if not path.is_file():
            continue
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            split = _split_for_seed(row.get("seed"))
            if split:
                row["split"] = split
            rows.append(row)
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8")


def _repair_summary(out_dir: Path) -> Optional[dict]:
    artifacts_path = out_dir / "exports" / "repairs-artifacts.jsonl"
    attempts_path = out_dir / "exports" / "repairs-attempts.jsonl"
    if not artifacts_path.is_file():
        return None
    artifacts = [json.loads(line) for line in
                 artifacts_path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    attempts = []
    if attempts_path.is_file():
        attempts = [json.loads(line) for line in
                    attempts_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    labels = Counter(str(item.get("label")) for item in artifacts)
    accepted = [item for item in artifacts if item.get("accepted")]
    patch_attempts = patch_applied = regressions = 0
    for row in attempts:
        if row.get("action") == "patch":
            patch_attempts += 1
            if (row.get("apply") or {}).get("ok"):
                patch_applied += 1
        if row.get("regressions"):
            regressions += 1
    return {
        "artifacts": len(artifacts),
        "accepted": len(accepted),
        "labels": dict(labels),
        "one_turn": sum(1 for item in accepted if item.get("attempts") == 1),
        "two_turn": sum(1 for item in accepted
                        if (item.get("attempts") or 99) <= 2),
        "patch_attempts": patch_attempts,
        "patch_applied": patch_applied,
        "patch_apply_rate": (round(patch_applied / patch_attempts, 4)
                             if patch_attempts else None),
        "regressions": regressions,
        "completion_tokens": sum(int(item.get("completion_tokens") or 0)
                                 for item in artifacts),
        "wall_s": round(sum(float(item.get("wall_s") or 0)
                            for item in artifacts), 2),
    }


def _report_markdown(freeze_payload: dict, gate: Optional[dict],
                     deviations: list[str], generation: Optional[dict] = None,
                     repairs: Optional[dict] = None) -> str:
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
        f"pass ({freeze_payload['summary']['pass_rate'] if freeze_payload['summary']['pass_rate'] is not None else 'n/a'}).",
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
    if generation:
        lines += ["", "## Generation sets", "",
                  "| split | seeds | tasks | pass | rate |",
                  "|---|---:|---:|---:|---:|"]
        for name, cell in sorted(generation.items()):
            lines.append(
                f"| {name} | {len(cell['seeds'])} | {cell['tasks']} | "
                f"{cell['passed']} | {cell['pass_rate']} |")
        lines += ["", "### By family/level", "",
                  "| split | family | level | pass | tasks | rate |",
                  "|---|---|---|---:|---:|---:|"]
        for name, cell in sorted(generation.items()):
            for key, level in sorted(cell["by_family_level"].items()):
                family, level_name = key.split("/", 1)
                rate = (round(level["passed"] / level["tasks"], 4)
                        if level["tasks"] else None)
                lines.append(
                    f"| {name} | {family} | {level_name} | "
                    f"{level['passed']} | {level['tasks']} | {rate} |")
        lines += ["", "### Failure categories", "",
                  "| split | category | count |",
                  "|---|---|---:|"]
        for name, cell in sorted(generation.items()):
            for category, count in sorted(cell["failure_categories"].items()):
                lines.append(f"| {name} | {category} | {count} |")
    if repairs:
        for name, summary in sorted(repairs.items()):
            if not summary:
                continue
            lines += ["", f"## {name.title()} teacher repairs", "",
                      f"Artifacts: {summary['artifacts']}  ",
                      f"Accepted: {summary['accepted']}  ",
                      f"Labels: {json.dumps(summary['labels'], sort_keys=True)}  ",
                      f"One-turn: {summary['one_turn']}  ",
                      f"Two-turn: {summary['two_turn']}  ",
                      f"Patch apply: {summary['patch_applied']}/"
                      f"{summary['patch_attempts']} "
                      f"({summary['patch_apply_rate']})  ",
                      f"Regressions: {summary['regressions']}  ",
                      f"Completion tokens: {summary['completion_tokens']}  ",
                      f"Wall time: {summary['wall_s']} s"]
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
                  train_repairs_dir: Optional[Path | str] = None,
                  validation_repairs_dir: Optional[Path | str] = None,
                  split: str = "test") -> dict:
    results_root = Path(results_root).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    freeze_payload = freeze.build_freeze(results_root, seeds=(1234, 2345, 3456))
    (out_dir / "FROZEN-2.6.json").write_text(
        json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")

    all_seeds = set()
    for run in report.load_runs(results_root, benchmark="hive-game-bench-v2"):
        seed = (run.get("settings") or {}).get("seed")
        if seed is None:
            continue
        if any(task["family"] in freeze.MEDIC_FAMILIES
               for task in report.summarize(run)["tasks"]):
            all_seeds.add(int(seed))
    split_map = {seed: _split_for_seed(seed) or split for seed in all_seeds}

    (out_dir / "exports").mkdir(parents=True, exist_ok=True)
    export.export_results(results_root, out_dir / "exports" / "generation.jsonl",
                          families=freeze.MEDIC_FAMILIES, split=split,
                          split_map=split_map)

    generation = _generation_summary(results_root)
    run_metas = _copy_runs(results_root, out_dir)
    if gate_dir is not None:
        _copy_gate(Path(gate_dir), out_dir)
    repairs = {}
    if train_repairs_dir is not None:
        _copy_repairs(Path(train_repairs_dir), out_dir, "repairs-train")
        repairs["train"] = _repair_summary(Path(train_repairs_dir))
    if validation_repairs_dir is not None:
        _copy_repairs(Path(validation_repairs_dir), out_dir,
                      "repairs-validation")
        repairs["validation"] = _repair_summary(
            Path(validation_repairs_dir))
    _stamp_repair_splits(out_dir)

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
    if "validation" not in generation:
        deviations.append(
            "No validation split is included; validation seeds 4100-4109 "
            "(or 4100-4104) still need to be generated.")
    test_seeds = (generation.get("test") or {}).get("seeds") or []
    if any(seed not in (1234, 2345, 3456) for seed in test_seeds):
        deviations.append(
            "Extra test seeds have generation rows but no teacher repair "
            "traces; they are evaluation-only.")

    (out_dir / "REPORT.md").write_text(
        _report_markdown(freeze_payload, gate, deviations,
                         generation, repairs), encoding="utf-8")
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
        "seeds": sorted(all_seeds),
        "splits": {
            name: sorted(seed for seed in all_seeds if split_map[seed] == name)
            for name in sorted(set(split_map.values()))
        },
        "runs": run_metas,
        "generation": generation,
        "repairs": repairs,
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
    ap.add_argument("--train-repairs-dir", default="")
    ap.add_argument("--validation-repairs-dir", default="")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    manifest = build_handoff(
        args.results, args.out,
        gate_dir=args.gate_dir or None,
        train_repairs_dir=args.train_repairs_dir or None,
        validation_repairs_dir=args.validation_repairs_dir or None,
        split=args.split)
    print(json.dumps({key: manifest[key] for key in
                      ("split", "seeds", "file_count", "deviations")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
