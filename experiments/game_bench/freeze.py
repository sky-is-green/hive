"""Freeze a benchmark checker version into a reproducible artifact.

The training lane needs a file that says exactly which artifacts, prompts,
hashes, and labels are locked. This module reads existing run reports, filters
to the requested families, and records every row plus a small summary.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from experiments.game_bench import report as report_lib

MEDIC_FAMILIES = ("brawler", "fighter", "platformer", "shmup")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build_freeze(results_root: Path | str,
                 benchmark: Optional[str] = "hive-game-bench-v2",
                 families: Iterable[str] = MEDIC_FAMILIES,
                 seeds: Optional[Iterable[int]] = None) -> dict:
    wanted = {str(item) for item in families}
    wanted_seeds = {int(item) for item in (seeds or [])}
    rows = []
    for run in report_lib.load_runs(results_root, benchmark=benchmark):
        seed = (run.get("settings") or {}).get("seed")
        if wanted_seeds and seed not in wanted_seeds:
            continue
        for task in report_lib.summarize(run)["tasks"]:
            if task["family"] not in wanted:
                continue
            html_path = Path(run["_path"]) / task["id"] / "index.html"
            if not html_path.is_file():
                raise FileNotFoundError(f"missing artifact: {html_path}")
            rows.append({
                "run": run["_name"],
                "seed": seed,
                "task_id": task["id"],
                "family": task["family"],
                "level": task["level"],
                "prompt_sha256": task.get("prompt_sha256"),
                "html_sha256": _sha256(html_path),
                "checker_version": run.get("checker_version"),
                "suite_version": run.get("suite_version"),
                "passed": bool(task.get("passed")),
                "score": task.get("score"),
                "failure_category": task.get("failure_category"),
                "checks": task.get("checks") or {},
            })
    rows.sort(key=lambda row: (str(row["run"]), str(row["task_id"])))
    by_level: dict[str, dict[str, int]] = {}
    failures = []
    for row in rows:
        level = by_level.setdefault(str(row["level"]), {"tasks": 0, "passed": 0})
        level["tasks"] += 1
        level["passed"] += 1 if row["passed"] else 0
        if not row["passed"]:
            failures.append({
                "run": row["run"],
                "task_id": row["task_id"],
                "family": row["family"],
                "level": row["level"],
                "failure_category": row.get("failure_category"),
                "failed_checks": [name for name, value
                                  in (row["checks"] or {}).items() if not value],
            })
    passed = sum(1 for row in rows if row["passed"])
    checkers = sorted({str(row["checker_version"]) for row in rows
                       if row["checker_version"]})
    suites = sorted({str(row["suite_version"]) for row in rows
                     if row["suite_version"]})
    return {
        "schema": "game_bench_freeze.v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "benchmark": benchmark,
        "checker_version": checkers[0] if len(checkers) == 1 else checkers,
        "suite_version": suites[0] if len(suites) == 1 else suites,
        "families": sorted({row["family"] for row in rows}),
        "summary": {
            "tasks": len(rows),
            "passed": passed,
            "failed": len(rows) - passed,
            "pass_rate": round(passed / len(rows), 4) if rows else None,
            "by_level": by_level,
            "failures": failures,
        },
        "rows": rows,
    }


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="experiments/game_bench/results")
    ap.add_argument("--out", default="experiments/game_bench/FROZEN-2.6.json")
    ap.add_argument("--families", default=",".join(MEDIC_FAMILIES))
    ap.add_argument("--seeds", default="1234,2345,3456",
                    help="comma-separated seeds; empty means all")
    ap.add_argument("--expect-passed", type=int, default=-1)
    args = ap.parse_args(argv)
    families = {item.strip() for item in args.families.split(",") if item.strip()}
    seeds = {int(item) for item in args.seeds.split(",") if item.strip()}
    payload = build_freeze(args.results, families=families,
                           seeds=seeds or None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    if args.expect_passed >= 0 and payload["summary"]["passed"] != args.expect_passed:
        print(f"expected {args.expect_passed} passes, got {payload['summary']['passed']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
