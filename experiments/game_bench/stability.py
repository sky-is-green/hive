"""Repeat the deterministic checks on existing artifacts.

A benchmark label is only useful if the same artifact produces the same
record. This module runs the checker N times on each task in a run and reports
which checks (or the overall pass) changed.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Optional

from experiments.game_bench.checker import CHECKER_VERSION, check_game
from experiments.game_bench.suite import load_suite


def unstable_checks(records: Iterable[dict]) -> list[str]:
    rows = list(records)
    if not rows:
        return []
    names = set(rows[0].get("checks") or {})
    for row in rows[1:]:
        names &= set(row.get("checks") or {})
    return sorted(name for name in names
                  if len({bool((row.get("checks") or {}).get(name)) for row in rows}) > 1)


def audit_run(run: Path | str, repeat: int = 3,
              suite_root: Optional[Path | str] = None) -> dict:
    run = Path(run).resolve()
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    suite = load_suite(suite_root) if suite_root else load_suite()
    specs = {task.id: task.to_spec() for task in suite.tasks()}
    rows = []
    for task_row in report.get("tasks") or []:
        tid = str(task_row.get("id") or "")
        spec = specs.get(tid)
        html = run / tid / "index.html"
        if spec is None or not html.is_file():
            rows.append({"task_id": tid, "status": "missing",
                         "unstable": [], "passed": []})
            continue
        records = []
        for _ in range(max(1, int(repeat))):
            out = Path(tempfile.mkdtemp(prefix="game-stability-"))
            try:
                records.append(check_game(html, spec, out))
            finally:
                shutil.rmtree(out, ignore_errors=True)
        unstable = unstable_checks(records)
        passes = [bool(record.get("passed")) for record in records]
        rows.append({
            "task_id": tid,
            "status": "unstable" if unstable or len(set(passes)) > 1 else "stable",
            "unstable": unstable,
            "passed": passes,
            "checks": [record.get("checks") for record in records],
            "failure_category": [record.get("failure_category") for record in records],
        })
    payload = {
        "run": str(run),
        "checker_version": CHECKER_VERSION,
        "repeat": max(1, int(repeat)),
        "tasks": rows,
        "unstable_tasks": [row["task_id"] for row in rows
                           if row["status"] == "unstable"],
    }
    (run / "stability.json").write_text(json.dumps(payload, indent=2) + "\n",
                                        encoding="utf-8")
    return payload
