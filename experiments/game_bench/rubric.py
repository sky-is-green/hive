"""Human rubric scoring for Game Bench artifacts.

Deterministic checks decide playability. This module records the separate
human judgment of design, mechanics, level, art, UI, and QA on a 0–3 scale.
It never replaces the checker and never feeds an LLM judge into the evidence
path.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from experiments.game_bench import report as report_lib

DISCIPLINES = ("design", "mechanics", "level", "art", "ui", "qa")
ANCHORS = {
    0: "absent/broken",
    1: "present but shallow",
    2: "clear and working",
    3: "polished and deliberate",
}
_REVIEWER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _score_path(run: Path, task_id: str, reviewer: str) -> Path:
    return run / task_id / f"rubric-{reviewer}.json"


def _validate_reviewer(reviewer: str) -> str:
    text = str(reviewer or "").strip()
    if not _REVIEWER.match(text):
        raise ValueError("reviewer must be 1-64 letters, digits, '.', '_' or '-'")
    return text


def save_score(run: Path | str, task_id: str, reviewer: str,
               scores: dict[str, int], notes: str = "") -> dict:
    run = Path(run).resolve()
    reviewer = _validate_reviewer(reviewer)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    row = next((item for item in report.get("tasks") or []
                if item.get("id") == task_id), None)
    if row is None:
        raise ValueError(f"no such task in run: {task_id}")
    if not (run / task_id / "index.html").is_file():
        raise ValueError(f"no artifact for task: {task_id}")
    clean: dict[str, int] = {}
    for name in DISCIPLINES:
        if name not in scores:
            raise ValueError(f"missing discipline: {name}")
        value = int(scores[name])
        if value not in (0, 1, 2, 3):
            raise ValueError(f"{name} score must be 0-3")
        clean[name] = value
    payload = {
        "task_id": task_id,
        "family": row.get("family"),
        "level": row.get("level"),
        "seed": (report.get("settings") or {}).get("seed"),
        "model": report.get("model"),
        "reviewer": reviewer,
        "scores": clean,
        "notes": str(notes or "").strip()[:2000],
        "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path = _score_path(run, task_id, reviewer)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def interactive_score(run: Path | str, task_id: str, reviewer: str,
                      input_fn=input) -> dict:
    run = Path(run)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    row = next((item for item in report.get("tasks") or []
                if item.get("id") == task_id), None)
    if row is None:
        raise ValueError(f"no such task in run: {task_id}")
    print(f"task: {task_id}  {row.get('family')}/{row.get('level')}  "
          f"model={report.get('model')}")
    print("0 absent/broken · 1 shallow · 2 clear · 3 polished")
    scores = {}
    for name in DISCIPLINES:
        while True:
            raw = input_fn(f"{name} [0-3]: ").strip()
            try:
                value = int(raw)
            except ValueError:
                print("enter 0, 1, 2, or 3")
                continue
            if value not in (0, 1, 2, 3):
                print("enter 0, 1, 2, or 3")
                continue
            scores[name] = value
            break
    notes = input_fn("notes (optional): ").strip()
    return save_score(run, task_id, reviewer, scores, notes)


def _rubric_files(run: Path, task_id: str) -> list[Path]:
    return sorted((run / task_id).glob("rubric-*.json"))


def aggregate_scores(results_root: Path | str,
                     benchmark: Optional[str] = "hive-game-bench-v2") -> dict:
    results = Path(results_root)
    rows = []
    for run in report_lib.load_runs(results, benchmark=benchmark):
        run_path = Path(run["_path"])
        report = json.loads((run_path / "report.json").read_text(encoding="utf-8"))
        for task in report.get("tasks") or []:
            tid = str(task.get("id") or "")
            files = _rubric_files(run_path, tid)
            scores = []
            for path in files:
                try:
                    scores.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
            if not scores:
                continue
            rows.append({
                "run": run_path.name,
                "task_id": tid,
                "family": task.get("family"),
                "level": task.get("level"),
                "seed": (report.get("settings") or {}).get("seed"),
                "model": report.get("model"),
                "reviewers": [item.get("reviewer") for item in scores],
                "scores": scores,
            })
    grouped: dict[tuple, dict] = {}
    for row in rows:
        key = (row["family"], row["level"], row["model"])
        cell = grouped.setdefault(key, {
            "family": row["family"], "level": row["level"],
            "model": row["model"], "tasks": 0, "reviewers": set(),
            "means": {name: [] for name in DISCIPLINES},
        })
        cell["tasks"] += 1
        for item in row["scores"]:
            cell["reviewers"].add(item.get("reviewer"))
        for name in DISCIPLINES:
            values = [item["scores"].get(name) for item in row["scores"]
                      if isinstance(item.get("scores", {}).get(name), int)]
            if values:
                cell["means"][name].append(sum(values) / len(values))
    summary = []
    for cell in grouped.values():
        summary.append({
            "family": cell["family"],
            "level": cell["level"],
            "model": cell["model"],
            "tasks": cell["tasks"],
            "reviewers": sorted(str(item) for item in cell["reviewers"]),
            "mean": {name: round(sum(values) / len(values), 3)
                     for name, values in cell["means"].items() if values},
        })
    # Inter-rater agreement: exact match rate and mean absolute difference on
    # tasks with more than one reviewer.
    exact = total = 0
    diffs = []
    for row in rows:
        if len(row["scores"]) < 2:
            continue
        for a_index in range(len(row["scores"])):
            for b_index in range(a_index + 1, len(row["scores"])):
                for name in DISCIPLINES:
                    a = row["scores"][a_index].get("scores", {}).get(name)
                    b = row["scores"][b_index].get("scores", {}).get(name)
                    if isinstance(a, int) and isinstance(b, int):
                        total += 1
                        exact += 1 if a == b else 0
                        diffs.append(abs(a - b))
    agreement = {
        "pairs": total,
        "exact_rate": round(exact / total, 3) if total else None,
        "mean_abs_diff": round(sum(diffs) / len(diffs), 3) if diffs else None,
    }
    return {"scored_tasks": len(rows), "summary": summary,
            "agreement": agreement}


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--scores", default="",
                    help="comma-separated 0-3 scores in discipline order")
    ap.add_argument("--notes", default="")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--results", default="experiments/game_bench/results")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.report:
        payload = aggregate_scores(args.results)
        print(json.dumps(payload, indent=2) if args.json
              else json.dumps(payload, indent=2))
        return 0
    if not args.run or not args.task or not args.reviewer:
        print("rubric: --run, --task, --reviewer are required (or --report)")
        return 2
    if args.scores:
        values = [int(item) for item in args.scores.split(",") if item.strip()]
        if len(values) != len(DISCIPLINES):
            print(f"rubric: need {len(DISCIPLINES)} scores")
            return 2
        payload = save_score(args.run, args.task, args.reviewer,
                             dict(zip(DISCIPLINES, values)), args.notes)
    else:
        payload = interactive_score(args.run, args.task, args.reviewer)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
