"""Aggregate Game Bench run reports without loading a model."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from collections import Counter
from typing import Iterable, Optional

CHECK_FAILURE = {
    "loads": "runtime/page-load",
    "canvas": "packaging/canvas",
    "api": "contract/api",
    "initial": "contract/state",
    "move": "input/movement",
    "action": "input/action",
    "effect": "mechanics/effect",
    "reset": "state/reset",
    "restart": "qa/restart",
    "spawn_safe": "state/spawn-safety",
    "animates": "rendering/animation",
    "no_errors": "runtime/page-errors",
    "no_external": "packaging/external",
}


def failure_category(row: dict) -> Optional[str]:
    """One primary failure category for the matrix.

    Check details are ordered by root cause: a syntax error is generation, not
    "everything failed"; a missing API explains the checks that could not run.
    """
    if row.get("passed"):
        return None
    error = str(row.get("error") or "")
    if "no HTML" in error:
        return "generation/no-html"
    if row.get("finish_reason") == "length" or "truncat" in error.lower():
        return "generation/truncation"
    details = row.get("check_details") or {}
    page_errors = " ".join(str(item) for item in details.get("page_errors") or [])
    if "Unexpected token" in page_errors or "SyntaxError" in page_errors:
        return "generation/syntax"
    checks = row.get("checks") or {}
    for key in ("loads", "no_errors", "api", "initial", "move", "action",
                "effect", "reset", "restart", "spawn_safe", "animates",
                "no_external"):
        if checks.get(key) is False:
            return CHECK_FAILURE.get(key, "other")
    return "infra/error" if error else "unknown"


def load_runs(root: Path | str, benchmark: str | None = None) -> list[dict]:
    """Load every ``results/*/report.json`` under *root*, newest first."""
    base = Path(root)
    runs: list[dict] = []
    if not base.is_dir():
        return runs
    for report_path in sorted(base.glob("*/report.json"), reverse=True):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if benchmark and report.get("benchmark") != benchmark:
            continue
        report["_path"] = str(report_path.parent)
        report["_name"] = report_path.parent.name
        runs.append(report)
    return runs


def summarize(run: dict) -> dict:
    tasks = []
    for row in run.get("tasks") or []:
        tid = str(row.get("id") or "")
        family = row.get("family") or (tid.rsplit("-", 1)[0] if "-" in tid else tid)
        level = row.get("level") or row.get("assistance") or "?"
        usage = row.get("usage") or {}
        tasks.append({
            "id": tid,
            "family": family,
            "level": level,
            "title": row.get("title"),
            "prompt_sha256": row.get("prompt_sha256"),
            "passed": row.get("passed"),
            "score": row.get("score"),
            "checks": row.get("checks") or {},
            "check_details": row.get("check_details") or {},
            "failed_checks": [key for key, value
                              in (row.get("checks") or {}).items() if not value],
            "failure_category": failure_category(row),
            "finish_reason": row.get("finish_reason"),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "wall_s": row.get("wall_s"),
            "repair_turns": row.get("repair_turns") or 0,
            "error": row.get("error"),
        })
    return {
        "name": run.get("_name"),
        "path": run.get("_path"),
        "benchmark": run.get("benchmark"),
        "checker_version": run.get("checker_version"),
        "environment": run.get("environment") or {},
        "model": run.get("model"),
        "started": run.get("started"),
        "settings": run.get("settings") or {},
        "seed": (run.get("settings") or {}).get("seed"),
        "summary": run.get("summary") or {},
        "tasks": tasks,
    }


def aggregate(runs: Iterable[dict]) -> dict:
    runs = list(runs)
    cells: dict[tuple, dict] = defaultdict(lambda: {
        "runs": 0, "tasks": 0, "passed": 0, "scores": [],
        "completion_tokens": 0, "wall_s": 0.0, "repairs": 0,
    })
    for run in runs:
        summary = summarize(run)
        for task in summary["tasks"]:
            key = (task["family"], task["level"], summary["model"] or "?",
                   summary.get("seed"))
            cell = cells[key]
            cell["tasks"] += 1
            cell["passed"] += 1 if task["passed"] else 0
            if isinstance(task["score"], (int, float)):
                cell["scores"].append(float(task["score"]))
            cell["completion_tokens"] += int(task["completion_tokens"] or 0)
            cell["wall_s"] += float(task["wall_s"] or 0.0)
            cell["repairs"] += int(task["repair_turns"] or 0)
    failures: Counter = Counter()
    for run in runs:
        summary = summarize(run)
        for task in summary["tasks"]:
            if task["failure_category"]:
                failures[(task["family"], task["level"],
                          task["failure_category"])] += 1
    rows = []
    matrix_cells: dict[tuple, dict] = defaultdict(lambda: {
        "seeds": [], "pass_rates": [], "mean_scores": [],
        "tasks": 0, "passed": 0, "tokens": 0, "wall_s": 0.0,
    })
    for (family, level, model, seed), cell in sorted(cells.items()):
        tasks = max(1, cell["tasks"])
        scores = cell["scores"]
        mean_score = round(sum(scores) / len(scores), 4) if scores else None
        pass_rate = round(cell["passed"] / tasks, 4)
        rows.append({
            "family": family,
            "level": level,
            "model": model,
            "seed": seed,
            "tasks": cell["tasks"],
            "passed": cell["passed"],
            "pass_rate": pass_rate,
            "mean_score": mean_score,
            "completion_tokens": cell["completion_tokens"],
            "wall_s": round(cell["wall_s"], 2),
            "repair_turns": cell["repairs"],
        })
        matrix = matrix_cells[(family, level, model)]
        matrix["seeds"].append(seed)
        matrix["pass_rates"].append(pass_rate)
        if mean_score is not None:
            matrix["mean_scores"].append(mean_score)
        matrix["tasks"] += cell["tasks"]
        matrix["passed"] += cell["passed"]
        matrix["tokens"] += cell["completion_tokens"]
        matrix["wall_s"] += cell["wall_s"]
    matrix_rows = []
    for (family, level, model), cell in sorted(matrix_cells.items()):
        tasks = max(1, cell["tasks"])
        prs = cell["pass_rates"]
        scores = cell["mean_scores"]
        matrix_rows.append({
            "family": family,
            "level": level,
            "model": model,
            "seeds": cell["seeds"],
            "tasks": cell["tasks"],
            "passed": cell["passed"],
            "pass_rate": round(cell["passed"] / tasks, 4),
            "mean_seed_pass_rate": round(sum(prs) / len(prs), 4) if prs else None,
            "pass_rate_sd": round(statistics.pstdev(prs), 4) if len(prs) > 1 else None,
            "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
            "score_sd": round(statistics.pstdev(scores), 4) if len(scores) > 1 else None,
            "completion_tokens": cell["tokens"],
            "wall_s": round(cell["wall_s"], 2),
        })
    failure_rows = [
        {"family": family, "level": level, "category": category,
         "count": count}
        for (family, level, category), count in sorted(failures.items())
    ]
    return {"runs": len(list(runs)), "cells": rows,
            "matrix": matrix_rows, "failures": failure_rows}


def discipline(runs: Iterable[dict]) -> dict:
    """Summarize contract-backed discipline evidence across runs.

    Restart/reset and keyboard input are required by the briefs. Frame rate is
    recorded but not a pass gate; the briefs do not promise one.
    """
    cells: dict[tuple, dict] = defaultdict(lambda: {
        "tasks": 0, "keyboard": 0, "qa": 0, "packaging": 0,
        "fps": [],
    })
    for run in runs:
        summary = summarize(run)
        for task in summary["tasks"]:
            key = (task["family"], task["level"], summary["model"] or "?")
            cell = cells[key]
            checks = task["checks"]
            details = task["check_details"] or {}
            cell["tasks"] += 1
            cell["keyboard"] += 1 if (
                checks.get("action") and checks.get("move", True)) else 0
            cell["qa"] += 1 if (
                checks.get("restart") and checks.get("reset")) else 0
            cell["packaging"] += 1 if checks.get("no_external") else 0
            fps = (details.get("performance") or {}).get("fps")
            if isinstance(fps, (int, float)) and fps > 0:
                cell["fps"].append(float(fps))
    rows = []
    for (family, level, model), cell in sorted(cells.items()):
        tasks = max(1, cell["tasks"])
        fps = cell["fps"]
        rows.append({
            "family": family, "level": level, "model": model,
            "tasks": cell["tasks"],
            "keyboard_rate": round(cell["keyboard"] / tasks, 3),
            "qa_rate": round(cell["qa"] / tasks, 3),
            "packaging_rate": round(cell["packaging"] / tasks, 3),
            "fps_mean": round(sum(fps) / len(fps), 1) if fps else None,
            "fps_min": round(min(fps), 1) if fps else None,
        })
    return {"rows": rows}


def compare(runs: Iterable[dict]) -> dict:
    """Pivot across-seed results by family/level with one column per model."""
    agg = aggregate(runs)
    models = sorted({row["model"] for row in agg["matrix"]})
    rows: dict[tuple, dict] = {}
    for cell in agg["matrix"]:
        key = (cell["family"], cell["level"])
        row = rows.setdefault(key, {"family": cell["family"],
                                    "level": cell["level"], "models": {}})
        row["models"][cell["model"]] = {
            "pass_rate": cell["pass_rate"],
            "mean_score": cell["mean_score"],
            "tasks": cell["tasks"],
            "seeds": cell["seeds"],
        }
    return {"models": models,
            "rows": [rows[key] for key in sorted(rows)]}


def compare_markdown(payload: dict) -> str:
    models = payload.get("models") or []
    header = "| family | level | " + " | ".join(models) + " |"
    divider = "|---|---|" + "|".join("---:" for _ in models) + "|"
    lines = [
        "# Game Bench model comparison",
        "",
        "Cells are pass rate (mean score).",
        "",
        header,
        divider,
    ]
    for row in payload.get("rows") or []:
        cells = []
        for model in models:
            item = (row.get("models") or {}).get(model)
            if not item:
                cells.append("—")
            else:
                cells.append(f"{item['pass_rate']:.2f} ({item['mean_score']})")
        lines.append(f"| {row['family']} | {row['level']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def discipline_markdown(payload: dict) -> str:
    lines = [
        "# Game Bench discipline summary",
        "",
        "Keyboard and QA are contract-backed. Frame rate is diagnostic only.",
        "",
        "| family | level | model | tasks | keyboard | QA | packaging | mean fps | min fps |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload.get("rows") or []:
        lines.append(
            f"| {row['family']} | {row['level']} | {row['model']} | "
            f"{row['tasks']} | {row['keyboard_rate']:.2f} | "
            f"{row['qa_rate']:.2f} | {row['packaging_rate']:.2f} | "
            f"{row['fps_mean'] if row['fps_mean'] is not None else '—'} | "
            f"{row['fps_min'] if row['fps_min'] is not None else '—'} |"
        )
    return "\n".join(lines) + "\n"


def markdown(agg: dict) -> str:
    lines = [
        "# Game Bench aggregate",
        "",
        f"Runs: {agg.get('runs', 0)}",
        "",
        "## Per seed",
        "",
        "| family | level | model | seed | tasks | pass | pass rate | mean score | tokens | wall s | repairs |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in agg.get("cells") or []:
        lines.append(
            f"| {row['family']} | {row['level']} | {row['model']} | "
            f"{row.get('seed') if row.get('seed') is not None else '—'} | "
            f"{row['tasks']} | {row['passed']} | {row['pass_rate']:.2f} | "
            f"{row['mean_score'] if row['mean_score'] is not None else '—'} | "
            f"{row['completion_tokens']} | {row['wall_s']} | {row['repair_turns']} |"
        )
    matrix = agg.get("matrix") or []
    if matrix:
        lines += ["", "## Across seeds", "",
                  "| family | level | model | seeds | tasks | pass | pass rate | mean seed rate | rate sd | mean score | score sd |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in matrix:
            lines.append(
                f"| {row['family']} | {row['level']} | {row['model']} | "
                f"{','.join(str(s) for s in row['seeds'])} | {row['tasks']} | "
                f"{row['passed']} | {row['pass_rate']:.2f} | "
                f"{row['mean_seed_pass_rate'] if row['mean_seed_pass_rate'] is not None else '—'} | "
                f"{row['pass_rate_sd'] if row['pass_rate_sd'] is not None else '—'} | "
                f"{row['mean_score'] if row['mean_score'] is not None else '—'} | "
                f"{row['score_sd'] if row['score_sd'] is not None else '—'} |"
            )
    failures = agg.get("failures") or []
    if failures:
        lines += ["", "## Failure taxonomy", "",
                  "| family | level | category | count |",
                  "|---|---|---|---:|"]
        for row in failures:
            lines.append(f"| {row['family']} | {row['level']} | "
                         f"{row['category']} | {row['count']} |")
    return "\n".join(lines) + "\n"


def find_run(runs: Iterable[dict], name: str) -> Optional[dict]:
    for run in runs:
        if run.get("_name") == name:
            return run
    return None
