"""Export Game Bench artifacts to a stable JSONL contract.

This lane collects data; it does not train. The exporter is read-only and
keeps the model/runtime/checker identity on every row so downstream training
can filter and split without guessing.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from experiments.game_bench import report as report_lib


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _runtime(report: dict) -> dict:
    meta = report.get("model_meta") or {}
    return {
        "model": report.get("model") or meta.get("model"),
        "runtime": meta.get("runtime") or report.get("runtime"),
        "quant": meta.get("quant") or report.get("quant"),
        "benchmark": report.get("benchmark"),
        "checker_version": report.get("checker_version"),
        "environment": report.get("environment") or {},
        "settings": report.get("settings") or {},
        "base_url": report.get("base_url") or meta.get("base_url"),
    }


def rows_for_run(run_dir: Path | str) -> list[dict]:
    run = Path(run_dir)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    runtime = _runtime(report)
    rows = []
    for row in report.get("tasks") or []:
        tid = str(row.get("id") or "")
        html_path = run / tid / "index.html"
        html = html_path.read_text(encoding="utf-8") if html_path.is_file() else None
        details = row.get("check_details") or {}
        rows.append({
            **runtime,
            "run": run.name,
            "task_id": tid,
            "title": row.get("title"),
            "family": row.get("family"),
            "level": row.get("level"),
            "seed": (report.get("settings") or {}).get("seed"),
            "prompt_sha256": row.get("prompt_sha256"),
            "provided": row.get("provided") or [],
            "passed": row.get("passed"),
            "score": row.get("score"),
            "checks": row.get("checks") or {},
            "failed_checks": [key for key, value in (row.get("checks") or {}).items()
                              if not value],
            "failure_category": report_lib.failure_category(row),
            "page_errors": details.get("page_errors") or [],
            "console_errors": details.get("console_errors") or [],
            "check_details": details,
            "usage": row.get("usage") or {},
            "wall_s": row.get("wall_s"),
            "repair_turns": row.get("repair_turns") or 0,
            "screenshots": row.get("screenshots") or [],
            "html": html,
            "html_sha256": _sha_text(html) if html is not None else None,
        })
    return rows


def export_results(results_root: Path | str, out_path: Path | str,
                   benchmark: Optional[str] = "hive-game-bench-v2",
                   models: Optional[Iterable[str]] = None,
                   families: Optional[Iterable[str]] = None,
                   split: Optional[str] = None,
                   split_map: Optional[dict[int, str]] = None) -> dict:
    results = Path(results_root)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = report_lib.load_runs(results, benchmark=benchmark)
    wanted = {str(item) for item in (models or []) if str(item)}
    wanted_families = {str(item) for item in (families or []) if str(item)}
    rows = []
    used_runs = []
    for run in runs:
        run_rows = rows_for_run(Path(run["_path"]))
        if wanted:
            run_rows = [row for row in run_rows
                        if str(row.get("model")) in wanted]
        if wanted_families:
            run_rows = [row for row in run_rows
                        if str(row.get("family")) in wanted_families]
        if split_map or split:
            stamped = []
            for row in run_rows:
                row_split = None
                if split_map:
                    try:
                        row_split = split_map.get(int(row.get("seed")))
                    except (TypeError, ValueError):
                        row_split = None
                row_split = row_split or split
                if row_split:
                    row = {**row, "split": row_split}
                stamped.append(row)
            run_rows = stamped
        if run_rows:
            rows.extend(run_rows)
            used_runs.append(run["_name"])
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output": str(out),
        "benchmark": benchmark,
        "runs": used_runs,
        "filter_models": sorted(wanted) if wanted else None,
        "filter_families": sorted(wanted_families) if wanted_families else None,
        "split": split,
        "splits": {
            name: sorted({row.get("seed") for row in rows
                          if row.get("split") == name},
                         key=lambda value: (value is None, value))
            for name in sorted({str(row.get("split")) for row in rows
                                if row.get("split")})
        },
        "tasks": len(rows),
        "models": sorted({str(row.get("model")) for row in rows if row.get("model")}),
        "checker_versions": sorted({str(row.get("checker_version"))
                                    for row in rows if row.get("checker_version")}),
        "sha256": _sha_text(out.read_text(encoding="utf-8")),
    }
    manifest_path = out.with_suffix(out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="experiments/game_bench/results")
    ap.add_argument("--out", default="experiments/game_bench/results/export/game-bench.jsonl")
    ap.add_argument("--all", action="store_true",
                    help="include legacy v1 runs; default is v2 only")
    ap.add_argument("--model", default="",
                    help="comma-separated model labels to include")
    ap.add_argument("--family", default="",
                    help="comma-separated families to include")
    ap.add_argument("--split", default="",
                    help="split label to stamp on every row")
    args = ap.parse_args(argv)
    models = {item.strip() for item in args.model.split(",") if item.strip()}
    families = {item.strip() for item in args.family.split(",") if item.strip()}
    manifest = export_results(args.results, args.out,
                              benchmark=None if args.all else "hive-game-bench-v2",
                              models=models or None,
                              families=families or None,
                              split=args.split or None)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
