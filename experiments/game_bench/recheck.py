#!/usr/bin/env python3
"""Re-run the Chromium checks for an existing game-bench run.

Useful when the checker is fixed but the generated artifacts are still valid.
The previous report is kept as ``report.pre-recheck.json``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from experiments.game_bench.checker import CHECKER_VERSION, check_game
from experiments.game_bench.run import load_tasks

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing report.json")
    ap.add_argument("--suite", action="store_true",
                    help="use the frozen v2 suite task specs")
    args = ap.parse_args(argv)
    run = Path(args.run).resolve()
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if args.suite:
        from experiments.game_bench.suite import load_suite

        specs = {t.id: t.to_spec() for t in load_suite().tasks()}
    else:
        specs = {t["id"]: t for t in load_tasks(HERE / "tasks.json")}

    if not (run / "report.pre-recheck.json").exists():
        (run / "report.pre-recheck.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for row in report["tasks"]:
        tid = row["id"]
        html = run / tid / "index.html"
        spec = specs.get(tid)
        if not html.exists() or spec is None:
            continue
        old = {"passed": row.get("passed"), "score": row.get("score")}
        rec = check_game(html, spec, run / tid / "recheck")
        row.update({
            "passed": rec["passed"],
            "score": rec["score"],
            "checks": rec["checks"],
            "check_details": rec["details"],
            "screenshots": [Path(p).name for p in rec["screenshots"]],
            "checker": CHECKER_VERSION,
        })
        if old["passed"] != rec["passed"]:
            row.setdefault("notes", []).append(
                f"rechecked with checker {CHECKER_VERSION}: was passed={old['passed']} "
                f"score={old['score']}, now passed={rec['passed']} score={rec['score']}"
            )
        print(f"{tid}: {'PASS' if rec['passed'] else 'FAIL'} {rec['score']}")

    total = len(report["tasks"])
    passed = sum(1 for r in report["tasks"] if r.get("passed"))
    scores = [float(r["score"]) for r in report["tasks"] if isinstance(r.get("score"), (int, float))]
    report["summary"] = {"passed": passed, "total": total, "mean_score": round(sum(scores) / len(scores), 4) if scores else 0.0}
    report["checker_version"] = CHECKER_VERSION
    report["rechecked"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Hive game bench — {report.get('started', '')}",
        "",
        f"Model: `{report.get('model')}` · rechecked with checker v2",
        "",
        "| task | pass | score | checks |",
        "|---|---:|---:|---|",
    ]
    for r in report["tasks"]:
        checks = r.get("checks") or {}
        ok = ", ".join(k for k, v in checks.items() if v)
        bad = ", ".join(k for k, v in checks.items() if not v)
        lines.append(f"| {r['id']} | {'yes' if r.get('passed') else 'no'} | {r.get('score')} | {ok}{'; **missing:** ' + bad if bad else ''} |")
    lines += ["", f"Artifacts: `{run}`"]
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
