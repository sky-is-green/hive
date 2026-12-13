"""Command line for the frozen Game Bench suite.

Examples::

    python -m experiments.game_bench.cli list
    python -m experiments.game_bench.cli validate
    python -m experiments.game_bench.cli manifest --out /tmp/suite.json
    python -m experiments.game_bench.cli run --family brawler --level a0 --dry-run
    python -m experiments.game_bench.cli run --family brawler --level a1 --seed 1234
    python -m experiments.game_bench.cli report --markdown
    python -m experiments.game_bench.cli serve --port 8180
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from experiments.game_bench import report as report_lib
from experiments.game_bench import run as runner
from experiments.game_bench.suite import SuiteError, load_suite

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def _suite():
    try:
        suite = load_suite()
    except SuiteError as exc:
        print(f"game-bench: {exc}", file=sys.stderr)
        raise SystemExit(2)
    errors = suite.validate()
    if errors:
        print("game-bench: suite validation failed", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        raise SystemExit(1)
    return suite


def cmd_list(args: argparse.Namespace) -> int:
    suite = _suite()
    if args.json:
        print(json.dumps(suite.manifest(), indent=2))
        return 0
    print(f"suite v{suite.manifest()['suite_version']} · {len(suite.tasks())} tasks")
    for family in suite.families.values():
        print(f"\n{family.name}: {family.title}")
        for task in family.tasks.values():
            print(f"  {task.level}  {task.id:<18} {task.title}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    suite = _suite()
    print(f"ok: {len(suite.tasks())} tasks across {len(suite.families)} families")
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    suite = _suite()
    payload = json.dumps(suite.manifest(), indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
        print(args.out)
    else:
        print(payload, end="")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    suite = _suite()
    selected = suite.select(family=args.family or None,
                            level=args.level or None,
                            task_id=args.task or None)
    if not selected:
        print("game-bench: no matching tasks", file=sys.stderr)
        return 2
    argv = ["--suite"]
    if args.family:
        argv += ["--family", args.family]
    if args.families:
        argv += ["--families", args.families]
    if args.level:
        argv += ["--level", args.level]
    if args.task:
        argv += ["--task", args.task]
    if args.dry_run:
        argv.append("--dry-run")
    for flag, value in (
        ("--seed", args.seed), ("--repairs", args.repairs),
        ("--out", args.out), ("--base-url", args.base_url),
        ("--model", args.model), ("--runtime", args.runtime),
        ("--quant", args.quant), ("--max-tokens", args.max_tokens),
        ("--temperature", args.temperature), ("--thinking", args.thinking),
        ("--reasoning-effort", args.reasoning_effort),
        ("--timeout", args.timeout),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if args.no_check:
        argv.append("--no-check")
    return runner.main(argv)


def cmd_recheck(args: argparse.Namespace) -> int:
    from experiments.game_bench import recheck
    argv = ["--run", args.run]
    if not args.legacy:
        argv.append("--suite")
    return recheck.main(argv)


def cmd_stability(args: argparse.Namespace) -> int:
    from experiments.game_bench.stability import audit_run

    payload = audit_run(args.run, repeat=args.repeat)
    print(json.dumps({
        "run": payload["run"],
        "checker_version": payload["checker_version"],
        "repeat": payload["repeat"],
        "unstable_tasks": payload["unstable_tasks"],
    }, indent=2))
    return 0 if not payload["unstable_tasks"] else 1


def cmd_rubric(args: argparse.Namespace) -> int:
    if args.report:
        from experiments.game_bench import rubric
        return rubric.main(["--report", "--results", args.results])
    if not (args.run and args.task and args.reviewer):
        print("game-bench: rubric needs --run, --task, --reviewer", file=sys.stderr)
        return 2
    from experiments.game_bench import rubric
    return rubric.main([
        "--run", args.run, "--task", args.task, "--reviewer", args.reviewer,
        "--scores", args.scores, "--notes", args.notes,
    ])


def cmd_export(args: argparse.Namespace) -> int:
    from experiments.game_bench import export
    argv = ["--results", args.results, "--out", args.out]
    if args.all:
        argv.append("--all")
    if args.model:
        argv += ["--model", args.model]
    if args.family:
        argv += ["--family", args.family]
    if args.split:
        argv += ["--split", args.split]
    return export.main(argv)


def cmd_report(args: argparse.Namespace) -> int:
    runs = report_lib.load_runs(
        args.results, benchmark=None if args.all else "hive-game-bench-v2")
    agg = report_lib.aggregate(runs)
    if args.json:
        print(json.dumps(agg, indent=2))
    else:
        print(report_lib.markdown(agg), end="")
    if args.out:
        Path(args.out).write_text(
            json.dumps(agg, indent=2) + "\n" if args.json
            else report_lib.markdown(agg), encoding="utf-8")
    return 0


def cmd_handoff(args: argparse.Namespace) -> int:
    from experiments.game_bench import handoff
    return handoff.main([
        "--results", args.results, "--out", args.out,
        "--gate-dir", args.gate_dir,
        "--train-repairs-dir", args.train_repairs_dir,
        "--validation-repairs-dir", args.validation_repairs_dir,
        "--split", args.split,
    ])


def cmd_medic(args: argparse.Namespace) -> int:
    from experiments.game_bench import medic
    argv = [
        "--results", args.results, "--out", args.out,
        "--base-url", args.base_url, "--teacher-model", args.teacher_model,
        "--temperature", str(args.temperature),
        "--teacher-seed", str(args.teacher_seed),
        "--max-tokens", str(args.max_tokens),
        "--max-attempts", str(args.max_attempts),
    ]
    if args.run:
        argv += ["--run", args.run]
    if args.task:
        argv += ["--task", args.task]
    return medic.main(argv)


def cmd_freeze(args: argparse.Namespace) -> int:
    from experiments.game_bench import freeze
    argv = ["--results", args.results, "--out", args.out,
            "--families", args.families, "--seeds", args.seeds]
    if args.expect_passed >= 0:
        argv += ["--expect-passed", str(args.expect_passed)]
    return freeze.main(argv)


def cmd_compare(args: argparse.Namespace) -> int:
    runs = report_lib.load_runs(
        args.results, benchmark=None if args.all else "hive-game-bench-v2")
    payload = report_lib.compare(runs)
    print(json.dumps(payload, indent=2) if args.json
          else report_lib.compare_markdown(payload), end="")
    return 0


def cmd_discipline(args: argparse.Namespace) -> int:
    runs = report_lib.load_runs(
        args.results, benchmark=None if args.all else "hive-game-bench-v2")
    payload = report_lib.discipline(runs)
    print(json.dumps(payload, indent=2) if args.json
          else report_lib.discipline_markdown(payload), end="")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from experiments.game_bench import gui
    return gui.main(["--host", args.host, "--port", str(args.port),
                     "--results", args.results])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m experiments.game_bench.cli", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list families, levels, and tasks")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("validate", help="validate the frozen task suite")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("manifest", help="print or write the frozen suite manifest")
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("run", help="generate and check suite tasks")
    p.add_argument("--family", default="",
                   help="brawler/fighter/narrative/platformer/puzzle/shmup")
    p.add_argument("--families", default="",
                   help="comma-separated family filter")
    p.add_argument("--level", default="", help="assistance level (A0/A1)")
    p.add_argument("--task", default="", help="one task id")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--repairs", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--base-url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--runtime", default=None,
                   help="serving runtime label, e.g. llama.cpp-b1234")
    p.add_argument("--quant", default=None,
                   help="weight quantization label, e.g. PTQ1_0")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--thinking", default=None, choices=("high", "off"))
    p.add_argument("--reasoning-effort", default=None,
                   choices=("xhigh", "high", "medium", "low", "off"))
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--no-check", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("recheck", help="re-run Chromium checks on an existing run")
    p.add_argument("--run", required=True)
    p.add_argument("--legacy", action="store_true",
                   help="use tasks.json instead of the frozen suite")
    p.set_defaults(func=cmd_recheck)

    p = sub.add_parser("stability", help="repeat checks on one run and report unstable labels")
    p.add_argument("--run", required=True)
    p.add_argument("--repeat", type=int, default=3)
    p.set_defaults(func=cmd_stability)

    p = sub.add_parser("rubric", help="score or report human rubric values")
    p.add_argument("--run", default="")
    p.add_argument("--task", default="")
    p.add_argument("--reviewer", default="")
    p.add_argument("--scores", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--report", action="store_true")
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(func=cmd_rubric)

    p = sub.add_parser("export", help="export run artifacts to JSONL")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--out", default=str(RESULTS / "export" / "game-bench.jsonl"))
    p.add_argument("--all", action="store_true",
                   help="include legacy v1 runs")
    p.add_argument("--model", default="",
                   help="comma-separated model labels to include")
    p.add_argument("--family", default="",
                   help="comma-separated families to include")
    p.add_argument("--split", default="",
                   help="split label to stamp on every row")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("report", help="aggregate existing run reports")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--all", action="store_true",
                   help="include legacy v1 runs; default is the frozen v2 suite")
    p.add_argument("--json", action="store_true")
    p.add_argument("--markdown", action="store_true",
                   help="markdown is the default; kept for explicit scripts")
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("handoff", help="assemble the Game Medic handoff directory")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--out", required=True)
    p.add_argument("--gate-dir", default="")
    p.add_argument("--train-repairs-dir", default="")
    p.add_argument("--validation-repairs-dir", default="")
    p.add_argument("--split", default="test")
    p.set_defaults(func=cmd_handoff)

    p = sub.add_parser("medic", help="run the Game Medic teacher repair contract")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--out", required=True)
    p.add_argument("--base-url",
                   default="http://127.0.0.1:8080/v1/chat/completions")
    p.add_argument("--teacher-model", default="facet")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--teacher-seed", type=int, default=7001)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--run", default="")
    p.add_argument("--task", default="")
    p.set_defaults(func=cmd_medic)

    p = sub.add_parser("freeze", help="write a checker-version freeze artifact")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--out", default="experiments/game_bench/FROZEN-2.6.json")
    p.add_argument("--families", default="brawler,fighter,platformer,shmup")
    p.add_argument("--seeds", default="1234,2345,3456",
                   help="comma-separated seeds; empty means all")
    p.add_argument("--expect-passed", type=int, default=-1)
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("compare", help="pivot family/level results by model")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--all", action="store_true",
                   help="include legacy v1 runs")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("discipline", help="summarize keyboard, QA, packaging, and fps")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--all", action="store_true",
                   help="include legacy v1 runs")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_discipline)

    p = sub.add_parser("serve", help="run the local read-only GUI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8180)
    p.add_argument("--results", default=str(RESULTS))
    p.set_defaults(func=cmd_serve)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
