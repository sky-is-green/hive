#!/usr/bin/env python3
"""Hive game battery: generate a single-file browser game, then check it.

The model gets one attempt per task. The artifact is a self-contained
``index.html``; ``experiments/game_bench/checker.py`` opens it in Chromium,
drives the keyboard, and reads the page's ``window.__hive`` state.

Run with a llama-server already listening (see
``scripts/run-game-bench.sh`` for the Facet/Loom launch used here).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.game_bench.checker import check_game  # noqa: E402

HERE = Path(__file__).resolve().parent
SYSTEM = (
    "You are a senior game developer. You build small, polished browser games "
    "in one self-contained HTML file. Follow the user's output contract exactly."
)


def extract_html(text: str) -> str | None:
    m = re.search(r"```(?:html)?\s*(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1)
    low = text.lower()
    starts = [i for i in (low.find("<!doctype"), low.find("<html")) if i >= 0]
    if not starts:
        return None
    text = text[min(starts):]
    end = text.lower().rfind("</html>")
    if end >= 0:
        text = text[: end + len("</html>")]
    return text.strip() + "\n"


def post_chat(url: str, payload: dict[str, Any], timeout: float, retries: int = 2) -> tuple[dict, float]:
    last: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json(), time.time() - t0
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"chat request failed: {last}")


def load_tasks(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    for task in tasks:
        task["prompt"] = (path.parent / "tasks" / task["prompt_file"]).read_text(encoding="utf-8")
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="facet")
    ap.add_argument("--tasks", default="", help="comma-separated task ids; empty = all")
    ap.add_argument("--out", default="", help="output directory; default results/<timestamp>")
    ap.add_argument("--max-tokens", type=int, default=0, help="override per-task max_tokens")
    ap.add_argument("--temperature", type=float, default=-1.0, help="override per-task temperature")
    ap.add_argument("--thinking", default="high", choices=["high", "off"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    tasks = load_tasks(HERE / "tasks.json")
    if args.tasks:
        wanted = {x.strip() for x in args.tasks.split(",") if x.strip()}
        tasks = [t for t in tasks if t["id"] in wanted]
        if not tasks:
            raise SystemExit(f"no matching tasks: {sorted(wanted)}")

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (Path(args.out) if args.out else HERE / "results" / f"{stamp}-{args.model}").resolve()
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "benchmark": "hive-game-bench-v1",
        "model": args.model,
        "base_url": args.base_url,
        "settings": {
            "thinking": args.thinking,
            "seed": args.seed,
            "max_tokens_override": args.max_tokens or None,
            "temperature_override": args.temperature if args.temperature >= 0 else None,
        },
        "started": stamp,
        "tasks": [],
    }

    for task in tasks:
        tid = task["id"]
        tdir = out / tid
        tdir.mkdir(parents=True, exist_ok=True)
        max_tokens = args.max_tokens or int(task.get("max_tokens", 24576))
        temperature = args.temperature if args.temperature >= 0 else float(task.get("temperature", 0.7))
        effort = "high" if args.thinking == "high" else "off"
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": task["prompt"]},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 20,
            "seed": args.seed,
            "chat_template_kwargs": {
                "reasoning_effort": effort,
                "enable_thinking": args.thinking == "high",
            },
        }
        print(f"=== {tid} ({task['title']}) max_tokens={max_tokens} temp={temperature} thinking={args.thinking}", flush=True)
        row: dict[str, Any] = {
            "id": tid,
            "title": task["title"],
            "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest(),
            "settings": {"max_tokens": max_tokens, "temperature": temperature, "thinking": args.thinking, "seed": args.seed},
        }
        try:
            data, wall = post_chat(args.base_url, payload, args.timeout)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message", {}) or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = data.get("usage", {}) or {}
            (tdir / "response.txt").write_text(content, encoding="utf-8")
            if reasoning:
                (tdir / "reasoning.txt").write_text(reasoning, encoding="utf-8")
            html = extract_html(content)
            row.update({
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "wall_s": round(wall, 2),
                "response_chars": len(content),
            })
            if not html:
                row.update({"passed": False, "score": 0.0, "error": "no HTML found in response"})
                print(f"  FAIL no HTML ({len(content)} chars)", flush=True)
            else:
                (tdir / "index.html").write_text(html, encoding="utf-8")
                row["html_bytes"] = len(html.encode())
                row["html_sha256"] = hashlib.sha256(html.encode()).hexdigest()
                if args.no_check:
                    row.update({"passed": None, "score": None})
                else:
                    rec = check_game(tdir / "index.html", task, tdir)
                    row.update({
                        "passed": rec["passed"],
                        "score": rec["score"],
                        "checks": rec["checks"],
                        "check_details": rec["details"],
                        "screenshots": [Path(p).name for p in rec["screenshots"]],
                    })
                    print(f"  {'PASS' if rec['passed'] else 'FAIL'} score={rec['score']} {rec['checks']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            row.update({"passed": False, "score": 0.0, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  ERROR {type(exc).__name__}: {exc}", flush=True)
        report["tasks"].append(row)

    total = len(report["tasks"])
    passed = sum(1 for r in report["tasks"] if r.get("passed"))
    scores = [float(r["score"]) for r in report["tasks"] if isinstance(r.get("score"), (int, float))]
    report["summary"] = {
        "passed": passed,
        "total": total,
        "mean_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Hive game bench — {stamp}",
        "",
        f"Model: `{args.model}` · thinking `{args.thinking}` · seed `{args.seed}`",
        "",
        "| task | pass | score | checks |",
        "|---|---:|---:|---|",
    ]
    for r in report["tasks"]:
        checks = r.get("checks") or {}
        ok = ", ".join(k for k, v in checks.items() if v)
        bad = ", ".join(k for k, v in checks.items() if not v)
        cell = ok + (f"; **missing:** {bad}" if bad else "")
        lines.append(f"| {r['id']} | {'yes' if r.get('passed') else 'no'} | {r.get('score')} | {cell} |")
    lines += ["", f"Artifacts: `{out}`"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    print("out:", out)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
