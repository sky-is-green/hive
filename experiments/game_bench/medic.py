"""Game Medic teacher repair contract, v1.

This module does not train. It sends a failing artifact and its checker evidence
to a teacher model, applies exact search/replace patches, rechecks the result,
and records every attempt. It is the data-collection side of the Game Medic
handoff.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from experiments.game_bench.checker import CHECKER_VERSION, check_game
from experiments.game_bench.report import failure_category
from experiments.game_bench.suite import load_suite

REQUEST_SCHEMA = "game_medic_request.v1"
RESPONSE_SCHEMA = "game_medic_response.v1"
ACTIONS = ("patch", "rewrite", "no_fix")

SYSTEM_PATCH = """You are Game Medic, repairing one self-contained browser game.
Return exactly one JSON object and nothing else. No markdown fences, no prose.

Schema:
{
  "schema": "game_medic_response.v1",
  "action": "patch" | "rewrite" | "no_fix",
  "failure_category": "<the request category>",
  "diagnosis": "<one short paragraph>",
  "confidence": 0.0,
  "edits": [{"find": "<exact unique text>", "replace": "<new text>"}],
  "html": null,
  "notes": "<optional>"
}

Rules:
- Prefer action "patch" with exact, unique search/replace strings.
- Each "find" must occur exactly once in the supplied HTML.
- Do not use unified diffs, line numbers, or regex.
- Keep unrelated behavior, layout, controls, and the window.__hive API intact.
- "rewrite" is a fallback: "html" must be one complete HTML document.
- Use "no_fix" when you cannot make a confident repair.
- Do not invent checker results.
"""

SYSTEM_REWRITE = """You are Game Medic. A patch failed to apply, so return one complete
corrected HTML document as a single JSON object and nothing else.

Schema:
{
  "schema": "game_medic_response.v1",
  "action": "rewrite",
  "failure_category": "<the request category>",
  "diagnosis": "<one short paragraph>",
  "confidence": 0.0,
  "edits": [],
  "html": "<complete corrected HTML>",
  "notes": "<optional>"
}

No markdown fences. Keep the game self-contained and preserve window.__hive.
"""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _trim_details(details: dict[str, Any]) -> dict[str, Any]:
    """Keep useful evidence, drop whole state dumps that bloat the request."""
    keep = {key: value for key, value in (details or {}).items()
            if key not in ("initial_state", "final_state", "reset_state")}
    restart = keep.get("restart")
    if isinstance(restart, dict):
        keep["restart"] = {key: value for key, value in restart.items()
                           if key not in ("before", "after")}
    return keep


def build_request(run: dict, task: dict, html: str, checks: dict[str, bool],
                  details: dict[str, Any], attempt: int,
                  max_attempts: int) -> dict[str, Any]:
    row = {
        "passed": False,
        "checks": checks,
        "check_details": details,
    }
    return {
        "schema": REQUEST_SCHEMA,
        "task_id": task["id"],
        "family": task["family"],
        "level": task["level"],
        "seed": (run.get("settings") or {}).get("seed"),
        "prompt_sha256": task.get("prompt_sha256"),
        "checker_version": run.get("checker_version") or CHECKER_VERSION,
        "attempt": attempt,
        "max_attempts": max_attempts,
        "html": html,
        "failure_category": failure_category(row),
        "failed_checks": [name for name, value in checks.items() if not value],
        "checks": checks,
        "page_errors": (details or {}).get("page_errors") or [],
        "console_errors": (details or {}).get("console_errors") or [],
        "details": _trim_details(details),
    }


def parse_response(text: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Strict parser. Markdown fences and non-JSON are rejected."""
    stripped = str(text or "").strip()
    if not stripped:
        return None, "empty response"
    if stripped.startswith("```") or stripped.endswith("```"):
        return None, "markdown fence rejected"
    try:
        data = json.loads(stripped)
    except ValueError as exc:
        return None, f"invalid JSON: {str(exc)[:160]}"
    if not isinstance(data, dict):
        return None, "response is not a JSON object"
    if data.get("schema") != RESPONSE_SCHEMA:
        return None, "wrong or missing schema"
    action = data.get("action")
    if action not in ACTIONS:
        return None, f"invalid action: {action!r}"
    if action == "patch":
        edits = data.get("edits")
        if not isinstance(edits, list) or not edits:
            return None, "patch requires a non-empty edits list"
        for index, edit in enumerate(edits, 1):
            if not isinstance(edit, dict):
                return None, f"edit {index} is not an object"
            if not isinstance(edit.get("find"), str) or not edit["find"]:
                return None, f"edit {index} has no non-empty find"
            if not isinstance(edit.get("replace"), str):
                return None, f"edit {index} has no replace string"
    if action == "rewrite":
        html = data.get("html")
        if not isinstance(html, str) or not html.strip():
            return None, "rewrite requires html"
        low = html.lower()
        if "<html" not in low or "</html>" not in low:
            return None, "rewrite html is not a complete document"
    confidence = data.get("confidence")
    if confidence is not None and not isinstance(confidence, (int, float)):
        return None, "confidence is not numeric"
    return data, None


def apply_patch(html: str, edits: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply exact edits in order; each find must be unique in the current text."""
    text = html
    applied = []
    for index, edit in enumerate(edits, 1):
        find = edit.get("find")
        replace = edit.get("replace")
        if not isinstance(find, str) or not find:
            return {"ok": False, "mode": "patch", "applied": applied,
                    "reason": f"edit {index}: empty find"}
        if not isinstance(replace, str):
            return {"ok": False, "mode": "patch", "applied": applied,
                    "reason": f"edit {index}: replace is not a string"}
        count = text.count(find)
        if count != 1:
            return {"ok": False, "mode": "patch", "applied": applied,
                    "reason": f"edit {index}: find occurs {count} times"}
        text = text.replace(find, replace, 1)
        applied.append({"find": find, "replace": replace})
    if text == html:
        return {"ok": False, "mode": "patch", "applied": applied,
                "reason": "patch made no change"}
    return {"ok": True, "mode": "patch", "applied": applied,
            "reason": f"applied {len(applied)} edit(s)", "html": text}


def apply_rewrite(html: str) -> dict[str, Any]:
    text = str(html or "").strip()
    low = text.lower()
    if "<html" not in low or "</html>" not in low:
        return {"ok": False, "mode": "rewrite",
                "reason": "rewrite is not a complete document"}
    return {"ok": True, "mode": "rewrite", "reason": "complete document",
            "html": text}


class Teacher:
    def __init__(self, url: str, model: str = "facet",
                 temperature: float = 0.1, seed: int = 7001,
                 max_tokens: int = 8192, timeout: float = 900.0):
        self.url = url
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout = timeout

    def call(self, system: str, user: str) -> tuple[str, dict, float]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": 0.95,
            "top_k": 20,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.time()
        response = requests.post(self.url, json=payload, timeout=self.timeout)
        wall = time.time() - started
        if response.status_code >= 400:
            raise RuntimeError(f"teacher HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        return content, data.get("usage") or {}, wall


def _task_spec(task_id: str):
    suite = load_suite()
    selected = suite.select(task_id=task_id)
    if not selected:
        raise ValueError(f"no task in suite: {task_id}")
    return selected[0].to_spec()


def _load_artifact(run_dir: Path, task_id: str):
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    task = next((row for row in report.get("tasks") or []
                 if row.get("id") == task_id), None)
    if task is None:
        raise ValueError(f"no task {task_id} in {run_dir}")
    html_path = run_dir / task_id / "index.html"
    if not html_path.is_file():
        raise FileNotFoundError(f"missing artifact: {html_path}")
    return report, task, html_path.read_text(encoding="utf-8")


def _record_id(seed, task_id: str) -> str:
    return f"s{seed}-{task_id}"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                            for row in rows), encoding="utf-8")


def repair_artifact(run_dir: Path | str, task_id: str, out_dir: Path | str,
                    teacher: Teacher, max_attempts: int = 3) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir)
    report, task, original_html = _load_artifact(run_dir, task_id)
    seed = (report.get("settings") or {}).get("seed")
    record_id = _record_id(seed, task_id)
    record_dir = out_dir / "repairs" / record_id
    record_dir.mkdir(parents=True, exist_ok=True)

    original_checks = task.get("checks") or {}
    original_details = task.get("check_details") or {}
    if task.get("passed"):
        return {"record_id": record_id, "label": "skipped-passing",
                "attempts": 0, "accepted": False}

    (record_dir / "original.html").write_text(original_html, encoding="utf-8")
    _write_json(record_dir / "checks-before.json", original_checks)
    original_sha = _sha256_text(original_html)
    (record_dir / "original.sha256").write_text(original_sha + "\n", encoding="utf-8")

    spec = _task_spec(task_id)
    current_html = original_html
    current_checks = dict(original_checks)
    current_details = dict(original_details)
    attempts: list[dict[str, Any]] = []
    final_html = None
    label = "failed"
    accepted = False
    total_tokens = 0
    total_wall = 0.0

    for attempt in range(1, max(1, int(max_attempts)) + 1):
        request = build_request(report, task, current_html, current_checks,
                                current_details, attempt, max_attempts)
        request_path = record_dir / f"request-{attempt}.json"
        _write_json(request_path, request)
        if attempt == 1:
            _write_json(record_dir / "request.json", request)

        try:
            text, usage, wall = teacher.call(SYSTEM_PATCH, json.dumps(request))
        except Exception as exc:  # noqa: BLE001 - record transport failure
            attempts.append({"attempt": attempt, "error": str(exc)[:300],
                             "accepted": False})
            label = "failed"
            break
        (record_dir / f"response-{attempt}.txt").write_text(text, encoding="utf-8")
        parsed, parse_error = parse_response(text)
        if parsed is not None:
            _write_json(record_dir / f"response-{attempt}.json", parsed)

        attempt_row: dict[str, Any] = {
            "attempt": attempt,
            "action": (parsed or {}).get("action"),
            "parse_error": parse_error,
            "usage": usage,
            "wall_s": round(wall, 2),
            "checks_before": current_checks,
            "accepted": False,
        }
        total_tokens += int((usage or {}).get("completion_tokens") or 0)
        total_wall += wall

        if parsed is None:
            attempts.append(attempt_row)
            label = "failed"
            break
        if parsed["action"] == "no_fix":
            attempt_row["note"] = "teacher chose no_fix"
            attempts.append(attempt_row)
            label = "no_fix"
            break

        candidate = None
        apply_result: dict[str, Any]
        if parsed["action"] == "patch":
            apply_result = apply_patch(current_html, parsed["edits"])
            attempt_row["apply"] = {key: value for key, value in apply_result.items()
                                    if key != "html"}
            if apply_result["ok"]:
                candidate = apply_result["html"]
            else:
                # One rewrite fallback, recorded separately, as required.
                fallback_request = dict(request)
                fallback_request["fallback"] = "rewrite"
                fallback_request["patch_error"] = apply_result["reason"]
                try:
                    fb_text, fb_usage, fb_wall = teacher.call(
                        SYSTEM_REWRITE, json.dumps(fallback_request))
                except Exception as exc:  # noqa: BLE001
                    attempt_row["fallback_rewrite"] = {"error": str(exc)[:300]}
                    attempts.append(attempt_row)
                    label = "failed"
                    break
                (record_dir / f"response-{attempt}-rewrite.txt").write_text(
                    fb_text, encoding="utf-8")
                fb_parsed, fb_error = parse_response(fb_text)
                if fb_parsed is not None:
                    _write_json(record_dir / f"response-{attempt}-rewrite.json",
                                fb_parsed)
                fb_apply = (apply_rewrite(fb_parsed.get("html"))
                            if fb_parsed and fb_parsed.get("action") == "rewrite"
                            else {"ok": False, "mode": "rewrite",
                                  "reason": fb_error or "fallback was not a rewrite"})
                attempt_row["fallback_rewrite"] = {
                    "parse_error": fb_error,
                    "apply": {key: value for key, value in fb_apply.items()
                              if key != "html"},
                    "usage": fb_usage,
                    "wall_s": round(fb_wall, 2),
                }
                total_tokens += int((fb_usage or {}).get("completion_tokens") or 0)
                total_wall += fb_wall
                if fb_apply["ok"]:
                    candidate = fb_apply["html"]
                    apply_result = fb_apply
                else:
                    attempts.append(attempt_row)
                    label = "failed"
                    break
        else:  # rewrite
            apply_result = apply_rewrite(parsed.get("html"))
            attempt_row["apply"] = {key: value for key, value in apply_result.items()
                                    if key != "html"}
            if not apply_result["ok"]:
                attempts.append(attempt_row)
                label = "failed"
                break
            candidate = apply_result["html"]

        candidate_name = f"candidate-{attempt}.html"
        candidate_path = record_dir / candidate_name
        candidate_path.write_text(candidate, encoding="utf-8")
        attempt_row["candidate_html_sha256"] = _sha256_text(candidate)

        try:
            check_started = time.time()
            checked = check_game(candidate_path.resolve(), spec,
                                 record_dir / f"check-{attempt}")
            attempt_row["check_wall_s"] = round(time.time() - check_started, 2)
        except Exception as exc:  # noqa: BLE001
            attempt_row["check_error"] = str(exc)[:300]
            attempts.append(attempt_row)
            label = "failed"
            break

        checks_after = checked.get("checks") or {}
        passed_after = bool(checked.get("passed"))
        regressions = [name for name, value in current_checks.items()
                       if value and not checks_after.get(name, False)]
        attempt_row.update({
            "checks_after": checks_after,
            "passed_after": passed_after,
            "regressions": regressions,
            "score_after": checked.get("score"),
        })
        _write_json(record_dir / f"checks-after-{attempt}.json", checks_after)
        attempts.append(attempt_row)

        if passed_after and not regressions:
            final_html = candidate
            label = "repair"
            accepted = True
            _write_json(record_dir / "checks-after.json", checks_after)
            break

        # A passing but regressive candidate is rejected; keep trying from it
        # so a later patch can restore the broken check.
        current_html = candidate
        current_checks = checks_after
        current_details = checked.get("details") or {}

    if final_html is not None:
        (record_dir / "final.html").write_text(final_html, encoding="utf-8")
        diff = difflib.unified_diff(
            original_html.splitlines(keepends=True),
            final_html.splitlines(keepends=True),
            fromfile="original.html", tofile="final.html")
        (record_dir / "diff.patch").write_text("".join(diff), encoding="utf-8")

    html_sha = _sha256_text(final_html) if final_html is not None else None
    artifact = {
        "record_id": record_id,
        "run": run_dir.name,
        "task_id": task_id,
        "family": task.get("family"),
        "level": task.get("level"),
        "seed": seed,
        "prompt_sha256": task.get("prompt_sha256"),
        "checker_version": report.get("checker_version") or CHECKER_VERSION,
        "label": label,
        "accepted": accepted,
        "attempts": len(attempts),
        "original_html_sha256": original_sha,
        "final_html_sha256": html_sha,
        "completion_tokens": total_tokens,
        "wall_s": round(total_wall, 2),
        "check_wall_s": round(sum(float(row.get("check_wall_s") or 0)
                                  for row in attempts), 2),
        "attempt_rows": attempts,
    }
    _write_json(record_dir / "artifact.json", artifact)
    return artifact


def _write_repair_exports(out_dir: Path, artifacts: list[dict[str, Any]]) -> None:
    attempt_rows = []
    artifact_rows = []
    for artifact in artifacts:
        base = {key: value for key, value in artifact.items()
                if key != "attempt_rows"}
        artifact_rows.append(base)
        for row in artifact.get("attempt_rows") or []:
            attempt_rows.append({**base, **row})
    exports = out_dir / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    _write_jsonl(exports / "repairs-attempts.jsonl", attempt_rows)
    _write_jsonl(exports / "repairs-artifacts.jsonl", artifact_rows)


def repair_run(run_dir: Path | str, out_dir: Path | str, teacher: Teacher,
               max_attempts: int = 3) -> dict[str, Any]:
    """Repair every failing task in one run. Never calls the teacher on a pass."""
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    artifacts = []
    for task in report.get("tasks") or []:
        if task.get("passed"):
            continue
        print(f"=== {run_dir.name}/{task.get('id')}", flush=True)
        artifact = repair_artifact(run_dir, task.get("id"), out_dir, teacher,
                                   max_attempts=max_attempts)
        artifacts.append(artifact)
        print(f"  {artifact['label']} attempts={artifact.get('attempts')} "
              f"accepted={artifact.get('accepted')}", flush=True)
    _write_repair_exports(out_dir, artifacts)
    payload = {
        "schema": "game_medic_run_repairs.v1",
        "run": run_dir.name,
        "seed": (report.get("settings") or {}).get("seed"),
        "checker_version": report.get("checker_version") or CHECKER_VERSION,
        "failures": len(artifacts),
        "repaired": sum(1 for a in artifacts if a.get("accepted")),
        "artifacts": [{key: value for key, value in a.items()
                       if key != "attempt_rows"} for a in artifacts],
    }
    _write_json(out_dir / "RUN-REPAIRS.json", payload)
    return payload


def default_gate_cases(results_root: Path | str) -> list[tuple[str, str]]:
    return [
        ("2026-12-11-suite-a0a1-s1234", "brawler-a0"),
        ("2026-12-11-suite-a0a1-s1234", "platformer-a0"),
        ("2026-12-11-suite-a0a1-s1234", "platformer-a1"),
        ("2026-12-11-suite-a0a1-s2345", "fighter-a0"),
        ("2026-12-11-suite-a0a1-s3456", "brawler-a0"),
        ("2026-12-11-suite-a0a1-s3456", "platformer-a0"),
    ]


def _gate_report(results_root: Path, cases: list[tuple[str, str]],
                 artifacts: list[dict[str, Any]], teacher: Teacher,
                 max_attempts: int) -> dict[str, Any]:
    patch_attempts = 0
    patch_applied = 0
    rewrite_fallbacks = 0
    one_turn = 0
    two_turn = 0
    regressions = 0
    for artifact in artifacts:
        rows = artifact.get("attempt_rows") or []
        for row in rows:
            if row.get("action") == "patch":
                patch_attempts += 1
                if (row.get("apply") or {}).get("ok"):
                    patch_applied += 1
            fallback = row.get("fallback_rewrite") or {}
            if (fallback.get("apply") or {}).get("ok"):
                rewrite_fallbacks += 1
        if artifact.get("accepted"):
            if artifact.get("attempts") == 1:
                one_turn += 1
            if artifact.get("attempts", 99) <= 2:
                two_turn += 1
        regressions += sum(len(row.get("regressions") or []) > 0
                           for row in rows)
    patch_rate = round(patch_applied / patch_attempts, 4) if patch_attempts else None
    total = len(artifacts)
    passed_gate = (one_turn >= 2
                   and patch_rate is not None and patch_rate >= 0.8)
    blockers = []
    if one_turn < 2:
        blockers.append(f"one-turn repairs {one_turn}/{total} < 2/{total}")
    if patch_rate is None or patch_rate < 0.8:
        blockers.append(f"patch-apply rate {patch_rate} < 0.80")
    return {
        "schema": "game_medic_gate.v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checker_version": CHECKER_VERSION,
        "teacher": {
            "model": teacher.model,
            "temperature": teacher.temperature,
            "seed": teacher.seed,
            "max_tokens": teacher.max_tokens,
            "max_attempts": max_attempts,
        },
        "cases": [{"run": run, "task_id": task} for run, task in cases],
        "cases_total": total,
        "one_turn": one_turn,
        "two_turn": two_turn,
        "patch_attempts": patch_attempts,
        "patch_applied": patch_applied,
        "patch_apply_rate": patch_rate,
        "rewrite_fallbacks": rewrite_fallbacks,
        "regressions": regressions,
        "completion_tokens": sum(int(a.get("completion_tokens") or 0)
                                 for a in artifacts),
        "wall_s": round(sum(float(a.get("wall_s") or 0) for a in artifacts), 2),
        "check_wall_s": round(sum(float(a.get("check_wall_s") or 0)
                                  for a in artifacts), 2),
        "passed_gate": passed_gate,
        "blockers": blockers,
        "artifacts": [
            {key: value for key, value in artifact.items()
             if key not in ("attempt_rows",)}
            for artifact in artifacts
        ],
    }


def gate(results_root: Path | str, out_dir: Path | str, teacher: Teacher,
         cases: Optional[list[tuple[str, str]]] = None,
         max_attempts: int = 3) -> dict[str, Any]:
    results_root = Path(results_root).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = cases or default_gate_cases(results_root)
    artifacts = []
    for run_name, task_id in cases:
        run_dir = results_root / run_name
        print(f"=== {run_name}/{task_id}", flush=True)
        artifact = repair_artifact(run_dir, task_id, out_dir, teacher,
                                   max_attempts=max_attempts)
        artifacts.append(artifact)
        print(f"  {artifact['label']} attempts={artifact.get('attempts')} "
              f"accepted={artifact.get('accepted')}", flush=True)
    _write_repair_exports(out_dir, artifacts)
    report = _gate_report(results_root, cases, artifacts, teacher, max_attempts)
    _write_json(out_dir / "GATE-2.6.json", report)
    return report


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="experiments/game_bench/results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url",
                    default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--teacher-model", default="facet")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--teacher-seed", type=int, default=7001)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--run", default="")
    ap.add_argument("--task", default="")
    args = ap.parse_args(argv)
    teacher = Teacher(args.base_url, model=args.teacher_model,
                      temperature=args.temperature, seed=args.teacher_seed,
                      max_tokens=args.max_tokens)
    if args.run and args.task:
        report = repair_artifact(args.run, args.task, args.out, teacher,
                                 max_attempts=args.max_attempts)
        print(json.dumps(report, indent=2))
        return 0 if report.get("accepted") else 1
    if args.run:
        payload = repair_run(args.run, args.out, teacher,
                             max_attempts=args.max_attempts)
        print(json.dumps(payload, indent=2))
        return 0
    payload = gate(args.results, args.out, teacher,
                   max_attempts=args.max_attempts)
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("passed_gate") else 1


if __name__ == "__main__":
    raise SystemExit(main())
