"""Pure contracts for the Game Medic teacher repair loop."""

from __future__ import annotations

import json

from experiments.game_bench import medic


def _response(**overrides):
    base = {
        "schema": medic.RESPONSE_SCHEMA,
        "action": "patch",
        "failure_category": "mechanics/effect",
        "diagnosis": "rename the state field",
        "confidence": 0.8,
        "edits": [{"find": "S.p", "replace": "S.player"}],
        "html": None,
        "notes": "",
    }
    base.update(overrides)
    return base


def test_parse_response_accepts_the_contract_and_rejects_fences():
    parsed, error = medic.parse_response(json.dumps(_response()))
    assert error is None and parsed["action"] == "patch"

    fenced = "```json\n" + json.dumps(_response()) + "\n```"
    parsed, error = medic.parse_response(fenced)
    assert parsed is None and "fence" in error

    bad = _response(schema="other")
    parsed, error = medic.parse_response(json.dumps(bad))
    assert parsed is None and "schema" in error


def test_parse_response_validates_action_payloads():
    parsed, error = medic.parse_response(json.dumps(_response(edits=[])))
    assert parsed is None and "edits" in error

    parsed, error = medic.parse_response(json.dumps(_response(
        action="rewrite", html="<html></html>", edits=[])))
    assert error is None and parsed["action"] == "rewrite"

    parsed, error = medic.parse_response(json.dumps(_response(
        action="no_fix", edits=[])))
    assert error is None and parsed["action"] == "no_fix"


def test_apply_patch_requires_exactly_one_match_and_revalidates_order():
    ok = medic.apply_patch("one two", [
        {"find": "one", "replace": "1"},
        {"find": "two", "replace": "2"},
    ])
    assert ok["ok"] and ok["html"] == "1 2"

    missing = medic.apply_patch("one two", [{"find": "three", "replace": "3"}])
    assert not missing["ok"] and "occurs 0" in missing["reason"]

    duplicate = medic.apply_patch("x x", [{"find": "x", "replace": "y"}])
    assert not duplicate["ok"] and "occurs 2" in duplicate["reason"]

    overlap = medic.apply_patch("one two", [
        {"find": "one", "replace": "two"},
        {"find": "two", "replace": "three"},
    ])
    assert not overlap["ok"] and "occurs 2" in overlap["reason"]

    noop = medic.apply_patch("same", [{"find": "same", "replace": "same"}])
    assert not noop["ok"] and "no change" in noop["reason"]


def test_apply_rewrite_requires_a_complete_document():
    assert medic.apply_rewrite("<html><body>x</body></html>")["ok"]
    assert not medic.apply_rewrite("<div>x</div>")["ok"]


def test_build_request_carries_the_frozen_identity_and_evidence():
    run = {"settings": {"seed": 4001}, "checker_version": "2.6"}
    task = {"id": "platformer-a0", "family": "platformer", "level": "A0",
            "prompt_sha256": "a" * 64}
    request = medic.build_request(
        run, task, "<html>broken</html>",
        {"loads": True, "effect": False},
        {"effect": {"kind": "jump", "y_before": 4, "y_after": 4},
         "page_errors": ["boom"]}, attempt=1, max_attempts=3)
    assert request["schema"] == medic.REQUEST_SCHEMA
    assert request["seed"] == 4001
    assert request["prompt_sha256"] == "a" * 64
    assert request["checker_version"] == "2.6"
    assert request["failure_category"] == "mechanics/effect"
    assert request["failed_checks"] == ["effect"]
    assert request["page_errors"] == ["boom"]


def test_handoff_infers_splits_from_seed_ranges():
    from experiments.game_bench import handoff

    assert handoff._split_for_seed(1234) == "test"
    assert handoff._split_for_seed(4001) == "train"
    assert handoff._split_for_seed(4029) == "train"
    assert handoff._split_for_seed(4103) == "validation"
    assert handoff._split_for_seed(4205) == "test"
    assert handoff._split_for_seed(9999) is None


def test_handoff_packages_freeze_generation_runs_and_manifest(tmp_path):
    from experiments.game_bench import handoff

    results = tmp_path / "results"
    run = results / "run-a"
    task = run / "brawler-a0"
    task.mkdir(parents=True)
    (task / "index.html").write_text("<html>game</html>", encoding="utf-8")
    (run / "report.json").write_text(json.dumps({
        "benchmark": "hive-game-bench-v2",
        "model": "test-model",
        "model_meta": {"runtime": "llama.cpp-test", "quant": "Q4"},
        "checker_version": "2.6",
        "suite_version": 2,
        "settings": {"seed": 1234},
        "tasks": [{
            "id": "brawler-a0", "family": "brawler", "level": "A0",
            "prompt_sha256": "a" * 64, "passed": False, "score": 0.5,
            "checks": {"loads": True, "effect": False},
            "check_details": {"effect": {"kind": "hits"}},
        }],
    }), encoding="utf-8")

    out = tmp_path / "handoff"
    manifest = handoff.build_handoff(results, out)
    assert (out / "FROZEN-2.6.json").is_file()
    assert (out / "REPORT.md").is_file()
    assert (out / "runs" / "run-a" / "brawler-a0" / "index.html").is_file()
    generation = (out / "exports" / "generation.jsonl").read_text().splitlines()
    assert len(generation) == 1
    assert json.loads(generation[0])["split"] == "test"
    assert manifest["file_count"] > 0
    assert manifest["sha256"]["FROZEN-2.6.json"]


def test_repair_run_never_calls_the_teacher_on_a_passing_game(tmp_path):
    run = tmp_path / "run-a"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({
        "checker_version": "2.6",
        "settings": {"seed": 1234},
        "tasks": [{"id": "brawler-a0", "family": "brawler", "level": "A0",
                   "passed": True, "checks": {"loads": True}}],
    }), encoding="utf-8")
    teacher = medic.Teacher("http://example.invalid")
    payload = medic.repair_run(run, tmp_path / "out", teacher)
    assert payload["failures"] == 0 and payload["repaired"] == 0
    assert (tmp_path / "out" / "exports" / "repairs-attempts.jsonl").is_file()


def test_gate_metrics_count_patch_apply_and_not_rewrite_fallbacks():
    artifacts = [
        {"accepted": True, "attempts": 1, "completion_tokens": 100,
         "wall_s": 1.0, "attempt_rows": [
             {"action": "patch", "apply": {"ok": True}, "regressions": []},
         ]},
        {"accepted": True, "attempts": 2, "completion_tokens": 200,
         "wall_s": 2.0, "attempt_rows": [
             {"action": "patch", "apply": {"ok": False},
              "fallback_rewrite": {"apply": {"ok": True}}, "regressions": []},
             {"action": "patch", "apply": {"ok": True}, "regressions": []},
         ]},
    ]
    teacher = medic.Teacher("http://example.invalid")
    report = medic._gate_report(None, [], artifacts, teacher, 3)
    assert report["patch_attempts"] == 3
    assert report["patch_applied"] == 2
    assert report["patch_apply_rate"] == 0.6667
    assert report["rewrite_fallbacks"] == 1
    assert report["one_turn"] == 1
    assert report["two_turn"] == 2
    assert not report["passed_gate"]
