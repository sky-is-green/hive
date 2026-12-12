"""Game Bench v2 suite, CLI, report, and read-only GUI contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from experiments.game_bench import cli, report
from experiments.game_bench.gui import create_app
from experiments.game_bench.stability import unstable_checks
from experiments.game_bench.suite import SuiteError, load_suite


def test_suite_loads_four_families_and_eight_tasks():
    suite = load_suite()
    assert set(suite.families) == {"brawler", "fighter", "narrative", "platformer", "puzzle", "shmup"}
    assert len(suite.tasks()) == 12
    assert suite.validate() == []
    platformer = suite.families["platformer"]
    assert all(task.checker.get("spawn_safe") for task in platformer.tasks.values())
    assert all(task.checker.get("effect") == "push"
               for task in suite.families["puzzle"].tasks.values())
    narrative = suite.families["narrative"]
    assert all(task.checker.get("effect") == "choice"
               and "move" in task.checker.get("skip_checks", [])
               for task in narrative.tasks.values())


def test_a0_is_minimal_and_a1_adds_exactly_the_example():
    suite = load_suite()
    for family in suite.families.values():
        a0 = next(t for t in family.tasks.values() if t.level == "A0")
        a1 = next(t for t in family.tasks.values() if t.level == "A1")
        assert "One minimal example" not in a0.prompt
        assert "One minimal example" in a1.prompt
        assert a0.prompt_sha256 != a1.prompt_sha256
        assert a0.example_sha256 == ""
        assert a1.example_sha256
        example = (suite.root / family.name / "example.html").read_text(encoding="utf-8")
        from experiments.game_bench.suite import _example_section
        assert a1.prompt.replace(_example_section(example), "") == a0.prompt


def test_prompt_hashes_are_stable():
    first = {t.id: t.prompt_sha256 for t in load_suite().tasks()}
    second = {t.id: t.prompt_sha256 for t in load_suite().tasks()}
    assert first == second
    assert all(len(sha) == 64 for sha in first.values())


def test_manifest_is_frozen_and_has_no_prompts():
    manifest = load_suite().manifest()
    assert manifest["suite_version"] == 2
    assert manifest["task_count"] == 12
    dumped = json.dumps(manifest)
    assert "window.__hive" not in dumped
    assert all("prompt_sha256" in task for family in manifest["families"].values()
               for task in family["tasks"])


def test_cli_list_validate_and_dry_run(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "brawler-a0" in out and "shmup-a1" in out
    assert cli.main(["validate"]) == 0
    assert "ok: 12 tasks" in capsys.readouterr().out
    assert cli.main(["run", "--family", "brawler", "--level", "a0",
                     "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tasks"][0]["id"] == "brawler-a0"
    assert payload["tasks"][0]["provided"] == ["brief"]

    assert cli.main(["run", "--families", "brawler,fighter",
                     "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["tasks"]) == 4
    assert {task["family"] for task in payload["tasks"]} == {
        "brawler", "fighter"}


def test_report_aggregates_by_family_and_level(tmp_path):
    run = tmp_path / "run-a"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({
        "benchmark": "hive-game-bench-v2",
        "model": "test-model",
        "settings": {"seed": 1234},
        "summary": {"passed": 1, "total": 1},
        "tasks": [{
            "id": "brawler-a0",
            "family": "brawler",
            "level": "A0",
            "passed": True,
            "score": 1.0,
            "usage": {"completion_tokens": 100},
            "wall_s": 2.0,
            "checks": {"loads": True},
        }],
    }))
    runs = report.load_runs(tmp_path)
    assert len(runs) == 1
    agg = report.aggregate(runs)
    assert agg["runs"] == 1
    cell = agg["cells"][0]
    assert (cell["family"], cell["level"], cell["model"]) == (
        "brawler", "A0", "test-model")
    assert cell["passed"] == 1 and cell["pass_rate"] == 1.0
    assert cell["completion_tokens"] == 100
    assert "brawler" in report.markdown(agg)


def test_aggregate_keeps_seeds_separate_and_reports_variance(tmp_path):
    for seed, passed, score in ((1234, True, 1.0), (2345, False, 0.5)):
        run = tmp_path / f"run-{seed}"
        run.mkdir()
        (run / "report.json").write_text(json.dumps({
            "benchmark": "hive-game-bench-v2",
            "model": "test-model",
            "settings": {"seed": seed},
            "tasks": [{
                "id": "brawler-a0", "family": "brawler", "level": "A0",
                "passed": passed, "score": score, "checks": {"loads": True},
                "usage": {"completion_tokens": 10}, "wall_s": 1.0,
            }],
        }))
    agg = report.aggregate(report.load_runs(tmp_path))
    assert len(agg["cells"]) == 2
    assert {cell["seed"] for cell in agg["cells"]} == {1234, 2345}
    matrix = agg["matrix"][0]
    assert matrix["seeds"] == [1234, 2345]
    assert matrix["mean_seed_pass_rate"] == 0.5
    assert matrix["pass_rate_sd"] == 0.5
    assert matrix["mean_score"] == 0.75
    assert matrix["score_sd"] == 0.25


def test_stability_detects_changed_checks():
    stable = [
        {"checks": {"loads": True, "effect": True}},
        {"checks": {"loads": True, "effect": True}},
    ]
    flaky = [
        {"checks": {"loads": True, "effect": False}},
        {"checks": {"loads": True, "effect": True}},
    ]
    assert unstable_checks(stable) == []
    assert unstable_checks(flaky) == ["effect"]


def _write_minimal_run(root: Path, name: str = "run-a") -> Path:
    run = root / name
    task = run / "brawler-a0"
    task.mkdir(parents=True)
    (task / "index.html").write_text("<html><canvas></canvas></html>",
                                     encoding="utf-8")
    (run / "report.json").write_text(json.dumps({
        "benchmark": "hive-game-bench-v2",
        "model": "test-model",
        "model_meta": {"runtime": "llama.cpp-test", "quant": "Q4"},
        "checker_version": "2.5",
        "settings": {"seed": 1234},
        "tasks": [{
            "id": "brawler-a0", "title": "Brawler", "family": "brawler",
            "level": "A0", "passed": False, "score": 0.8,
            "prompt_sha256": "a" * 64, "provided": ["brief"],
            "checks": {"loads": True, "effect": False},
            "check_details": {"effect": {"kind": "hits"}},
            "usage": {"completion_tokens": 50}, "wall_s": 1.5,
        }],
    }), encoding="utf-8")
    return run


def test_export_emits_stable_rows_and_manifest(tmp_path):
    from experiments.game_bench import export

    run = _write_minimal_run(tmp_path)
    rows = export.rows_for_run(run)
    assert len(rows) == 1
    row = rows[0]
    assert row["task_id"] == "brawler-a0"
    assert row["model"] == "test-model"
    assert row["runtime"] == "llama.cpp-test"
    assert row["quant"] == "Q4"
    assert row["checker_version"] == "2.5"
    assert row["failure_category"] == "mechanics/effect"
    assert row["failed_checks"] == ["effect"]
    assert row["html_sha256"] and len(row["html_sha256"]) == 64

    out = tmp_path / "export" / "game-bench.jsonl"
    manifest = export.export_results(tmp_path, out)
    assert out.is_file()
    assert manifest["tasks"] == 1
    assert manifest["runs"] == ["run-a"]
    assert manifest["models"] == ["test-model"]
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["seed"] == 1234

    empty = export.export_results(tmp_path, tmp_path / "none.jsonl",
                                  models=["other-model"])
    assert empty["tasks"] == 0 and empty["runs"] == []

    arcade = export.export_results(tmp_path, tmp_path / "arcade.jsonl",
                                   families=["brawler"])
    assert arcade["tasks"] == 1
    no_puzzle = export.export_results(tmp_path, tmp_path / "puzzle.jsonl",
                                      families=["puzzle"])
    assert no_puzzle["tasks"] == 0

    split = export.export_results(tmp_path, tmp_path / "test.jsonl",
                                  families=["brawler"], split="test")
    assert split["split"] == "test"
    assert json.loads((tmp_path / "test.jsonl").read_text().splitlines()[0])["split"] == "test"


def test_freeze_filters_to_medic_families_and_hashes(tmp_path):
    from experiments.game_bench import freeze

    run = tmp_path / "run-a"
    for task_id, body in (("brawler-a0", "<html>brawler</html>"),
                          ("puzzle-a0", "<html>puzzle</html>")):
        task = run / task_id
        task.mkdir(parents=True)
        (task / "index.html").write_text(body, encoding="utf-8")
    (run / "report.json").write_text(json.dumps({
        "benchmark": "hive-game-bench-v2",
        "model": "test-model",
        "checker_version": "2.6",
        "suite_version": 2,
        "settings": {"seed": 1234},
        "tasks": [
            {"id": "brawler-a0", "family": "brawler", "level": "A0",
             "prompt_sha256": "a" * 64, "passed": True, "score": 1.0,
             "checks": {"loads": True}},
            {"id": "puzzle-a0", "family": "puzzle", "level": "A0",
             "prompt_sha256": "b" * 64, "passed": False, "score": 0.5,
             "checks": {"loads": False}},
        ],
    }), encoding="utf-8")
    payload = freeze.build_freeze(tmp_path)
    assert payload["summary"]["tasks"] == 1
    assert payload["summary"]["passed"] == 1
    row = payload["rows"][0]
    assert row["task_id"] == "brawler-a0"
    assert row["html_sha256"] == hashlib.sha256(b"<html>brawler</html>").hexdigest()
    assert row["checker_version"] == "2.6"
    assert freeze.build_freeze(tmp_path, seeds=(1234,))["summary"]["tasks"] == 1
    assert freeze.build_freeze(tmp_path, seeds=(4000,))["summary"]["tasks"] == 0


def test_compare_pivots_models_by_family_and_level(tmp_path):
    for model, passed in (("model-a", True), ("model-b", False)):
        run = tmp_path / f"run-{model}"
        run.mkdir()
        (run / "report.json").write_text(json.dumps({
            "benchmark": "hive-game-bench-v2",
            "model": model,
            "settings": {"seed": 1234},
            "tasks": [{
                "id": "brawler-a0", "family": "brawler", "level": "A0",
                "passed": passed, "score": 1.0 if passed else 0.5,
                "checks": {"loads": True},
                "usage": {"completion_tokens": 10}, "wall_s": 1.0,
            }],
        }))
    payload = report.compare(report.load_runs(tmp_path))
    assert payload["models"] == ["model-a", "model-b"]
    row = payload["rows"][0]
    assert row["family"] == "brawler" and row["level"] == "A0"
    assert row["models"]["model-a"]["pass_rate"] == 1.0
    assert row["models"]["model-b"]["pass_rate"] == 0.0
    text = report.compare_markdown(payload)
    assert "model-a" in text and "model-b" in text


def test_discipline_summary_reads_performance_and_qa(tmp_path):
    run = tmp_path / "run-a"
    (run / "brawler-a0").mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({
        "benchmark": "hive-game-bench-v2",
        "model": "test-model",
        "checker_version": "2.6",
        "settings": {"seed": 1234},
        "tasks": [{
            "id": "brawler-a0", "family": "brawler", "level": "A0",
            "passed": True, "score": 1.0,
            "checks": {"move": True, "action": True, "reset": True,
                       "restart": True, "no_external": True},
            "check_details": {"performance": {"fps": 60.0}},
        }],
    }), encoding="utf-8")
    payload = report.discipline(report.load_runs(tmp_path))
    row = payload["rows"][0]
    assert row["keyboard_rate"] == 1.0
    assert row["qa_rate"] == 1.0
    assert row["packaging_rate"] == 1.0
    assert row["fps_mean"] == 60.0
    assert "mean fps" in report.discipline_markdown(payload)
    assert report.failure_category({
        "passed": False, "checks": {"loads": True, "restart": False},
    }) == "qa/restart"


def test_rubric_scores_are_separate_from_checks_and_aggregate(tmp_path):
    from experiments.game_bench import rubric

    run = _write_minimal_run(tmp_path)
    payload = rubric.save_score(run, "brawler-a0", "alice",
                                dict(zip(rubric.DISCIPLINES, [2, 3, 2, 1, 2, 3])),
                                "clear loop")
    assert payload["scores"]["mechanics"] == 3
    assert (run / "brawler-a0" / "rubric-alice.json").is_file()
    rubric.save_score(run, "brawler-a0", "bob",
                      dict(zip(rubric.DISCIPLINES, [2, 2, 2, 2, 2, 2])))
    agg = rubric.aggregate_scores(tmp_path)
    assert agg["scored_tasks"] == 1
    cell = agg["summary"][0]
    assert cell["reviewers"] == ["alice", "bob"]
    assert cell["mean"]["mechanics"] == 2.5
    assert agg["agreement"]["pairs"] == 6
    assert agg["agreement"]["exact_rate"] == 0.5
    assert agg["agreement"]["mean_abs_diff"] == 0.5
    with pytest.raises(ValueError, match="score must be 0-3"):
        rubric.save_score(run, "brawler-a0", "alice",
                          dict(zip(rubric.DISCIPLINES, [4, 2, 2, 2, 2, 2])))


def test_failure_taxonomy_names_the_first_broken_contract():
    assert report.failure_category({"passed": False, "error": "no HTML"}) == (
        "generation/no-html")
    assert report.failure_category({
        "passed": False, "finish_reason": "length",
        "checks": {"loads": True},
    }) == "generation/truncation"
    assert report.failure_category({
        "passed": False,
        "checks": {"loads": True, "effect": False},
    }) == "mechanics/effect"
    assert report.failure_category({
        "passed": False,
        "checks": {"spawn_safe": False},
    }) == "state/spawn-safety"
    assert report.failure_category({"passed": True}) is None


def test_gui_lists_suite_and_run_artifacts_without_execution(tmp_path):
    run = tmp_path / "run-a"
    task = run / "brawler-a0"
    task.mkdir(parents=True)
    (task / "index.html").write_text("<html>game</html>", encoding="utf-8")
    (task / "screenshot.png").write_bytes(b"png")
    (run / "report.json").write_text(json.dumps({
        "model": "test-model",
        "started": "2026-12-11T00:00:00Z",
        "summary": {"passed": 1, "total": 1},
        "tasks": [{"id": "brawler-a0", "passed": True, "score": 1.0,
                   "checks": {"loads": True}, "usage": {}}],
    }))
    client = TestClient(create_app(results_root=tmp_path))
    assert client.get("/health").status_code == 200
    suite = client.get("/api/suite").json()
    assert suite["task_count"] == 12
    runs = client.get("/api/runs").json()
    assert runs[0]["name"] == "run-a"
    detail = client.get("/api/run/run-a").json()
    assert detail["tasks"][0]["id"] == "brawler-a0"
    game = client.get("/game/run-a/brawler-a0")
    assert game.status_code == 200
    assert game.text == "<html>game</html>"
    assert client.get("/artifact/run-a/brawler-a0/screenshot.png").status_code == 200
    assert client.get("/artifact/run-a/../../etc/passwd").status_code == 404


def test_showcase_builder_rebuilds_from_a_run(tmp_path):
    from experiments.game_bench import make_showcase

    run = tmp_path / "run-a"
    task = run / "brawler-1shot"
    task.mkdir(parents=True)
    (task / "index.html").write_text("<html>game</html>", encoding="utf-8")
    (task / "screenshot.png").write_bytes(b"png")
    (run / "report.json").write_text(json.dumps({
        "benchmark": "hive-game-bench-v1",
        "tasks": [{"id": "brawler-1shot", "passed": True, "score": 1.0,
                   "checks": {"loads": True}}],
    }))
    (run / "summary.md").write_text("# summary\n", encoding="utf-8")
    out = tmp_path / "showcase"
    assert make_showcase.main(["--run", str(run), "--out", str(out)]) == 0
    assert (out / "index.html").is_file()
    assert (out / "brawler-1shot.html").read_text(encoding="utf-8") == "<html>game</html>"
    assert (out / "brawler-1shot.png").is_file()
    assert (out / "results.json").is_file()
    assert "brawler" in (out / "index.html").read_text(encoding="utf-8")


def test_suite_rejects_an_a0_with_an_example(tmp_path):
    family = tmp_path / "broken"
    (family / "a0").mkdir(parents=True)
    (family / "a1").mkdir()
    (family / "family.json").write_text(json.dumps({
        "name": "broken", "title": "Broken", "description": "",
        "required_disciplines": ["mechanics"],
    }))
    (family / "brief.md").write_text("# Broken\n{{EXAMPLE_SECTION}}\n")
    (family / "example.html").write_text("<html></html>")
    (family / "rubric.md").write_text("# rubric\n")
    base = {"family": "broken", "title": "Broken", "brief": "brief.md",
            "example": "example.html", "checker": {
                "move_key": "d", "action_key": "j",
                "action_field": "attacks", "effect": "hits"},
            "max_tokens": 10, "temperature": 0.7}
    (family / "a0" / "task.json").write_text(json.dumps(
        {**base, "id": "broken-a0", "level": "A0"}))
    (family / "a1" / "task.json").write_text(json.dumps(
        {**base, "id": "broken-a1", "level": "A1"}))
    with pytest.raises(SuiteError, match="A0 must not have an example"):
        load_suite(tmp_path)
