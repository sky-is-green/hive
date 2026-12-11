"""Test taxonomy: mark every collected test with its suite area.

The marker is derived from the file stem, so a test cannot silently fall out
of the selective runner.  `pytest -m serving` (etc.) works without editing
each test, and `scripts/test-suite.sh` documents the groups.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SERVING = (
    "test_model_manager", "test_model_probe", "test_model_storage",
    "test_stack_", "test_backends", "test_serve_", "test_serve_state",
    "test_serve_cli", "test_launch_", "test_launcher", "test_load_unload",
    "test_hardware", "test_placement", "test_engines", "test_preloader",
    "test_residency", "test_fit_gpu_layers", "test_native_encoder",
    "test_api_docs", "test_readme_claims", "test_budget", "test_providers",
)
AGENT = (
    "test_agent_", "test_tool_hook", "test_security", "test_hive_sandbox",
    "test_sandbox", "test_activity", "test_confirmation_gate", "test_mcp_",
    "test_browser_", "test_web_fetch", "test_cli_tools", "test_cli_sandbox",
    "test_cli_activity", "test_cli_browser",
)
MEMORY = (
    "test_memory", "test_store", "test_retrieval", "test_ingest", "test_dedup",
    "test_decay", "test_drift", "test_compaction", "test_tokenizer",
    "test_vocabulary", "test_classifier", "test_embedding", "test_ultra_small",
    "test_medium", "test_drone_pool", "test_p1_", "test_p2_", "test_pes_",
    "test_remembrance", "test_sanitize", "test_assembly", "test_auditor",
    "test_property_fuzz", "test_hygiene_pipeline", "test_payload_dedup",
    "test_rc1_store_dedup", "test_rc2_scoring_hygiene",
    "test_retrieval_diagnostic", "test_interop",
)
CASCADE = (
    "test_cascade_", "test_eval_", "test_run_cascade_", "test_roles",
    "test_paired_ab", "test_ab_", "test_bench_", "test_decision_",
    "test_judge", "test_validator", "test_verifier", "test_scheduler",
    "test_escalation", "test_congestion", "test_shadow_mode",
    "test_false_eviction", "test_degradation", "test_run_compare",
    "test_baselines",
)
UI = (
    "test_webui_", "test_studio_", "test_dashboard", "test_tui", "test_termui",
    "test_console_commands", "test_cli_ui", "test_cli_web", "test_cli_help",
    "test_cli", "test_launch_console", "test_global_controls",
)
PLATFORM = (
    "test_deploy", "test_release_", "test_sign_", "test_packaging",
    "test_windows_quarantine", "test_repo_layout", "test_health",
    "test_config", "test_config_revision",
)
RESEARCH = (
    "test_ablation", "test_training", "test_research_queue", "test_golden",
    "test_ground_truth", "test_human_label", "test_labeling", "test_comb_hive",
    "test_model_matrix", "test_optimization", "test_game_bench",
)
SLOW = frozenset({
    "test_stack_residency", "test_fit_gpu_layers", "test_protocol",
    "test_generate_data",
})
OPTIONAL = frozenset({
    "test_deepinfer_amd_overlay", "test_import_sweep",
    "test_eval_partner_transfer", "test_cascade_learned_gate",
    "test_run_cascade_repair", "test_p5_smoke",
})


def _group(stem: str, path: Path) -> str:
    if "conformance" in path.parts:
        return "conformance"
    for name, prefixes in (
        ("serving", SERVING), ("agent", AGENT), ("memory", MEMORY),
        ("cascade", CASCADE), ("ui", UI), ("platform", PLATFORM),
        ("research", RESEARCH),
    ):
        if stem.startswith(prefixes):
            return name
    return "core"


def pytest_collection_modifyitems(config, items) -> None:
    for item in items:
        path = Path(str(item.fspath))
        stem = path.stem
        item.add_marker(getattr(pytest.mark, _group(stem, path)))
        if stem in SLOW:
            item.add_marker(pytest.mark.slow)
        if stem in OPTIONAL:
            item.add_marker(pytest.mark.optional)
        if "live" in stem:
            item.add_marker(pytest.mark.live)
