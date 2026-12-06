"""Unit tests for testing.ablation (S4.5)."""

from testing.ablation import ABLATION_CONFIGS, AblationRunner


def _make_hive(config):
    """Fake splinter: each disabled component costs 5 PES points off a base of 80."""

    def process_turn(query, turn):
        base = 80.0
        for comp in ("decay", "drones", "remembrance", "dedup", "adaptive", "drift"):
            if not config.get(comp, True):
                base -= 5.0
        return {"pes": base}

    return process_turn


def test_all_8_configs_run_and_reach_the_factory():
    conv = [{"turns": [{"content": f"q{i}"} for i in range(20)]}]
    seen = []

    def factory(config):
        seen.append(config)
        return _make_hive(config)

    result = AblationRunner().run(conv, factory, key="pes")

    assert set(result.results.keys()) == {c["name"] for c in ABLATION_CONFIGS}
    assert len(result.results) == 8
    assert [c["name"] for c in seen] == [c["name"] for c in ABLATION_CONFIGS]
    assert all(result.results[name]["pes"] is not None for name in result.results)
    assert result.results["full"]["pes"] == 80.0
    assert result.results["baseline"]["pes"] == 50.0
    for config in ABLATION_CONFIGS:
        if config["name"] in ("full", "baseline"):
            continue
        assert result.results[config["name"]]["pes"] == 75.0


def test_full_is_baseline_and_contributions_negative():
    conv = [{"turns": [{"content": f"q{i}"} for i in range(20)]}]
    result = AblationRunner().run(conv, _make_hive, key="pes")

    full = result.results["full"]["pes"]
    assert full == 80.0
    # contribution = full - ablated, so a disabled component yields a positive
    # delta (full outperforms the ablated config).
    for name, delta in result.contributions.items():
        if name == "baseline":
            continue
        assert delta == 5.0
    assert result.contributions["baseline"] == 80.0 - 50.0  # all 6 off


def test_baseline_lower_bound():
    conv = [{"turns": [{"content": f"q{i}"} for i in range(20)]}]
    result = AblationRunner().run(conv, _make_hive, key="pes")
    assert result.results["baseline"]["pes"] < result.results["full"]["pes"]