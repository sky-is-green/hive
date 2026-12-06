"""Alias persistence and manager residency policy (v0.3 slice 1)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from harness.models import LlamaServerManager, ServerInstance
from harness.residency import AliasError, AliasStore


# ---------------------------------------------------------------------------
# aliases
# ---------------------------------------------------------------------------
def test_alias_store_round_trips_and_resolves(tmp_path):
    store = AliasStore(tmp_path / "serve" / "aliases.json")
    store.set("qwen4", ["qwen4-compact", "conductor"], strategy="failover",
              pin=True)

    loaded = AliasStore(store.path).get("qwen4")
    assert loaded is not None
    assert loaded.targets == ("qwen4-compact", "conductor")
    assert loaded.pin is True
    assert store.resolve("qwen4") == ["qwen4-compact", "conductor"]
    assert store.resolve("plain-model") == ["plain-model"]


def test_alias_store_rejects_bad_names_and_strategies(tmp_path):
    store = AliasStore(tmp_path / "aliases.json")
    with pytest.raises(AliasError):
        store.set("bad name", ["m"])
    with pytest.raises(AliasError):
        store.set("ok", [])
    with pytest.raises(AliasError):
        store.set("ok", ["m"], strategy="round-robin")


def test_alias_store_remove_is_idempotent(tmp_path):
    store = AliasStore(tmp_path / "aliases.json")
    store.set("qwen4", ["m"])
    assert store.remove("qwen4") is True
    assert store.remove("qwen4") is False


# ---------------------------------------------------------------------------
# manager residency
# ---------------------------------------------------------------------------
class _Proc:
    pid = 1234
    returncode = None

    def poll(self):
        return None

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = 0


def _manager(tmp_path) -> LlamaServerManager:
    mgr = LlamaServerManager(binary=tmp_path / "llama-server",
                             models_dir=tmp_path / "models",
                             log_dir=tmp_path / "logs")
    now = time.time()
    for index, (key, size) in enumerate((("a", 4.0), ("b", 8.0), ("c", 2.0))):
        mgr._instances[key] = ServerInstance(
            key=key, port=1240 + index, model=key, pid=1000 + index,
            last_used=now - (index + 1) * 10, size_gb=size, proc=_Proc())
    return mgr


def test_pin_and_touch_change_residency_order(tmp_path):
    mgr = _manager(tmp_path)
    assert [row["key"] for row in mgr.residency()] == ["c", "b", "a"]

    mgr.pin("b")
    mgr.touch("a")
    rows = mgr.residency()

    assert rows[-1]["key"] == "b" and rows[-1]["pinned"] is True
    assert next(row for row in rows if row["key"] == "a")["idle_s"] < 5
    assert mgr.unpin("b")["pinned"] is False


def test_evict_skips_pinned_and_frees_least_recent_first(tmp_path):
    mgr = _manager(tmp_path)
    mgr.pin("b")

    plan = mgr.evict(4.0, dry_run=True)
    assert [row["key"] for row in plan["evicted"]] == ["c", "a"]
    assert plan["skipped_pinned"] == ["b"]
    assert plan["reclaimed_gb"] == 6.0
    assert len(mgr._instances) == 3  # dry run touched nothing

    done = mgr.evict(4.0)
    assert [row["key"] for row in done["evicted"]] == ["c", "a"]
    assert set(mgr._instances) == {"b"}


def test_evict_zero_does_nothing(tmp_path):
    mgr = _manager(tmp_path)
    assert mgr.evict(0)["evicted"] == []
    assert len(mgr._instances) == 3


def test_active_requests_are_not_evicted(tmp_path):
    mgr = _manager(tmp_path)
    assert mgr.begin_request("c") is True
    plan = mgr.evict(100.0, dry_run=True)
    assert "c" not in [row["key"] for row in plan["evicted"]]
    mgr.end_request("c")
    assert "c" in [row["key"] for row in
                   mgr.evict(100.0, dry_run=True)["evicted"]]


def test_route_prefers_a_healthy_alias_target(tmp_path):
    mgr = _manager(tmp_path)
    aliases = AliasStore(tmp_path / "serve" / "aliases.json")
    aliases.set("pair", ["a", "b"])
    aliases.set("cold", ["missing"])

    assert [row["key"] for row in
            mgr.route_candidates("pair", aliases=aliases)] == ["a", "b"]
    assert mgr.route("pair", aliases=aliases)["key"] == "a"

    mgr.mark_unhealthy("a", "upstream: 503 Service Unavailable")
    rows = mgr.route_candidates("pair", aliases=aliases)
    assert [row["key"] for row in rows] == ["b", "a"]
    assert rows[1]["healthy"] is False
    assert rows[1]["failure_count"] == 1
    assert "503" in rows[1]["last_error"]
    assert mgr.route("pair", aliases=aliases)["key"] == "b"

    mgr.mark_healthy("a")
    assert mgr.route("pair", aliases=aliases)["key"] == "a"

    with pytest.raises(RuntimeError, match="has no loaded target"):
        mgr.route("cold", aliases=aliases)
