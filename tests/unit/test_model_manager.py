"""Unit tests for the model-management layer (HARNESS-SPEC M4).

All offline: the llama-server process is a fake spawned-command recorder, the
health prober is injectable, and the HF download implementation is monkey-
patched — no binary, GPU, or network needed.
"""

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

import harness.models as models_module
from backend.openai_compat import OpenAICompatBackend
from cortex.e2e import FakeUltraSmall, MockTransport
from harness.app import create_app
from harness.models import LlamaServerManager
from testing.sparse import sized_file

json  # re-exported for the SSE tests below


class FakeProc:
    def __init__(self):
        self.pid = 4321
        self.terminated = False
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.terminate()


@pytest.fixture()
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spawned = {}

    def fake_spawner(cmd, stdout=None, stderr=None, env=None):
        # the launch passes env when it pins a card (the spare one by
        # default), so the fake has to accept it
        spawned["cmd"] = cmd
        if env:
            spawned["env"] = env
        return FakeProc()

    # healthy immediately, advertising the model id from the -m argument
    def fake_prober(base_url):
        cmd = spawned.get("cmd", [])
        gguf = next((a for a in cmd if a.endswith(".gguf")), "fake-model")
        return Path(gguf).stem

    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    free_port = blocker.getsockname()[1]
    blocker.close()

    mgr = LlamaServerManager(
        binary=tmp_path / "llama-server.exe",
        models_dir=tmp_path / "models" / "gguf",
        log_dir=tmp_path / "logs",
        port=free_port,
        spawner=fake_spawner,
        prober=fake_prober,
        startup_timeout=5,
    )
    mgr._spawned = spawned  # test access
    mgr.binary.write_bytes(b"")  # binary exists
    return mgr


# ---------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------
def test_start_builds_expected_command_and_registers_health(manager):
    (manager.models_dir / "qwen3.8-8b-q4_k_m.gguf").write_bytes(b"x")
    info = manager.start(model="qwen3.8-8b", ctx_size=16384, ngl=999)
    assert info["running"] is True and info["healthy"] is True
    assert info["model"] == "qwen3.8-8b-q4_k_m"
    cmd = manager._spawned["cmd"]
    assert "-m" in cmd and str(manager.models_dir / "qwen3.8-8b-q4_k_m.gguf") in cmd
    i = cmd.index("--port")
    assert cmd[i + 1] == str(manager.port)
    j = cmd.index("-ngl")
    assert cmd[j + 1] == "999"
    k = cmd.index("-c")
    assert cmd[k + 1] == "16384"


def test_start_refuses_missing_binary(tmp_path):
    mgr = LlamaServerManager(binary=tmp_path / "nope.exe",
                             models_dir=tmp_path / "m",
                             log_dir=tmp_path / "logs")
    with pytest.raises(RuntimeError) as exc:
        mgr.start(model="x.gguf")
    assert "HARNESS_LLAMA_SERVER" in str(exc.value)


# ---------------------------------------------------------------------------
# backend selection (vulkan | rocm | cuda | cpu | sycl)
# ---------------------------------------------------------------------------
def test_backend_binary_resolution(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "REPO_ROOT", tmp_path)
    # unfetched backend -> None; default binary path used instead
    assert mm._binary_for_backend("rocm") is None
    assert mm._binary_for_backend("") is None
    assert mm._binary_for_backend(None) is None

    # the backend binary uses the platform's llama-server name (models.py)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    exe = tmp_path / "tools" / "backends" / "rocm" / exe_name
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"x")
    assert mm._binary_for_backend("rocm") == exe
    assert mm._binary_for_backend(" ROCM ") == exe  # case/whitespace tolerant


def test_load_uses_backend_binary(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "REPO_ROOT", tmp_path)
    # the backend binary uses the platform's llama-server name (models.py)
    rocm_exe = tmp_path / "tools" / "backends" / "rocm" / (
        "llama-server.exe" if os.name == "nt" else "llama-server")
    rocm_exe.parent.mkdir(parents=True)
    rocm_exe.write_bytes(b"x")

    spawned = {}

    def fake_spawner(cmd, stdout=None, stderr=None, env=None):
        # the launch passes env when it pins a card (the spare one by
        # default), so the fake has to accept it
        spawned["cmd"] = cmd
        if env:
            spawned["env"] = env
        return FakeProc()

    def fake_prober(base_url):
        gguf = next((a for a in spawned["cmd"] if a.endswith(".gguf")), "fake")
        return Path(gguf).stem

    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    free_port = blocker.getsockname()[1]
    blocker.close()

    mgr = LlamaServerManager(
        binary=tmp_path / "default" / "llama-server.exe",
        models_dir=tmp_path / "models" / "gguf",
        log_dir=tmp_path / "logs",
        port=free_port,
        spawner=fake_spawner,
        prober=fake_prober,
        startup_timeout=5,
    )
    mgr.binary.parent.mkdir(parents=True, exist_ok=True)
    mgr.binary.write_bytes(b"")
    gguf = tmp_path / "models" / "gguf" / "tiny.gguf"
    gguf.write_bytes(b"x")

    mgr.start(model="tiny.gguf", backend="rocm", port=free_port)
    cmd = spawned["cmd"]
    assert cmd[0] == str(rocm_exe)  # backend binary wins over the default
    info = mgr.status()["instances"][0]
    assert info["backend"] == "rocm"


@pytest.mark.parametrize("source", ["flag", "env"])
def test_explicit_binary_beats_the_backend_lookup(tmp_path, monkeypatch, source):
    """`--llama-server PATH` / HARNESS_LLAMA_SERVER must spawn PATH."""
    import harness.models as mm

    monkeypatch.setattr(mm, "REPO_ROOT", tmp_path)
    rocm_exe = tmp_path / "tools" / "backends" / "rocm" / (
        "llama-server.exe" if os.name == "nt" else "llama-server")
    rocm_exe.parent.mkdir(parents=True)
    rocm_exe.write_bytes(b"x")
    explicit = tmp_path / "chosen" / "llama-server"
    explicit.parent.mkdir(parents=True)
    explicit.write_bytes(b"x")

    spawned = {}

    def fake_spawner(cmd, stdout=None, stderr=None, env=None):
        spawned["cmd"] = cmd
        return FakeProc()

    def fake_prober(base_url):
        gguf = next((a for a in spawned["cmd"] if a.endswith(".gguf")), "fake")
        return Path(gguf).stem

    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    free_port = blocker.getsockname()[1]
    blocker.close()

    if source == "env":
        monkeypatch.setenv("HARNESS_LLAMA_SERVER", str(explicit))
        binary, explicit_binary = None, False
    else:
        binary, explicit_binary = explicit, True
    mgr = LlamaServerManager(
        binary=binary,
        explicit_binary=explicit_binary,
        models_dir=tmp_path / "models",
        log_dir=tmp_path / "logs",
        port=free_port,
        spawner=fake_spawner,
        prober=fake_prober,
        startup_timeout=5,
    )
    (tmp_path / "models" / "tiny.gguf").write_bytes(b"x")

    mgr.start(model="tiny.gguf", backend="rocm", port=free_port)
    assert spawned["cmd"][0] == str(explicit)


def test_lfm3_launch_disables_reasoning_on_any_backend(manager, monkeypatch):
    """HIVE-Q4-002: the roster answers in ``content``, not reasoning_content.

    The flag belongs to the model architecture, not to the ``lfm3`` backend
    alias: the same Conductor GGUF is served through vulkan/rocm/cpu.
    """
    (manager.models_dir / "conductor.gguf").write_bytes(b"x")
    monkeypatch.setattr(models_module, "_read_gguf_metadata",
                        lambda path: {"architecture": "lfm3"})

    manager.start(model="conductor.gguf", backend="vulkan")

    cmd = manager._spawned["cmd"]
    assert cmd[cmd.index("--reasoning") + 1] == "off"


def test_explicit_reasoning_flag_is_not_overridden(manager, monkeypatch):
    (manager.models_dir / "conductor.gguf").write_bytes(b"x")
    monkeypatch.setattr(models_module, "_read_gguf_metadata",
                        lambda path: {"architecture": "lfm3"})

    manager.start(model="conductor.gguf", extra_args=["--reasoning", "on"])

    cmd = manager._spawned["cmd"]
    assert cmd.count("--reasoning") == 1
    assert cmd[cmd.index("--reasoning") + 1] == "on"


def test_dense_model_keeps_the_template_default(manager, monkeypatch):
    (manager.models_dir / "qwen.gguf").write_bytes(b"x")
    monkeypatch.setattr(models_module, "_read_gguf_metadata",
                        lambda path: {"architecture": "qwen3"})

    manager.start(model="qwen.gguf")

    assert "--reasoning" not in manager._spawned["cmd"]


def test_load_unknown_backend_and_missing_backend_binary(tmp_path):
    mgr = LlamaServerManager(binary=tmp_path / "llama-server.exe",
                             models_dir=tmp_path / "m",
                             log_dir=tmp_path / "logs")
    with pytest.raises(RuntimeError) as exc:
        mgr.load(model="x", backend="tpu")
    assert "unknown backend" in str(exc.value)

    with pytest.raises(RuntimeError) as exc:
        mgr.load(model="x", backend="rocm")
    # either the backend binary is missing (the fetch hint) or the model
    # resolution fires first (if the rocm binary happens to exist)
    error = str(exc.value)
    assert ("hive backends fetch" in error or "HARNESS_LLAMA_SERVER" in error
            or "neither a local file" in error)


def test_start_refuses_unknown_model_without_hf_fallback(manager):
    with pytest.raises(RuntimeError) as exc:
        manager.start(model="not-downloaded")
    assert "neither a local file" in str(exc.value)


def test_hf_passthrough_when_model_not_local(manager):
    manager.start(hf_repo='unsloth/Qwen3.8-9B-GGUF', hf_file='Qwen3.8-9B-UD-Q4_K_M.gguf')
    cmd = manager._spawned["cmd"]
    assert "--hf-repo" in cmd and "unsloth/Qwen3.8-9B-GGUF" in cmd
    assert "--hf-file" in cmd and "Qwen3.8-9B-UD-Q4_K_M.gguf" in cmd


def test_launch_settings_reach_the_command_line(client, tmp_path):
    """The settings-panel launch flags must land as real llama-server args."""
    c, app = client
    (app.state.models.models_dir / "demo.gguf").write_bytes(b"x")
    c.post("/v1/server/stop")  # in case another test left it running
    r = c.post("/v1/server/start", json={
        "model": "demo.gguf", "threads": 6, "flash_attn": True,
        "parallel_slots": 2, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
        "batch_size": 1024, "ubatch_size": 512, "alias": "demo-model",
        "mlock": True,
    }).json()
    assert r["running"] is True
    cmd = app.state.models._spawned["cmd"]
    for expected in ("-t", "6", "-fa", "on", "-np", "2", "--cache-type-k", "q8_0",
                     "--cache-type-v", "q8_0", "-b", "1024", "-ub", "512",
                     "--alias", "demo-model", "--mlock"):
        assert expected in cmd, expected
    # engine load_options record what was actually launched
    engines = {e["name"]: e for e in c.get("/v1/engines").json()["engines"]}
    local_engines = [e for e in engines.values() if e["name"].startswith("local")]
    opts = local_engines[0]["load_options"]
    assert opts["threads"] == 6 and opts["flash_attn"] is True
    assert opts["cache_type_k"] == "q8_0" and opts["parallel_slots"] == 2
    c.post("/v1/server/stop")


def test_hive_defaults_endpoint(client):
    c, _app = client
    body = c.get("/v1/splinter/defaults").json()
    assert body["max_context"] > 0
    assert "comb_gate_threshold" in body
    assert "sampling" in body  # co-added field stays exposed for the UI


# ---------------------------------------------------------------------------
# streaming chat / model deletion / log / api-key
# ---------------------------------------------------------------------------
class FakeSSEResponse:
    """Minimal requests response: SSE lines from an OpenAI-compatible server."""

    def __init__(self, lines):
        self._lines = lines

    def raise_for_status(self):
        pass

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)


def _configure_provider(c, base_url="http://mock-llama"):
    c.post("/v1/provider/config", json={
        "providers": [{"name": "local", "base_url": base_url,
                       "api_key": "lm-studio", "model": "test-model"}],
        "default": "local",
    })


def test_stream_turn_emits_events_and_stores(client, monkeypatch):
    c, app = client
    _configure_provider(c)
    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"choices":[{"delta":{"content":" from gemma"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"usage":{"completion_tokens":4}}',
        "data: [DONE]",
    ]
    captured = {}

    def fake_upstream(url, json=None, headers=None, stream=False, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return FakeSSEResponse(sse_lines)

    monkeypatch.setattr("splinter.server.requests.post", fake_upstream)
    conversation = app.state.harness.splinter_for(
        "stream-1", None, with_backend=False)
    conversation.store.add_chunk(0, "CURATED-MARKER-STREAM-1")
    events = []
    with c.stream("POST", "/v1/splinter/stream", json={
        "query": "Say hello.", "conversation_id": "stream-1",
    }) as resp:
        assert resp.status_code == 200, resp.read()[:300]
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "meta" and kinds[-1] == "done"
    deltas = "".join(e["text"] for e in events if e["type"] == "delta")
    assert deltas == "Hello from gemma"
    done = events[-1]
    assert done["stored"] is True and done["tokens"] == 4
    assert done["tokens_per_sec"] is not None
    # the reply was observed back into the conversation store
    st = c.get("/v1/splinter/state", params={"conversation_id": "stream-1"}).json()
    assert st["store_chunks"] == 3  # seeded chunk + query + streamed reply
    # the upstream request carried the curated context as system message
    assert "CURATED-MARKER-STREAM-1" in (
        captured["payload"]["messages"][0]["content"])
    assert captured["payload"]["messages"][1]["content"] == "Say hello."


def harness_stream_module():
    import harness.app as app_module

    return app_module


def test_stream_error_is_an_event_not_a_500(client, monkeypatch):
    c, _app = client
    _configure_provider(c)

    def boom(*a, **kw):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("splinter.server.requests.post", boom)
    events = []
    with c.stream("POST", "/v1/splinter/stream", json={
        "query": "hi", "conversation_id": "stream-err",
    }) as resp:
        assert resp.status_code == 200  # SSE keeps the contract
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    assert any(e["type"] == "error" and "refused" in e["error"] for e in events)


def test_delete_local_model_and_traversal_guard(client, tmp_path):
    c, app = client
    d = app.state.models.models_dir
    (d / "gone.gguf").write_bytes(b"x")
    assert c.request("DELETE", "/v1/models/local",
                     params={"file": "gone.gguf"}).json()["ok"] is True
    assert not (d / "gone.gguf").exists()
    assert c.request("DELETE", "/v1/models/local",
                     params={"file": "gone.gguf"}).status_code == 400
    evil = c.request("DELETE", "/v1/models/local",
                     params={"file": "../../secret.gguf"})
    assert evil.status_code == 400


def test_server_log_tail(client, tmp_path):
    c, app = client
    log = Path(app.state.models.log_dir) / "llama_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(f"line{i}" for i in range(50)), encoding="utf-8")
    body = c.get("/v1/server/log", params={"tail": 5}).json()
    assert body["lines"] == [f"line{i}" for i in range(45, 50)]


def test_api_key_reaches_command_and_provider(client, tmp_path):
    c, app = client
    (app.state.models.models_dir / "demo.gguf").write_bytes(b"x")
    c.post("/v1/server/stop")
    r = c.post("/v1/server/start", json={"model": "demo.gguf",
                                         "api_key": "sk-secret-123"}).json()
    assert r["running"] is True
    cmd = app.state.models._spawned["cmd"]
    assert "--api-key" in cmd and "sk-secret-123" in cmd
    # provider carries the key (masked on read-back)
    provs = {p["name"]: p for p in
             c.get("/v1/provider/config").json()["providers"]}
    local_provs = [k for k in provs if k.startswith("local-")]
    assert len(local_provs) == 1
    assert provs[local_provs[0]]["api_key"] == "***"
    c.post("/v1/server/stop")


# ---------------------------------------------------------------------------
# dsh agent bridge (fake SDK runtime)
# ---------------------------------------------------------------------------
class FakeNotification:
    def __init__(self, method, payload):
        self.method = method
        self.payload = payload


class FakeRunResult:
    def __init__(self, final="done-answer", finish="completed", n=2):
        self.final_response = final
        self.finish_reason = finish
        self.session_id = "agent-c1"
        self.events = [{}] * n
        self.notifications = []


class FakeHarness:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = False
        self.calls = []
        FakeHarness.instances.append(self)

    def run(self, message, session_id=None, on_notification=None):
        self.calls.append((message, session_id))
        if on_notification:
            on_notification(FakeNotification("session.event", {
                "event": {"type": "tool/call",
                          "data": {"name": "bash"}},
            }))
            assistant_event = {
                "event": {"type": "assistant/message", "data": {
                    "message": {"content": [
                        {"type": "text", "text": "agent says hi"}]}}},
            }
            on_notification(FakeNotification("session.event",
                                             assistant_event))
        return FakeRunResult()

    def close(self):
        self.closed = True


@pytest.fixture()
def agent_client(client, monkeypatch, tmp_path):
    import harness.agent as agent_module

    monkeypatch.setattr(agent_module, "DeepSeekHarness", FakeHarness)
    # The fake runtime owns no hook process; keep the hook/preflight path out
    # of these model-routing tests. The hook installer has its own suite.
    monkeypatch.setenv("HIVE_DSH_HOOK", "off")
    monkeypatch.setattr(agent_module.shutil, "which", lambda _name: None)
    FakeHarness.instances = []
    # isolate the durable-session root so disk state never leaks between
    # tests or from live runs
    client[1].state.agent.session_root = tmp_path / "dsh_sessions"
    # reset the service so it picks up the fake class
    client[1].state.agent._harness = None
    client[1].state.agent._target = None
    client[1].state.agent._generation_initialized = False
    return client


def test_agent_stream_shapes_sdk_activity(agent_client, monkeypatch):
    c, app = agent_client
    _configure_provider(c)
    events = []
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "list the files", "conversation_id": "c1",
    }) as resp:
        assert resp.status_code == 200, resp.read()[:300]
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    kinds = [e["type"] for e in events]
    assert "tool" in kinds
    assert "assistant" in kinds
    assert kinds[-1] == "done"
    done = events[-1]
    assert done["final"] == "done-answer"
    assert done["finish_reason"] == "completed"
    # the runtime targeted the provider's OpenAI-compatible endpoint
    harness = FakeHarness.instances[-1]
    assert harness.kwargs["base_url"].endswith("/v1")
    assert "session_id" not in harness.kwargs  # sessions are per-run, not per-runtime


def test_force_stop_retires_the_runtime_generation(agent_client):
    """A Cease must not rebuild the same persisted DSH session id."""
    c, app = agent_client
    _configure_provider(c)
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "first", "conversation_id": "c-gen",
    }) as resp:
        resp.read()
    agent = app.state.agent
    before = agent._generation
    assert agent._harness is not None
    agent._force_stop_runtime()
    assert agent._harness is None
    assert agent._generation == before + 1
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "after cease", "conversation_id": "c-gen",
    }) as resp:
        resp.read()
    harness = FakeHarness.instances[-1]
    assert harness.calls[0][1] == f"agent-c-gen-g{before + 1}"


def test_agent_activity_is_recorded_and_cease_blocks_the_next_turn(
        agent_client, monkeypatch):
    c, app = agent_client
    import harness.sandbox as sandbox
    monkeypatch.setattr(sandbox, "docker_status", lambda: {
        "installed": False, "daemon": False, "binary": "",
        "detail": "docker is not installed", "host": "unix:///none",
        "rootless": False,
    })
    _configure_provider(c)
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "list the files", "conversation_id": "c-activity",
    }) as resp:
        assert resp.status_code == 200, resp.read()[:300]
        for line in resp.iter_lines():
            pass
    rows = app.state.activity.ledger.read_file("c-activity")
    kinds = [row["type"] for row in rows]
    assert kinds[0] == "user"
    assert "tool" in kinds
    assert "assistant" in kinds
    assert kinds[-1] == "turn"

    ceased = c.post("/v1/activity/control", json={
        "action": "cease", "conversation_id": "c-activity",
        "reason": "test cease",
    })
    assert ceased.status_code == 200, ceased.text
    assert ceased.json()["ok"] is True

    with c.stream("POST", "/v1/agent/stream", json={
        "message": "try again", "conversation_id": "c-activity",
    }) as resp:
        events = [json.loads(line[6:]) for line in resp.iter_lines()
                  if line.startswith("data: ")]
    assert events[-1]["type"] == "done"
    assert events[-1]["finish_reason"] == "ceased"
    assert "ceased" in events[-1]["final"]


def test_agent_runtime_rebuilds_on_model_change(agent_client):
    c, app = agent_client
    _configure_provider(c, "http://mock-llama")
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "one", "conversation_id": "c1"}) as r:
        r.read()
    assert len(FakeHarness.instances) == 1
    # provider model changes -> next message rebuilds the runtime
    c.post("/v1/provider/config", json={
        "providers": [{"name": "local", "base_url": "http://mock-llama",
                       "model": "other-model"}],
        "default": "local",
    })
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "two", "conversation_id": "c1"}) as r:
        r.read()
    assert len(FakeHarness.instances) == 2
    assert FakeHarness.instances[0].closed is True
    assert FakeHarness.instances[1].kwargs["model"] == "other-model"


def test_agent_honors_an_explicit_dsh_home(agent_client, monkeypatch,
                                            tmp_path):
    c, app = agent_client
    home = tmp_path / "explicit-dsh-home"
    monkeypatch.setenv("DSH_HOME", str(home))
    monkeypatch.setenv("HIVE_DSH_HOOK", "off")
    app.state.agent._harness = None
    app.state.agent._target = None
    app.state.agent._generation_initialized = False
    _configure_provider(c, "http://mock-llama")
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "one", "conversation_id": "c-home"}) as r:
        r.read()
    assert FakeHarness.instances[-1].kwargs["dsh_home"] == str(home)


def test_agent_passes_the_generated_patch_not_a_dead_env_var(
        agent_client, tmp_path):
    """HIVE-Q4/DSH: profile rows go through --patch, not DSH_CORDIS_CONFIG."""
    c, app = agent_client
    patch = tmp_path / "lsc-stack-test.yml"
    patch.write_text('- {"id": "session-persistence-jsonl", '
                     '"config": {"root": "/tmp/sessions"}}\n',
                     encoding="utf-8")
    app.state.agent._runtime_config = lambda: str(patch)
    app.state.agent._harness = None
    app.state.agent._target = None
    _configure_provider(c, "http://mock-llama")

    with c.stream("POST", "/v1/agent/stream", json={
        "message": "one", "conversation_id": "c-patch"}) as r:
        r.read()

    kwargs = FakeHarness.instances[-1].kwargs
    assert kwargs["patches"] == (str(patch),)
    assert "DSH_CORDIS_CONFIG" not in kwargs["env"]
    assert "DSH_SESSION_ROOT" not in kwargs["env"]


def test_runtime_env_no_longer_carries_removed_dsh_vars():
    import harness.agent as agent_module

    env = agent_module._runtime_env()
    assert "DSH_CORDIS_CONFIG" not in env
    assert "DSH_SESSION_ROOT" not in env
    assert env["DSH_PERMISSION_MODE"] == "workspace-write"


def test_agent_refuses_a_bundled_runtime_with_a_broken_hook(
        tmp_path, monkeypatch):
    import harness.agent as agent_module

    class BrokenHarness:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.client = type("Client", (), {
                "_stderr_lines": [
                    "hooks-claude-code: failed to import: missing protocol",
                ]})()

        def start(self):
            return None

        def close(self):
            return None

    monkeypatch.delenv("HIVE_DSH_BIN", raising=False)
    monkeypatch.delenv("HIVE_DSH_HOOK", raising=False)
    monkeypatch.setattr(agent_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(agent_module, "DeepSeekHarness", BrokenHarness)
    monkeypatch.setattr(
        "harness.agent_hooks.ensure_hook_profile",
        lambda *args, **kwargs: {
            "installed": True, "reason": "test", "hooks": "",
            "patch": ""})
    service = agent_module.DshAgentService(
        default_cwd=tmp_path, session_root=tmp_path / "sessions")
    with pytest.raises(RuntimeError, match="did not load"):
        service._ensure("http://mock/v1", "key", "model")


def test_agent_sessions_map_to_conversation_ids(agent_client):
    c, _app = agent_client
    _configure_provider(c)
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "a", "conversation_id": "conv-77",
    }) as resp:
        resp.read()
    harness = FakeHarness.instances[-1]
    assert harness.calls[0][1] == "agent-conv-77-g0"


def test_agent_handoff_after_runtime_rebuild(agent_client, tmp_path):
    """Generation-suffixed sessions + transcript handoff: the first message
    after a rebuild carries the prior generation's exchange."""
    c, app = agent_client
    _configure_provider(c, "http://mock-llama")
    import zstandard

    session_root = tmp_path / "dsh_sessions"
    app.state.agent.session_root = session_root
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "remember ALPHA-9", "conversation_id": "h1"}) as r:
        r.read()
    assert len(FakeHarness.instances) == 1
    # seed the generation-0 durable log the way the real runtime would
    log_dir = session_root / "slug" / "agent-h1-g0"
    log_dir.mkdir(parents=True)
    record = {"type": "assistant/message", "data": {"message": {"content": [
        {"type": "text", "text": "Earlier you asked me to remember ALPHA-9."}]}}}
    cctx = zstandard.ZstdCompressor()
    # DSH 0.2.x writes a versioned generation filename.
    with open(log_dir / "session.v4.jsonl.zstd", "wb") as fh:
        with cctx.stream_writer(fh, closefd=False) as sw:
            sw.write((json.dumps(record) + "\n").encode("utf-8"))
    # model change -> rebuild -> generation 1
    c.post("/v1/provider/config", json={
        "providers": [{"name": "local", "base_url": "http://mock-llama",
                       "model": "other-model"}],
        "default": "local",
    })
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "what did I say?", "conversation_id": "h1"}) as r:
        r.read()
    assert len(FakeHarness.instances) == 2
    first_msg, session_id = FakeHarness.instances[1].calls[0]
    assert session_id == "agent-h1-g1"
    assert "Context handoff" in first_msg
    assert "ALPHA-9" in first_msg
    # handoff happens only once per conversation per generation
    with c.stream("POST", "/v1/agent/stream", json={
        "message": "thanks", "conversation_id": "h1"}) as r:
        r.read()
    second_msg, _ = FakeHarness.instances[1].calls[1]
    assert "Context handoff" not in second_msg


def test_agent_status_and_empty_message(agent_client):
    c, _app = agent_client
    status = c.get("/v1/agent/status").json()
    assert status["runtime_running"] is False
    assert status["permission_policy"]
    assert c.post("/v1/agent/stream",
                  json={"message": "  "}).status_code == 422


def test_agent_cancel_nothing_in_flight(agent_client):
    c, _app = agent_client
    body = c.post("/v1/agent/cancel").json()
    assert body["ok"] is False and "nothing in flight" in body["note"]


def test_stop_terminates_and_status_reports_stopped(manager):
    (manager.models_dir / "m.gguf").write_bytes(b"x")
    manager.start(model="m.gguf")
    result = manager.stop()
    assert result["ok"]
    st = manager.status()
    assert st["running"] is False and st["healthy"] is False


def test_double_start_rejected_while_running(manager):
    (manager.models_dir / "m.gguf").write_bytes(b"x")
    manager.start(model="m.gguf")
    with pytest.raises(RuntimeError) as exc:
        manager.start(model="m.gguf")
    assert "already loaded" in str(exc.value)


def test_start_refuses_port_already_in_use(manager):
    (manager.models_dir / "m.gguf").write_bytes(b"x")
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    try:
        with pytest.raises(RuntimeError) as exc:
            manager.start(model="m.gguf", port=port)
        assert "already serving" in str(exc.value)
    finally:
        blocker.close()
    # nothing was spawned for a refused start
    assert "cmd" not in manager._spawned


def test_start_adopts_orphaned_llama_server(manager, monkeypatch):
    """A sidecar restart must re-adopt its own healthy llama-server instead
    of refusing (the zombie-server bug class)."""
    (manager.models_dir / "m.gguf").write_bytes(b"x")
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    blocker.close()
    monkeypatch.setattr(models_module, "_port_in_use", lambda h, p, t=1.0: p == port)
    monkeypatch.setattr(models_module, "_pid_listening_on", lambda p: 999)
    monkeypatch.setattr(models_module, "_process_name", lambda p: "llama-server.exe")
    monkeypatch.setattr(manager, "prober", lambda url: "adopted-model")

    info = manager.start(model="m.gguf", port=port)
    assert info["running"] is True and info["adopted"] is True
    assert info["pid"] == 999 and info["model"] == "adopted-model"
    assert "cmd" not in manager._spawned  # nothing new spawned

    # stop() terminates the adopted pid
    killed = {}
    monkeypatch.setattr(models_module, "_terminate_pid",
                        lambda pid: killed.update(pid=pid))
    manager.stop()
    assert killed["pid"] == 999


def test_start_refuses_foreign_port_squatter(manager, monkeypatch):
    (manager.models_dir / "m.gguf").write_bytes(b"x")
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    blocker.close()
    monkeypatch.setattr(models_module, "_port_in_use", lambda h, p, t=1.0: p == port)
    monkeypatch.setattr(models_module, "_pid_listening_on", lambda p: 1234)
    monkeypatch.setattr(models_module, "_process_name", lambda p: "LM Studio.exe")
    with pytest.raises(RuntimeError) as exc:
        manager.start(model="m.gguf", port=port)
    assert "LM Studio.exe" in str(exc.value)


def test_launch_extra_args_shared_helper():
    from harness.models import launch_extra_args

    args = launch_extra_args({"threads": 6, "flash_attn": True,
                              "cache_type_k": "q8_0", "alias": "m1",
                              "mlock": True})
    assert args == ["-t", "6", "-fa", "on", "--cache-type-k", "q8_0",
                    "--alias", "m1", "--mlock"]


def test_unhealthy_startup_is_rolled_back(manager, monkeypatch):
    monkeypatch.setattr(manager, "prober", lambda url: False)
    (manager.models_dir / "bad.gguf").write_bytes(b"x")
    with pytest.raises(RuntimeError) as exc:
        manager.start(model="bad.gguf", )
    assert "did not become healthy" in str(exc.value)
    assert manager.status()["running"] is False


# ---------------------------------------------------------------------------
# hub integration (network seams patched)
# ---------------------------------------------------------------------------
class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_hub_search_shapes_results(manager, monkeypatch):
    monkeypatch.setattr(models_module.requests, "get",
                        lambda url, params=None, timeout=None: FakeResp([
                            {"id": "unsloth/Qwen3.8-9B-GGUF", "downloads": 99,
                             "likes": 10, "lastModified": "2026-08-20T00:00:00"},
                        ]))
    out = manager.hub_search("qwen3.8")
    assert out[0]["repo"] == "unsloth/Qwen3.8-9B-GGUF"
    assert out[0]["last_modified"] == "2026-08-20"


def test_hub_files_includes_mmproj_for_vision_models(manager, monkeypatch):
    """Vision models need mmproj files; they are no longer filtered out."""
    monkeypatch.setattr(models_module.requests, "get",
                        lambda url, params=None, timeout=None: FakeResp([
                            {"path": "model-UD-Q4_K_M.gguf", "size": 5 * 1024 ** 3},
                            {"path": "mmproj-model.gguf", "size": 1},
                            {"path": "README.md", "size": 1},
                        ]))
    files = manager.hub_files("some/repo")
    file_names = [f["file"] for f in files]
    assert "model-UD-Q4_K_M.gguf" in file_names
    assert "mmproj-model.gguf" in file_names  # mmproj now visible for vision models
    assert "README.md" not in file_names  # non-gguf still filtered
    assert files[0]["size_gb"] == 5.0


def test_download_lifecycle_and_local_listing(manager, monkeypatch):
    started = threading.Event()

    def fake_download(repo, filename, dest_dir, token=None):
        path = Path(dest_dir) / filename
        path.write_bytes(b"weights" * 1024)  # >0.01 GB rounding is not needed; just non-empty
        started.set()
        return path

    monkeypatch.setattr(models_module, "_hf_download", fake_download)
    job = manager.download("some/repo", "model-q4.gguf")
    assert job["state"] in ("queued", "downloading", "done")
    # Generous waits: the download runs on a worker thread, and a loaded
    # xdist worker on a hosted runner can take double-digit seconds to get
    # scheduled (this flaked once at 5s on windows).
    assert started.wait(timeout=20)
    deadline = time.time() + 20
    statuses = {j.key: j for j in manager._downloads.values()}
    done = statuses["some/repo:model-q4.gguf"]
    while done.state != "done" and time.time() < deadline:
        time.sleep(0.05)
    assert done.state == "done"
    local = manager.list_local()
    assert any(m["file"] == "model-q4.gguf" for m in local)


def test_duplicate_download_returns_same_job(manager, monkeypatch):
    gate = threading.Event()

    def slow_download(repo, filename, dest_dir, token=None):
        gate.wait(timeout=5)
        return Path(dest_dir) / filename

    monkeypatch.setattr(models_module, "_hf_download", slow_download)
    first = manager.download("r", "f.gguf")
    second = manager.download("r", "f.gguf")
    assert first["key"] == second["key"]
    gate.set()


def test_download_error_is_captured_not_raised(manager, monkeypatch):
    def failing(repo, filename, dest_dir, token=None):
        raise RuntimeError("hub 404")

    monkeypatch.setattr(models_module, "_hf_download", failing)
    manager.download("bad/repo", "x.gguf")
    import time

    deadline = time.time() + 5
    job = list(manager._downloads.values())[0]
    while job.state not in ("error", "done") and time.time() < deadline:
        time.sleep(0.05)
    assert job.state == "error"
    assert "404" in job.error


# ---------------------------------------------------------------------------
# sidecar endpoints
# ---------------------------------------------------------------------------
@pytest.fixture()
def client(tmp_path, monkeypatch, manager):
    monkeypatch.chdir(tmp_path)

    def backend_factory(model=None, provider=None):
        return OpenAICompatBackend(
            base_url="http://mock", model=model or "mock-model",
            transport=MockTransport(latency_ms=0),
        )

    app = create_app(
        ultra_factory=FakeUltraSmall,
        backend_factory=backend_factory,
        runs_root=tmp_path / "runs",
        providers_file=tmp_path / "providers.local.json",
        log_dir=str(tmp_path / "logs"),
        state_dir=tmp_path / "harness_state",
        models_manager=manager,
    )
    with TestClient(app) as c:
        yield c, app


def _clean(obj):
    return json.loads(json.dumps(obj))


def test_server_endpoints_roundtrip(client, tmp_path):
    c, app = client
    body = c.get("/v1/server/status").json()
    assert body["running"] is False
    assert body["binary_found"] is True

    (app.state.models.models_dir / "demo.gguf").write_bytes(b"x")
    r = c.post("/v1/server/start", json={"model": "demo.gguf"}).json()
    assert r["running"] is True and r["provider_registered"] is True

    # start registered provider 'local-<key>' + engine profile
    provs = {p["name"]: p for p in c.get("/v1/provider/config").json()["providers"]}
    local_provs = [k for k in provs if k.startswith("local-")]
    assert len(local_provs) == 1
    assert provs[local_provs[0]]["base_url"].endswith(
        f":{app.state.models.port}"
    )
    engines = c.get("/v1/engines").json()
    by_name = {e["name"]: e for e in engines["engines"]}
    local_engines = [e for e in engines["engines"] if e["name"].startswith("local")]
    assert engines["default"].startswith("local")
    assert local_engines[0]["kind"] == "llama_cpp"
    assert local_engines[0]["load_options"]["gpu_layers"] == 999

    assert c.post("/v1/server/stop").json()["ok"]

    # conflict while running
    c.post("/v1/server/start", json={"model": "demo.gguf"})
    conflict = c.post("/v1/server/start", json={"model": "demo.gguf"})
    assert conflict.status_code == 409


def test_models_local_and_hub_routes(client, monkeypatch):
    c, app = client
    (app.state.models.models_dir / "a.gguf").write_bytes(b"x" * 2048)
    body = c.get("/v1/models/local").json()
    assert body["models"][0]["file"] == "a.gguf"

    monkeypatch.setattr(models_module.requests, "get",
                        lambda url, params=None, timeout=None: FakeResp([]))
    assert c.get("/v1/models/hub", params={"q": "gemma"}).json()["results"] == []
    files = c.get("/v1/models/hub/files/some/repo")
    assert files.status_code == 200

    dl = c.post("/v1/models/hub/download",
                json={"repo": "r", "file": "f.gguf"})
    assert dl.status_code == 200
    downloads = c.get("/v1/models/hub/downloads").json()["downloads"]
    assert any(d["key"] == "r:f.gguf" for d in downloads)


def test_the_old_server_page_is_gone(client):
    c, _app = client
    page = c.get("/server")
    assert page.status_code == 404


# ---------------------------------------------------------------------------
# OOM guard (preflight + startup detection)
# ---------------------------------------------------------------------------
def _sparse(path: Path, gb: float) -> None:
    sized_file(path, gb)


def _free_port() -> int:
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    port = blocker.getsockname()[1]
    blocker.close()
    return port


def test_preflight_memory_refuses_over_capacity(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "_MEMORY_GUARD_MIN_GB", 0.0)
    model = tmp_path / "big.gguf"
    _sparse(model, 8.0)
    hw = {"combined_vram_gb": 2.0, "vram_gb": 2.0, "available_ram_gb": 1.0}
    info = mm.preflight_memory(model, hardware_probe=lambda: hw)
    assert info["checked"] is True and info["ok"] is False
    assert "needs" in info["reason"]


def test_preflight_memory_warns_on_offload(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "_MEMORY_GUARD_MIN_GB", 0.0)
    model = tmp_path / "big.gguf"
    _sparse(model, 8.0)
    hw = {"combined_vram_gb": 4.0, "vram_gb": 4.0, "available_ram_gb": 32.0}
    info = mm.preflight_memory(model, hardware_probe=lambda: hw)
    assert info["ok"] is True and info["offload"] is True
    assert "warning" in info


def test_load_refuses_over_capacity_with_oom_error(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "_MEMORY_GUARD_MIN_GB", 0.0)
    model_dir = tmp_path / "models" / "gguf"
    _sparse(model_dir / "huge.gguf", 8.0)
    mgr = mm.LlamaServerManager(
        binary=tmp_path / "llama-server", models_dir=model_dir,
        log_dir=tmp_path / "logs", port=_free_port(),
        spawner=lambda *a, **k: FakeProc(), prober=lambda url: True,
        startup_timeout=1, memory_guard=True,
        hardware_probe=lambda: {"combined_vram_gb": 1.0, "vram_gb": 1.0,
                                "available_ram_gb": 0.5},
    )
    mgr.binary.write_bytes(b"")
    with pytest.raises(mm.OutOfMemoryError):
        mgr.load(model="huge")


def test_startup_oom_detected_from_log(tmp_path, monkeypatch):
    import harness.models as mm

    model_dir = tmp_path / "models" / "gguf"
    model_dir.mkdir(parents=True)
    (model_dir / "m.gguf").write_bytes(b"x")
    port = _free_port()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / f"llama_server_{port}.log").write_text(
        "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate 8.00 MiB\n")

    class DeadProc:
        pid = 1
        returncode = 1

        def poll(self):
            return 1

        def terminate(self):
            pass

    mgr = mm.LlamaServerManager(
        binary=tmp_path / "llama-server", models_dir=model_dir, log_dir=logs,
        port=port, spawner=lambda *a, **k: DeadProc(), prober=lambda url: False,
        startup_timeout=1, memory_guard=False,
    )
    mgr.binary.write_bytes(b"")
    monkeypatch.setattr(mgr, "_free_port", lambda _p: port)
    with pytest.raises(mm.OutOfMemoryError) as exc:
        mgr.load(model="m")
    assert "out of memory" in str(exc.value).lower()


def test_preflight_honors_visibility_and_override(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "_MEMORY_GUARD_MIN_GB", 0.0)
    monkeypatch.delenv("HARNESS_VRAM_GB", raising=False)
    model = tmp_path / "big.gguf"
    _sparse(model, 8.0)
    hw = {"combined_vram_gb": 4.0, "vram_gb": 4.0, "available_ram_gb": 0.0,
          "devices": [{"memory_gb": 2.0}, {"memory_gb": 2.0}]}
    # visibility set -> largest single visible card, not the combined total
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    info = mm.preflight_memory(model, hardware_probe=lambda: hw)
    assert info["vram_gb"] == 2.0 and info["ok"] is False
    assert info["visible"] == "1"
    # explicit override is authoritative
    monkeypatch.setenv("HARNESS_VRAM_GB", "64")
    info2 = mm.preflight_memory(model, hardware_probe=lambda: hw)
    assert info2["vram_gb"] == 64.0 and info2["ok"] is True


# ---------------------------------------------------------------------------
# A/B hardening helpers: identity guard, stale-server sweep, GPU contention
# ---------------------------------------------------------------------------
def test_verify_reference_accepts_base_and_rejects_finetune(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "_read_gguf_metadata", lambda p: {
        "general.name": "Qwen3.8-27B-DFlash2",
        "general.architecture": "qwen35"})
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    # substring alone can't separate a finetune; the forbid list does
    assert mm.verify_reference(model, expect_name="Qwen3.8-27B")["ok"] is True
    assert mm.verify_reference(model, expect_name="Qwen3.8-27B",
                               expect_arch="qwen35",
                               forbid=["dflash"])["ok"] is False
    assert mm.verify_reference(model, expect_arch="dflash")["ok"] is False


def test_gguf_identity_reports_name_arch_size(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "_read_gguf_metadata", lambda p: {
        "general.name": "Qwen3.8-27B",
        "general.architecture": "qwen35",
        "quantization": "Q8_0"})
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 1024)
    ident = mm.gguf_identity(model)
    assert ident["name"] == "Qwen3.8-27B"
    assert ident["architecture"] == "qwen35"
    assert ident["quantization"] == "Q8_0"
    assert ident["size_gb"] == 0.0


def test_stop_stale_server_port_free(tmp_path):
    import harness.models as mm

    port = _free_port()
    assert mm.stop_stale_server("127.0.0.1", port) == {"stopped": None,
                                                        "reason": "port free"}


def test_competing_gpu_processes_filters_to_llama_servers(monkeypatch):
    import harness.models as mm

    class Proc:
        def __init__(self, pid, name):
            self.info = {"pid": pid, "name": name}

    class Vanished:
        @property
        def info(self):
            raise RuntimeError("process vanished")

    class FakePsutil:
        @staticmethod
        def process_iter(fields):
            return [
                Proc(os.getpid(), "llama-server"),  # self is ignored
                Proc(101, "llama-server"),
                Proc(102, "llama-cpp"),
                Proc(103, "python"),
                Vanished(),
            ]

    monkeypatch.setitem(sys.modules, "psutil", FakePsutil)
    assert mm.competing_gpu_processes() == [
        {"pid": 101, "name": "llama-server"},
        {"pid": 102, "name": "llama-cpp"},
    ]


# ---------------------------------------------------------------------------
# auto-fit (unsloth-style ngl from free VRAM + KV)
# ---------------------------------------------------------------------------
def test_fit_gpu_layers_from_free_vram_and_kv(tmp_path):
    import harness.models as mm

    model = tmp_path / "m.gguf"
    _sparse(model, 20.0)  # 20 GB
    meta = {"qwen35.block_count": 64, "qwen35.embedding_length": 5120,
            "qwen35.attention.head_count": 24,
            "qwen35.attention.head_count_kv": 4}
    # one 20 GB card: some layers fit, none negative, never more than n_layers
    ngl = mm.fit_gpu_layers(model, ctx_size=8192,
                            hardware={"vram_free_gb": 20.0}, gguf_meta=meta)
    assert 0 < ngl < 64
    # huge free VRAM -> all layers
    assert mm.fit_gpu_layers(model, ctx_size=512,
                             hardware={"vram_free_gb": 1000.0},
                             gguf_meta=meta) == 64
    # no metadata -> None so the caller can fall back
    assert mm.fit_gpu_layers(model, gguf_meta={}) is None


def test_load_auto_ngl_uses_fit(tmp_path, monkeypatch):
    import harness.models as mm

    monkeypatch.setattr(mm, "fit_gpu_layers", lambda *a, **k: 7)
    model_dir = tmp_path / "models" / "gguf"
    model_dir.mkdir(parents=True)
    (model_dir / "m.gguf").write_bytes(b"x")
    spawned = {}

    def fake_spawner(cmd, stdout=None, stderr=None, env=None):
        # the launch passes env when it pins a card (the spare one by
        # default), so the fake has to accept it
        spawned["cmd"] = cmd
        if env:
            spawned["env"] = env
        return FakeProc()

    mgr = mm.LlamaServerManager(
        binary=tmp_path / "llama-server", models_dir=model_dir,
        log_dir=tmp_path / "logs", port=_free_port(),
        spawner=fake_spawner, prober=lambda url: "m", startup_timeout=1,
        memory_guard=False)
    mgr.binary.write_bytes(b"")
    info = mgr.load(model="m", ngl="auto")
    cmd = spawned["cmd"]
    assert cmd[cmd.index("-ngl") + 1] == "7"
    assert info["ngl"] == 7


def test_residency_pin_alias_and_evict_endpoints(client):
    c, app = client
    (app.state.models.models_dir / "a.gguf").write_bytes(b"x")
    (app.state.models.models_dir / "b.gguf").write_bytes(b"x")
    a = c.post("/v1/server/start", json={"model": "a.gguf", "key": "a"}).json()
    b = c.post("/v1/server/start", json={"model": "b.gguf", "key": "b"}).json()
    assert a["key"] == "a" and b["key"] == "b"

    pinned = c.post("/v1/models/a/pin").json()
    assert pinned["pinned"] is True
    rows = c.get("/v1/residency").json()
    assert {row["key"] for row in rows["instances"]} == {"a", "b"}
    assert {row["owner"] for row in rows["instances"]} == {"manual"}
    assert next(row for row in rows["instances"] if row["key"] == "a")["pinned"]

    alias = c.post("/v1/aliases", json={
        "name": "pair", "targets": ["a", "b"], "strategy": "failover",
    }).json()
    assert alias["alias"]["targets"] == ["a", "b"]
    assert c.get("/v1/aliases/pair/resolve").json()["targets"] == ["a", "b"]
    assert c.get("/v1/aliases").json()["aliases"][0]["name"] == "pair"

    plan = c.post("/v1/residency/evict", json={
        "target_gb": 1.0, "dry_run": True}).json()
    assert "b" in [row["key"] for row in plan["evicted"]]
    assert "a" in plan["skipped_pinned"]

    c.post("/v1/models/a/unpin")
    done = c.post("/v1/residency/evict", json={"target_gb": 1.0}).json()
    assert done["evicted"]
    assert c.delete("/v1/aliases/pair").json()["removed"] == "pair"

    audit = c.get("/v1/residency/audit").json()["records"]
    events = [row["event"] for row in audit]
    assert {"residency.pin", "residency.unpin", "residency.evict",
            "alias.set", "alias.delete"} <= set(events)
    pin_rows = [(row["key"], row["event"]) for row in audit
                if row["event"] in ("residency.pin", "residency.unpin")]
    assert pin_rows == [("a", "residency.pin"), ("a", "residency.unpin")]
    alias_set = next(row for row in audit if row["event"] == "alias.set")
    assert alias_set["targets"] == ["a", "b"] and alias_set["strategy"] == "failover"
    evict_row = next(row for row in audit
                     if row["event"] == "residency.evict" and not row["dry_run"])
    assert evict_row["evicted"]


def test_alias_chat_routes_to_the_loaded_instance(client, monkeypatch):
    c, app = client
    (app.state.models.models_dir / "a.gguf").write_bytes(b"x")
    info = c.post("/v1/server/start", json={"model": "a.gguf", "key": "a"}).json()
    c.post("/v1/aliases", json={"name": "pair", "targets": ["a"]})

    class FakeUpstream:
        def __call__(self, url, json=None, headers=None, stream=False,
                     timeout=None):
            self.url = url
            self.payload = json
            return self

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"index": 0, "message": {
                "role": "assistant", "content": "routed"}}]}

    fake = FakeUpstream()
    monkeypatch.setattr("splinter.server.requests.post", fake)
    r = c.post("/v1/openai/chat/completions", json={
        "model": "pair",
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "routed"
    assert fake.url == f"http://127.0.0.1:{info['port']}/v1/chat/completions"
    assert fake.payload["model"] == "a"
    row = c.get("/v1/residency").json()["instances"][0]
    assert row["active_requests"] == 0
    assert row["idle_s"] < 5


def test_alias_chat_fails_over_to_the_next_target(client, monkeypatch, capsys):
    c, app = client
    models_dir = app.state.models.models_dir
    for key in ("a", "b"):
        (models_dir / f"{key}.gguf").write_bytes(b"x")
    first = c.post("/v1/server/start",
                   json={"model": "a.gguf", "key": "a"}).json()
    second = c.post("/v1/server/start",
                    json={"model": "b.gguf", "key": "b"}).json()
    c.post("/v1/aliases", json={"name": "pair", "targets": ["a", "b"]})

    class Resp:
        def __init__(self, status, payload):
            self.status_code = status
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(
                    f"{self.status_code} upstream", response=self)

        def json(self):
            return self._payload

    calls = []

    def fake(url, json=None, headers=None, stream=False, timeout=None):
        model = json["model"]
        calls.append((url, model))
        if model == "a":
            return Resp(503, {"error": "a is down"})
        return Resp(200, {"choices": [{"message": {
            "role": "assistant", "content": "from b"}}]})

    monkeypatch.setattr("splinter.server.requests.post", fake)
    r = c.post("/v1/openai/chat/completions", json={
        "model": "pair",
        "messages": [{"role": "user", "content": "hello"}],
    })

    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "from b"
    assert [model for _url, model in calls] == ["a", "b"]
    assert calls[0][0] == f"http://127.0.0.1:{first['port']}/v1/chat/completions"
    assert calls[1][0] == f"http://127.0.0.1:{second['port']}/v1/chat/completions"

    rows = {row["key"]: row for row in c.get("/v1/residency").json()["instances"]}
    assert rows["a"]["healthy"] is False
    assert "503" in rows["a"]["last_error"]
    assert rows["a"]["failure_count"] == 1
    assert rows["b"]["healthy"] is True
    assert "[alias] pair -> b" in capsys.readouterr().err

    audit = c.get("/v1/residency/audit").json()["records"]
    failover = next(row for row in audit if row["event"] == "alias.failover")
    assert failover["alias"] == "pair"
    assert failover["from_target"] == "a"
    assert failover["to_target"] == "b"
    assert "503" in failover["reason"]


def test_alias_stream_fails_over_before_the_first_chunk(client, monkeypatch,
                                                        capsys):
    c, app = client
    models_dir = app.state.models.models_dir
    for key in ("a", "b"):
        (models_dir / f"{key}.gguf").write_bytes(b"x")
    c.post("/v1/server/start", json={"model": "a.gguf", "key": "a"})
    c.post("/v1/server/start", json={"model": "b.gguf", "key": "b"})
    c.post("/v1/aliases", json={"name": "pair", "targets": ["a", "b"]})

    class StreamResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def iter_lines(self, decode_unicode=True):
            return iter([
                'data: {"choices":[{"delta":{"content":"from b"}}]}',
                "data: [DONE]",
            ])

    calls = []

    def fake(url, json=None, headers=None, stream=False, timeout=None):
        model = json["model"]
        calls.append(model)
        if model == "a":
            raise requests.ConnectionError("a refused")
        return StreamResp()

    monkeypatch.setattr("splinter.server.requests.post", fake)
    with c.stream("POST", "/v1/openai/chat/completions", json={
        "model": "pair", "stream": True,
        "messages": [{"role": "user", "content": "hello"}],
    }) as response:
        assert response.status_code == 200
        lines = [line for line in response.iter_lines()
                 if line.startswith("data: ")]

    assert calls == ["a", "b"]
    assert any('"from b"' in line for line in lines)
    assert lines[-1].strip() == "data: [DONE]"
    assert "[alias] pair -> b" in capsys.readouterr().err


def test_alias_does_not_fail_over_on_a_bad_request(client, monkeypatch):
    c, app = client
    models_dir = app.state.models.models_dir
    for key in ("a", "b"):
        (models_dir / f"{key}.gguf").write_bytes(b"x")
    c.post("/v1/server/start", json={"model": "a.gguf", "key": "a"})
    c.post("/v1/server/start", json={"model": "b.gguf", "key": "b"})
    c.post("/v1/aliases", json={"name": "pair", "targets": ["a", "b"]})

    class Resp:
        status_code = 400

        def raise_for_status(self):
            raise requests.HTTPError("400 bad request", response=self)

    calls = []

    def fake(url, json=None, headers=None, stream=False, timeout=None):
        calls.append(json["model"])
        return Resp()

    monkeypatch.setattr("splinter.server.requests.post", fake)
    with pytest.raises(requests.HTTPError):
        c.post("/v1/openai/chat/completions", json={
            "model": "pair",
            "messages": [{"role": "user", "content": "hello"}],
        })

    assert calls == ["a"]  # a 4xx is the request's fault, not a bad target
    rows = {row["key"]: row for row in c.get("/v1/residency").json()["instances"]}
    assert rows["a"]["healthy"] is True
    assert rows["a"]["failure_count"] == 0


def test_alias_reports_502_when_every_target_fails(client, monkeypatch):
    c, app = client
    models_dir = app.state.models.models_dir
    for key in ("a", "b"):
        (models_dir / f"{key}.gguf").write_bytes(b"x")
    c.post("/v1/server/start", json={"model": "a.gguf", "key": "a"})
    c.post("/v1/server/start", json={"model": "b.gguf", "key": "b"})
    c.post("/v1/aliases", json={"name": "pair", "targets": ["a", "b"]})

    class Resp:
        status_code = 503

        def raise_for_status(self):
            raise requests.HTTPError("503 upstream", response=self)

    monkeypatch.setattr(
        "splinter.server.requests.post",
        lambda *a, **kw: Resp())
    r = c.post("/v1/openai/chat/completions", json={
        "model": "pair", "messages": [{"role": "user", "content": "hello"}]})

    assert r.status_code == 502
    assert "all upstream targets failed" in r.text
    rows = c.get("/v1/residency").json()["instances"]
    assert [row["failure_count"] for row in rows] == [1, 1]


def test_alias_chat_refuses_when_no_target_is_loaded(client):
    c, _app = client
    c.post("/v1/aliases", json={"name": "cold", "targets": ["missing"]})
    r = c.post("/v1/openai/chat/completions", json={
        "model": "cold", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    assert "no loaded target" in r.text


def test_server_start_evicts_idle_models_on_oom_then_retries(
        client, monkeypatch):
    from harness.models import OutOfMemoryError

    c, app = client
    models_dir = app.state.models.models_dir
    (models_dir / "old.gguf").write_bytes(b"x")
    (models_dir / "new.gguf").write_bytes(b"x")
    first = c.post("/v1/server/start", json={"model": "old.gguf", "key": "old"})
    assert first.status_code == 200, first.text

    original = app.state.models.load
    calls = []

    def flaky(**kwargs):
        if kwargs.get("model") == "new.gguf" and not calls:
            calls.append(1)
            raise OutOfMemoryError("not enough VRAM for the test")
        return original(**kwargs)

    monkeypatch.setattr(app.state.models, "load", flaky)
    r = c.post("/v1/server/start", json={"model": "new.gguf", "key": "new"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["key"] == "new"
    evicted = body["evicted_for_load"]["evicted"]
    assert [row["key"] for row in evicted] == ["old"]
    assert {row["key"] for row in c.get("/v1/residency").json()["instances"]} == {"new"}
