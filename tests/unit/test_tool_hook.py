"""The PreToolUse hook is fail-closed and maps DSH tool names clearly."""

from __future__ import annotations

import json

import pytest

from harness import net_policy, tool_hook


def _payload(name="bash", **extra):
    data = {
        "hook_event_name": "PreToolUse",
        "session_id": "conv-1",
        "tool_name": name,
        "tool_input": {"command": "rg -n TODO .", "reason": "find TODOs"},
    }
    data.update(extra)
    return data


def test_payload_maps_to_a_concrete_request():
    request = tool_hook._request(_payload())
    assert request["session_id"] == "conv-1"
    assert request["tool"]["source"] == "dsh"
    assert request["tool"]["side_effect"] is True
    assert request["action"].startswith("bash: rg -n TODO")
    assert request["reason"] == "find TODOs"


def test_read_only_tools_are_marked_read_only():
    request = tool_hook._request(_payload("read_file", tool_input={"path": "a.txt"}))
    assert request["tool"]["read_only"] is True
    assert request["tool"]["side_effect"] is False


def _web(url):
    return tool_hook._request({
        "hook_event_name": "PreToolUse", "session_id": "conv-web",
        "tool_name": "web_fetch", "tool_input": {"url": url},
    })


def test_public_web_fetch_is_public_and_read_only():
    request = _web("https://example.com/docs")
    assert request["tool"]["network"] == "public"
    assert request["tool"]["read_only"] is True
    assert request["resource"] == "https://example.com"


def test_the_resource_is_the_exact_origin():
    request = _web("http://127.0.0.1:8765/server?x=1")
    assert request["resource"] == "http://127.0.0.1:8765"
    ipv6 = _web("http://[::1]:8765/")
    assert ipv6["resource"] == "http://[::1]:8765"


def test_a_multi_url_call_gets_the_exact_origin_set():
    request = tool_hook._request(_payload("web_fetch", tool_input={
        "urls": ["https://example.com/a", "https://example.org/b"]}))
    assert request["resource"] == "https://example.com,https://example.org"


def test_loopback_literal_is_private():
    request = _web("http://127.0.0.1:8765/server")
    assert request["tool"]["network"] == "private"
    assert request["tool"]["risk"] == "high"


def test_private_and_metadata_hosts_are_private():
    for url in (
        "http://localhost:8080",
        "http://[::1]/",
        "http://169.254.169.254/latest/meta-data",
        "http://10.1.2.3/",
        "http://192.168.1.1/",
        "http://metadata.google.internal/",
        "file:///etc/passwd",
    ):
        assert _web(url)["tool"]["network"] == "private", url


def test_a_hostname_resolving_to_loopback_is_private(monkeypatch):
    monkeypatch.setattr(
        net_policy.socket, "getaddrinfo",
        lambda host, port: [(2, 1, 6, "", ("127.0.0.1", 0))])
    assert _web("https://rebind.example/")["tool"]["network"] == "private"


def test_a_hostname_resolving_to_a_public_address_is_public(monkeypatch):
    monkeypatch.setattr(
        net_policy.socket, "getaddrinfo",
        lambda host, port: [(2, 1, 6, "", ("93.184.216.34", 0))])
    assert _web("https://example.com/")["tool"]["network"] == "public"


def test_web_fetch_without_a_destination_is_private():
    request = tool_hook._request(_payload("web_fetch", tool_input={}))
    assert request["tool"]["network"] == "private"


def test_a_url_list_is_private_if_any_member_is_private():
    request = tool_hook._request(_payload("web_fetch", tool_input={
        "urls": ["https://example.com", "http://127.0.0.1:8765"]}))
    assert request["tool"]["network"] == "private"


def test_web_search_with_a_query_is_public():
    request = tool_hook._request(_payload("web_search",
                                          tool_input={"query": "hive docs"}))
    assert request["tool"]["network"] == "public"


def test_mcp_tools_are_conservative_until_registered():
    request = tool_hook._request(_payload(
        "mcp__github__search", tool_input={"query": "repos"}))
    tool = request["tool"]
    assert tool["source"] == "mcp"
    assert tool["network"] == "private"
    assert tool["read_only"] is False
    assert tool["side_effect"] is True
    assert tool["risk"] == "high"
    assert tool["sandbox"] == "required"


def test_approved_call_exits_zero():
    out = tool_hook.decide(
        _payload(),
        post=lambda url, body: {"status": "approved"},
        get=lambda url: {},
        sleep=lambda _: None,
    )
    assert out["status"] == "approved"


def test_pending_then_approved_waits_for_decision():
    calls = []

    def get(url):
        calls.append(url)
        return ({"status": "pending", "request_id": "req-1"}
                if len(calls) == 1 else {"status": "approved"})

    out = tool_hook.decide(
        _payload(),
        post=lambda url, body: {"status": "pending", "request_id": "req-1"},
        get=get,
        sleep=lambda _: None,
        timeout_s=2,
    )
    assert out["status"] == "approved"
    assert len(calls) == 2
    assert "session_id=conv-1" in calls[0]
    assert "request_id=req-1" in calls[0]


def test_denied_decision_blocks():
    out = tool_hook.decide(
        _payload(),
        post=lambda url, body: {"status": "pending", "request_id": "req-1"},
        get=lambda url: {"status": "denied", "reason": "user denied"},
        sleep=lambda _: None,
        timeout_s=2,
    )
    assert out["status"] == "denied"
    assert out["reason"] == "user denied"


def test_pending_then_timeout_is_fail_closed():
    with pytest.raises(tool_hook.HookError, match="timed out"):
        tool_hook.decide(
            _payload(),
            post=lambda url, body: {"status": "pending", "request_id": "req-1"},
            get=lambda url: {"status": "pending"},
            sleep=lambda _: None,
            timeout_s=0.01,
        )


def test_main_exit_codes_and_real_unreachable_gateway(capsys, monkeypatch):
    import sys
    import urllib.error

    class Input:
        def read(self):
            return json.dumps(_payload())

    monkeypatch.setattr(sys, "stdin", Input())
    monkeypatch.setattr(tool_hook, "decide",
                        lambda payload: {"status": "approved"})
    assert tool_hook.main() == 0
    assert "blocked:" not in capsys.readouterr().err

    monkeypatch.setattr(sys, "stdin", Input())
    monkeypatch.setattr(tool_hook, "decide",
                        lambda payload: {"status": "denied",
                                         "reason": "user denied"})
    assert tool_hook.main() == 2
    assert "blocked: user denied" in capsys.readouterr().err

    monkeypatch.setattr(sys, "stdin", Input())
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: (_ for _ in ()).throw(
            urllib.error.URLError("gateway down")))
    assert tool_hook.main() == 2
    assert "blocked:" in capsys.readouterr().err


def test_missing_gateway_is_fail_closed(capsys, monkeypatch):
    class Input:
        def read(self):
            return json.dumps(_payload())

    monkeypatch.setattr("sys.stdin", Input())
    monkeypatch.setattr(tool_hook, "decide",
                        lambda payload: (_ for _ in ()).throw(
                            tool_hook.HookError("Hive gateway is unreachable")))
    assert tool_hook.main([]) == 2
    assert "blocked:" in capsys.readouterr().err


def _subagent(cwd=None):
    data = {
        "hook_event_name": "PreToolUse",
        "session_id": "conv-1",
        "tool_name": "subagent",
        "tool_input": {"prompt": "inspect the workspace"},
    }
    if cwd is not None:
        data["tool_input"]["cwd"] = cwd
    return data


def test_subagent_requires_an_existing_scratch_workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspaces"
    root.mkdir()
    monkeypatch.setattr(tool_hook, "SUBAGENT_WORKSPACE_ROOT", root)

    assert tool_hook.subagent_workspace_error("subagent", {})
    assert tool_hook.subagent_workspace_error(
        "subagent", {"cwd": str(root)})
    assert tool_hook.subagent_workspace_error(
        "subagent", {"cwd": str(tmp_path)})
    assert tool_hook.subagent_workspace_error(
        "subagent", {"cwd": str(root / "missing")})

    workspace = root / "task-1"
    workspace.mkdir()
    assert tool_hook.subagent_workspace_error(
        "subagent", {"cwd": str(workspace)}) == ""
    assert tool_hook.subagent_workspace_error(
        "subagent_fork", {"cwd": str(workspace)}) == ""
    assert tool_hook.subagent_workspace_error(
        "delegate", {"cwd": str(workspace)}) == ""
    assert tool_hook.subagent_workspace_error(
        "delegate", {}) != ""
    assert tool_hook.subagent_workspace_error(
        "bash", {"cwd": str(tmp_path)}) == ""


def test_a_missing_workspace_is_denied_before_the_gateway(tmp_path, monkeypatch):
    root = tmp_path / "workspaces"
    root.mkdir()
    monkeypatch.setattr(tool_hook, "SUBAGENT_WORKSPACE_ROOT", root)
    calls = []

    def post(url, body):
        calls.append((url, body))
        return {"status": "approved"}

    outcome = tool_hook.decide(_subagent(), post=post)
    assert outcome["status"] == "denied"
    assert "scratch directory" in outcome["reason"]
    assert calls == []


def test_a_delegate_without_a_workspace_is_denied_before_the_gateway(
        tmp_path, monkeypatch):
    root = tmp_path / "workspaces"
    root.mkdir()
    monkeypatch.setattr(tool_hook, "SUBAGENT_WORKSPACE_ROOT", root)
    calls = []

    def post(url, body):
        calls.append((url, body))
        return {"status": "approved"}

    outcome = tool_hook.decide(
        _payload("delegate", tool_input={}), post=post)
    assert outcome["status"] == "denied"
    assert "scratch directory" in outcome["reason"]
    assert calls == []


def test_a_workspace_cwd_reaches_the_gateway(tmp_path, monkeypatch):
    root = tmp_path / "workspaces"
    workspace = root / "task-1"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(tool_hook, "SUBAGENT_WORKSPACE_ROOT", root)

    calls = []

    def post(url, body):
        calls.append((url, body))
        return {"status": "approved"}

    outcome = tool_hook.decide(_subagent(str(workspace)), post=post,
                               get=lambda url: {})
    assert outcome["status"] == "approved"
    assert calls[0][0].endswith("/v1/tools/call")
    assert calls[0][1]["args"]["cwd"] == str(workspace)
    assert calls[0][1]["tool"]["name"] in ("subagent", "delegate",
                                           "subagent_fork")
