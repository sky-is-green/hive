from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLUGIN_KEYS = REPO / "scripts" / "sign_plugin.py"
SIGN_ARTIFACT = REPO / "scripts" / "sign_artifact.py"


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def test_sign_and_verify_a_release_artifact(tmp_path):
    key = tmp_path / "release.json"
    result = _run(
        PLUGIN_KEYS,
        "generate",
        "--key-file",
        str(key),
        "--key-id",
        "release-test",
    )
    assert result.returncode == 0, result.stderr
    artifact = tmp_path / "release-manifest.json"
    artifact.write_text('{"name":"hive"}\n')
    signature = tmp_path / "release-manifest.json.sig"
    result = _run(
        SIGN_ARTIFACT,
        "sign",
        "--key-file",
        str(key),
        "--file",
        str(artifact),
        "--signature",
        str(signature),
    )
    assert result.returncode == 0, result.stderr
    assert signature.is_file()

    result = _run(
        SIGN_ARTIFACT,
        "verify",
        "--key-file",
        str(key),
        "--file",
        str(artifact),
        "--signature",
        str(signature),
    )
    assert result.returncode == 0, result.stderr

    artifact.write_text('{"name":"tampered"}\n')
    result = _run(
        SIGN_ARTIFACT,
        "verify",
        "--key-file",
        str(key),
        "--file",
        str(artifact),
        "--signature",
        str(signature),
    )
    assert result.returncode != 0


def _fingerprint(result):
    return (result.stdout or "") + (result.stderr or "")


def test_signature_from_a_different_key_is_rejected(tmp_path):
    key_a = tmp_path / "a.json"
    key_b = tmp_path / "b.json"
    for key, key_id in ((key_a, "release-a"), (key_b, "release-b")):
        result = _run(PLUGIN_KEYS, "generate", "--key-file", str(key),
                      "--key-id", key_id)
        assert result.returncode == 0, result.stderr
    artifact = tmp_path / "artifact.json"
    artifact.write_text('{"name":"hive"}\n')
    signature = tmp_path / "artifact.sig"
    signed = _run(SIGN_ARTIFACT, "sign", "--key-file", str(key_a),
                  "--file", str(artifact), "--signature", str(signature))
    assert signed.returncode == 0, signed.stderr
    assert "release-a" in signed.stdout
    verified = _run(SIGN_ARTIFACT, "verify", "--key-file", str(key_b),
                    "--file", str(artifact), "--signature", str(signature))
    assert verified.returncode != 0
    assert "verified" not in _fingerprint(verified).lower()


def test_missing_and_malformed_signatures_fail(tmp_path):
    key = tmp_path / "key.json"
    assert _run(PLUGIN_KEYS, "generate", "--key-file", str(key),
                "--key-id", "release-test").returncode == 0
    artifact = tmp_path / "artifact.json"
    artifact.write_text("{}\n")
    missing = tmp_path / "missing.sig"
    result = _run(SIGN_ARTIFACT, "verify", "--key-file", str(key),
                  "--file", str(artifact), "--signature", str(missing))
    assert result.returncode != 0
    bad = tmp_path / "bad.sig"
    bad.write_text("not-base64!!!\n")
    result = _run(SIGN_ARTIFACT, "verify", "--key-file", str(key),
                  "--file", str(artifact), "--signature", str(bad))
    assert result.returncode != 0
