from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "release_manifest.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_manifest_checksums_and_sbom(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "hive").write_bytes(b"hive-binary")
    (binaries / "hive-daemon").write_bytes(b"daemon-binary")
    out = tmp_path / "dist"
    result = _run(
        "--bin-dir",
        str(binaries),
        "--out",
        str(out),
        "--allow-missing",
        "--no-cargo-metadata",
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "release-manifest.json").read_text())
    assert manifest["name"] == "hive"
    version = re.search(r'^version\s*=\s*"([^"]+)"',
                        (REPO / "rust" / "Cargo.toml").read_text(),
                        re.MULTILINE).group(1)
    assert manifest["version"] == version
    assert {item["name"] for item in manifest["files"]} == {"hive", "hive-daemon"}
    sums = {}
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    sbom = json.loads((out / "sbom.cdx.json").read_text())
    assert sbom["bomFormat"] == "CycloneDX"
    assert len(sbom["components"]) == 2
    components = {item["name"]: item for item in sbom["components"]}
    for item in manifest["files"]:
        expected = hashlib.sha256(
            (binaries / item["name"]).read_bytes()).hexdigest()
        assert item["sha256"] == expected
        assert sums[item["name"]] == expected
        assert item["bytes"] == (binaries / item["name"]).stat().st_size
        assert components[item["name"]]["hashes"][0] == {
            "alg": "SHA-256", "content": expected}

    for name in ("hive", "hive-daemon"):
        (out / name).write_bytes((binaries / name).read_bytes())
    result = _run("--verify", str(out))
    assert result.returncode == 0, result.stderr

    (out / "hive").write_bytes(b"tampered")
    result = _run("--verify", str(out))
    assert result.returncode == 1
    assert "MISMATCH" in result.stderr


def test_release_verify_refuses_a_missing_checksum_file(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name in ("hive", "hive-daemon"):
        (binaries / name).write_bytes(name.encode())
    out = tmp_path / "dist"
    assert _run("--bin-dir", str(binaries), "--out", str(out),
                "--allow-missing", "--no-cargo-metadata").returncode == 0
    (out / "SHA256SUMS").unlink()
    result = _run("--verify", str(out))
    assert result.returncode == 2
    assert "missing" in result.stderr.lower()


def test_release_manifest_refuses_missing_binaries(tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    out = tmp_path / "dist"
    result = _run("--bin-dir", str(binaries), "--out", str(out))
    assert result.returncode != 0
    assert "missing release binary" in result.stderr
