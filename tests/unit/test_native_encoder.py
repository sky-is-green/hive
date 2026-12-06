"""Native encoder discovery and sidecar wiring (no torch, no network)."""

from __future__ import annotations

from pathlib import Path

import harness.native_encoder as ne


def _model(root: Path) -> Path:
    (root / "onnx").mkdir(parents=True)
    (root / "onnx" / "model.onnx").write_bytes(b"onnx")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


def test_encoder_dir_prefers_the_env(tmp_path, monkeypatch):
    model = _model(tmp_path / "encoder")
    monkeypatch.setenv("HIVE_ENCODER_DIR", str(model))
    assert ne.encoder_dir() == model


def test_encoder_dir_requires_both_files(tmp_path, monkeypatch):
    model = tmp_path / "encoder"
    (model / "onnx").mkdir(parents=True)
    (model / "onnx" / "model.onnx").write_bytes(b"x")
    monkeypatch.setenv("HIVE_ENCODER_DIR", str(model))
    # No tokenizer: an explicit incomplete path is rejected, not bypassed.
    assert ne.encoder_dir() is None


def test_encoder_binary_env_must_exist(tmp_path, monkeypatch):
    binary = tmp_path / "hive-encoder"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("HIVE_ENCODER_BIN", str(binary))
    assert ne.encoder_binary() == binary

    monkeypatch.setenv("HIVE_ENCODER_BIN", str(tmp_path / "missing"))
    assert ne.encoder_binary() is None


def test_explicit_non_rust_backend_is_never_overridden(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_EMBEDDING_BACKEND", "served")
    monkeypatch.setenv("HIVE_ENCODER_DIR", str(_model(tmp_path / "encoder")))
    assert ne.ensure_native_encoder(log_dir=tmp_path / "logs") is None


def test_existing_encoder_url_is_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("HARNESS_EMBEDDING_BACKEND", raising=False)
    monkeypatch.setenv("HARNESS_EMBEDDING_URL", "http://127.0.0.1:9999")
    service = ne.ensure_native_encoder(log_dir=tmp_path / "logs")
    assert service is not None and service.reused is True
    assert service.pid is None
