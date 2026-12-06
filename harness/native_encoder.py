"""Start and point the Python sidecar at the native ONNX encoder.

The Rust daemon already manages ``hive-encoder serve``.  The Python Studio
(``python -m harness`` / ``hive-py ui web``) has no daemon in front of it, so
without this it falls back to torch/sentence-transformers — which the
showcase venv does not install.  When the encoder model and binary are
present, this module starts the loopback service once and sets the two env
vars the sidecar's ``_default_drone`` reads:

``HARNESS_EMBEDDING_BACKEND=rust`` and ``HARNESS_EMBEDDING_URL``.

An explicit operator choice (either env var already set, or
``HARNESS_EMBEDDING_BACKEND != "rust"``) always wins.
"""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_PORT = 8172
_STARTUP_TIMEOUT_S = 30.0


@dataclass
class EncoderService:
    url: str
    pid: Optional[int] = None
    reused: bool = False

    def stop(self) -> None:
        if self.reused or not self.pid:
            return
        try:
            os.kill(self.pid, 15)
        except OSError:
            return
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(self.pid, 0)
            except OSError:
                return
            time.sleep(0.05)
        try:
            os.kill(self.pid, 9)
        except OSError:
            pass


def _healthy(url: str, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - any failure means "not ours/not up"
        return False


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def encoder_dir() -> Optional[Path]:
    """The first folder with both ONNX model and tokenizer."""
    candidates = []
    explicit = os.environ.get("HIVE_ENCODER_DIR")
    if explicit:
        # An explicit path is authoritative: do not silently fall through to
        # a different model when it is incomplete.
        path = Path(explicit)
        if (path / "onnx/model.onnx").is_file() and (path / "tokenizer.json").is_file():
            return path
        return None
    home = os.environ.get("HIVE_HOME")
    if home:
        candidates.append(Path(home) / "models" / "encoder")
    repo = Path(__file__).resolve().parents[1]
    candidates.append(repo / "models" / "encoder")
    candidates.append(Path.cwd() / "models" / "encoder")
    for candidate in candidates:
        if (candidate / "onnx/model.onnx").is_file() \
                and (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def encoder_binary() -> Optional[Path]:
    """The native binary: env, PATH, then the source-checkout release build."""
    if os.environ.get("HIVE_ENCODER_BIN"):
        path = Path(os.environ["HIVE_ENCODER_BIN"])
        return path if path.is_file() else None
    found = shutil.which("hive-encoder")
    if found:
        return Path(found)
    repo = Path(__file__).resolve().parents[1]
    for candidate in (
        repo / "rust" / "target" / "release" / "hive-encoder",
        Path.home() / ".local" / "bin" / "hive-encoder",
    ):
        if candidate.is_file():
            return candidate
    return None


def _die_with_parent() -> None:
    """Linux: make the kernel SIGTERM this child when the sidecar exits."""
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - optional hardening, never fatal
        pass


def ensure_native_encoder(*, log_dir: Optional[Path] = None,
                          port: Optional[int] = None) -> Optional[EncoderService]:
    """Wire the sidecar to a healthy native encoder, starting one if needed.

    Returns ``None`` when the operator chose another backend, or when the
    model/binary is not installed.  Never raises for a missing optional
    install; the sidecar keeps its previous (torch or served) behaviour.
    """
    chosen = os.environ.get("HARNESS_EMBEDDING_BACKEND", "").strip().lower()
    existing_url = os.environ.get("HARNESS_EMBEDDING_URL", "").strip()
    if chosen and chosen != "rust":
        return None
    if existing_url:
        # An operator (or the Rust daemon) already supplied the endpoint.
        os.environ.setdefault("HARNESS_EMBEDDING_BACKEND", "rust")
        return EncoderService(url=existing_url.rstrip("/"), reused=True)

    model_dir = encoder_dir()
    binary = encoder_binary()
    if model_dir is None or binary is None:
        return None

    use_port = int(port or os.environ.get("HIVE_ENCODER_PORT") or DEFAULT_PORT)
    url = f"http://127.0.0.1:{use_port}"
    if _healthy(url):
        os.environ["HARNESS_EMBEDDING_BACKEND"] = "rust"
        os.environ["HARNESS_EMBEDDING_URL"] = url
        return EncoderService(url=url, reused=True)
    if not _port_free(use_port):
        return None

    log_dir = log_dir or Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "encoder.log"
    log_handle = open(log_path, "ab")  # noqa: SIM115 - lifetime is the child's
    env = {**os.environ, "HIVE_ENCODER_DIR": str(model_dir)}
    kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": log_handle,
                    "stderr": subprocess.STDOUT, "env": env}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        # Even a hard-killed sidecar must not orphan the encoder: Linux sends
        # SIGTERM to the child when its parent dies (PR_SET_PDEATHSIG).
        kwargs["start_new_session"] = False
        kwargs["preexec_fn"] = _die_with_parent
    try:
        proc = subprocess.Popen(
            [str(binary), "serve", "--host", "127.0.0.1", "--port", str(use_port)],
            **kwargs)
    finally:
        log_handle.close()

    deadline = time.monotonic() + _STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return None
        if _healthy(url, timeout=0.5):
            service = EncoderService(url=url, pid=proc.pid)
            os.environ["HARNESS_EMBEDDING_BACKEND"] = "rust"
            os.environ["HARNESS_EMBEDDING_URL"] = url
            atexit.register(service.stop)
            return service
        time.sleep(0.1)
    try:
        proc.terminate()
    except OSError:
        pass
    return None
