"""Memory-pipeline parity with the native encoder.

The memory code is still Python in this slice, but swapping its embedding drone
from sentence-transformers to `hive-encoder serve` must not change selection or
the assembled context.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPLINTER = REPO / "splinter" / "splinter"

CHUNKS = [
    (1, "The retention store keeps chunks with decay metadata and a content fingerprint."),
    (2, "def parse_stack(data): return data.get('tiers', [])"),
    (3, "Cosine similarity is dot(a,b) / (norm(a) * norm(b))."),
    (4, "The sandbox uses Landlock and seccomp to confine subprocesses."),
    (5, "A stale chunk is archived into the comb only when it was once curated."),
    (6, "The router escalates when the similarity confidence is below the threshold."),
    (7, "Drain the engine slots before terminating the model server."),
    (8, "Quantization trades precision for memory bandwidth."),
]
QUERY = "how does the retention store decay chunks?"


def _run(drone):
    from cortex.config import SplinterConfig
    from cortex.splinter import Splinter

    config = SplinterConfig(
        confidence_mode="off",
        comb_enabled=False,
        enable_medium=False,
        gate_enabled=False,
    )
    splinter = Splinter(config=config, ultra=drone, backend=None)
    for turn, text in CHUNKS:
        splinter.store.add_chunk(turn, text)
    result = splinter.process_turn(QUERY, conversation_id="parity", record_exchange=False)
    assembled = result.assembled
    return {
        "mode": result.mode,
        "selected": assembled.selected_chunk_ids if assembled else [],
        "content": assembled.content if assembled else "",
        "tokens": assembled.token_count if assembled else 0,
    }


def test_memory_pipeline_is_identical_with_the_native_encoder(native_encoder):
    # This is the encoder-swap oracle: the baseline must be the real
    # sentence-transformers drone. Without torch/ST the daemon parity tests
    # still cover the memory backend using the native encoder on both sides.
    pytest.importorskip(
        "sentence_transformers",
        reason="sentence-transformers is the Python encoder oracle",
    )
    if str(SPLINTER) not in sys.path:
        sys.path.insert(0, str(SPLINTER))
    try:
        from sieve.rust_encoder import RustEncoderDrone
        from sieve.ultra_small import UltraSmallDrone
    except Exception as error:  # noqa: BLE001 - optional oracle
        pytest.skip(f"memory modules unavailable: {error}")

    python_result = _run(UltraSmallDrone(confidence_mode="off"))
    rust_result = _run(
        RustEncoderDrone(base_url=native_encoder, confidence_mode="off")
    )

    assert rust_result == python_result
