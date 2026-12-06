# Manual probes

These scripts talk to a live service and are not part of `pytest`. They are
kept here so `tests/` contains only automated tests.

- `splinter_retrieval.py` — ingests the local Splinter context document into a
  running sidecar and reports needle retrieval. Run with
  `python scripts/manual/splinter_retrieval.py`.
