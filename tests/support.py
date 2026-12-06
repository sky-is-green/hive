"""Shared test helpers (not a test module)."""

from __future__ import annotations


class ChoiceDrone:
    """Deterministic drone that records the encoder choice it was built for."""

    def __init__(self, choice: dict) -> None:
        from cortex.e2e import FakeUltraSmall

        self._delegate = FakeUltraSmall()
        self.choice = dict(choice or {})
        self._model_name = str(self.choice.get("model") or "")

    def score(self, query, chunks):
        return self._delegate.score(query, chunks)

    def embed(self, text):
        return self._delegate.embed(text)


def install_fake_drone(app) -> None:
    """Make an app's encoder wiring testable without torch or a download."""
    harness = app.state.harness
    harness.drone_builder = lambda choice: ChoiceDrone(choice)
    harness._ultras.clear()
