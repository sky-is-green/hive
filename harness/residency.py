"""Alias and residency state for the local serving core (v0.3 slice 1).

Aliases are application-facing names over one or more concrete local models.
They live beside the serve records:

    $HIVE_HOME/harness_state/serve/aliases.json

This module owns only the persisted alias map and validation.  The live
instance state stays in :class:`harness.models.LlamaServerManager`; the API
layer joins the two.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from harness import paths

ALIASES_VERSION = 1
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_STRATEGIES = ("single", "failover")


class AliasError(ValueError):
    """An alias definition is malformed or cannot be applied."""


def aliases_path() -> Path:
    return paths.state_dir() / "serve" / "aliases.json"


def _validate_name(name: str) -> str:
    text = str(name or "").strip()
    if not _NAME_RE.match(text):
        raise AliasError(
            f"invalid alias {name!r}: use 1-64 letters, digits, '.', '_' or '-'")
    return text


@dataclass
class Alias:
    """One stable name mapped to ordered concrete model keys."""

    name: str
    targets: tuple[str, ...]
    strategy: str = "failover"
    pin: bool = False
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.name = _validate_name(self.name)
        self.targets = tuple(str(t).strip() for t in self.targets if str(t).strip())
        if not self.targets:
            raise AliasError(f"alias {self.name!r} needs at least one target")
        if self.strategy not in _STRATEGIES:
            raise AliasError(
                f"alias {self.name!r} has unknown strategy {self.strategy!r}; "
                f"known: {', '.join(_STRATEGIES)}")
        self.pin = bool(self.pin)

    @property
    def primary(self) -> str:
        return self.targets[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "targets": list(self.targets),
            "strategy": self.strategy,
            "pin": self.pin,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Alias":
        if not isinstance(data, dict):
            raise AliasError("alias must be a JSON object")
        try:
            return cls(
                name=str(data["name"]),
                targets=tuple(data.get("targets") or ()),
                strategy=str(data.get("strategy") or "failover"),
                pin=bool(data.get("pin", False)),
                updated_at=float(data.get("updated_at") or time.time()),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, AliasError):
                raise
            raise AliasError(f"invalid alias row: {exc}") from exc


class AliasStore:
    """Read/write the alias map atomically; one file for the whole server."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path else aliases_path()

    def load(self) -> dict[str, Alias]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            raise AliasError(f"cannot read aliases at {self.path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AliasError(f"aliases at {self.path} are not valid JSON: {exc}") from exc
        rows = data.get("aliases") if isinstance(data, dict) else None
        if rows is None:
            rows = {}
        if not isinstance(rows, dict):
            raise AliasError(f"aliases at {self.path} have no 'aliases' object")
        out: dict[str, Alias] = {}
        for name, row in rows.items():
            alias = Alias.from_dict({**row, "name": name}
                                    if isinstance(row, dict) else row)
            out[alias.name] = alias
        return out

    def _write(self, aliases: dict[str, Alias]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": ALIASES_VERSION,
            "aliases": {name: alias.to_dict() for name, alias in sorted(aliases.items())},
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)

    def list(self) -> list[dict[str, Any]]:
        return [alias.to_dict() for alias in self.load().values()]

    def get(self, name: str) -> Optional[Alias]:
        return self.load().get(_validate_name(name))

    def set(self, name: str, targets: Iterable[str], *,
            strategy: str = "failover", pin: bool = False) -> Alias:
        aliases = self.load()
        alias = Alias(name=name, targets=tuple(targets),
                      strategy=strategy, pin=pin)
        aliases[alias.name] = alias
        self._write(aliases)
        return alias

    def remove(self, name: str) -> bool:
        aliases = self.load()
        key = _validate_name(name)
        if key not in aliases:
            return False
        del aliases[key]
        self._write(aliases)
        return True

    def resolve(self, name: str) -> list[str]:
        """Concrete targets for ``name``; a non-alias name resolves to itself."""
        alias = self.get(name)
        return list(alias.targets) if alias else [name]
