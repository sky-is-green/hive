"""Import sweep: every module in both trees (splinter/ + hivebench/) must import.

Guards the flat-import contract (`cortex`, `sieve`, `tests`, `experiments`, ...)
and catches modules the rest of the suite never imports (e.g.
`experiments.encoder_probe`, `experiments.contrastive_finetune`) or any
path/rename fallout in the two-tree layout.
"""

import importlib
import pkgutil

import pytest

import backend
import cortex
import experiments
import focal
import logs
import membrane
import auditor
import retention
import sieve
import testing
import tests

_PACKAGES = [
    cortex,
    sieve,
    membrane,
    retention,
    focal,
    backend,
    auditor,
    logs,
    testing,
    experiments,
    tests,
]


OPTIONAL = {"torch", "PIL", "setuptools", "tokenizers", "sympy",
            "playwright", "datasets", "accelerate", "transformers"}

def test_every_module_imports_cleanly():
    failures = []
    optional_missing: list[str] = []
    for pkg in _PACKAGES:
        for mod in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            try:
                importlib.import_module(mod.name)
            except ModuleNotFoundError as exc:
                if exc.name in OPTIONAL:
                    optional_missing.append(f"{mod.name}: {exc.name}")
                else:
                    failures.append(f"{mod.name}: {type(exc).__name__}: {exc}")
            except BaseException as exc:  # noqa: BLE001 - a skip is optional
                if type(exc).__name__ == "Skipped":
                    optional_missing.append(f"{mod.name}: optional test module")
                elif isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                else:
                    failures.append(f"{mod.name}: {type(exc).__name__}: {exc}")
    assert failures == [], "modules failed to import:\n" + "\n".join(failures)
    if optional_missing:
        pytest.skip("optional dependencies absent: "
                    + ", ".join(sorted(set(optional_missing))))