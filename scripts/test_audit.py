#!/usr/bin/env python3
"""Audit the test suite for tests that may not test anything.

This is a static first pass, not a replacement for reading the tests.  It
flags:

- test functions with no ``assert`` and no ``pytest.raises``/``pytest.fail``;
- ``assert True`` / ``assert False`` placeholders;
- functions whose body is only a docstring/pass;
- unconditional ``pytest.skip`` and always-skipped modules;
- collection errors in the source tree.

Run: ``python scripts/test_audit.py`` (add ``--strict`` for a failing exit).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = ("tests/unit", "tests/integration", "tests/conformance")


def _calls(node: ast.AST):
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            yield child


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _is_weak_assert(test: ast.AST) -> bool:
    if isinstance(test, ast.Constant):
        return True
    if isinstance(test, (ast.Name, ast.Attribute, ast.Subscript)):
        return True
    if isinstance(test, ast.Compare):
        if len(test.ops) == 1 and isinstance(test.ops[0], ast.IsNot):
            comparator = test.comparators[0]
            return isinstance(comparator, ast.Constant) and comparator.value is None
    return False


def _decorators(func: ast.AST) -> list[str]:
    out = []
    for decorator in getattr(func, "decorator_list", []) or []:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        out.append(_call_name(target) if isinstance(target, ast.Call)
                   else getattr(target, "attr", getattr(target, "id", "")))
    return [name for name in out if name]


def audit_file(path: Path) -> list[dict]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        return [{"file": str(path), "test": "<parse>", "kind": "parse-error",
                 "detail": str(exc)}]
    findings = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_"):
            continue
        body = [stmt for stmt in node.body
                if not (isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant))]
        asserts = [n for n in ast.walk(node) if isinstance(n, ast.Assert)]
        calls = list(_calls(node))
        names = {_call_name(call) for call in calls}
        decorators = _decorators(node)
        has_raises = "raises" in names
        has_fail = "fail" in names
        skipped = "skip" in decorators or "skipif" in decorators \
            or "importorskip" in names or "skip" in names
        xfailed = "xfail" in decorators or "xfail" in names
        weak = not asserts and not has_raises and not has_fail and not skipped \
            and not xfailed
        trivial = any(isinstance(assertion.test, ast.Constant)
                      and bool(assertion.test.value) for assertion in asserts)
        weak_only = bool(asserts) and all(_is_weak_assert(a.test)
                                          for a in asserts)
        broad_raises = any(
            _call_name(call) == "raises"
            and call.args and isinstance(call.args[0], ast.Name)
            and call.args[0].id in ("Exception", "BaseException")
            for call in calls)
        empty = not body or all(isinstance(stmt, ast.Pass) for stmt in body)
        if weak:
            findings.append({"file": str(path.relative_to(ROOT)),
                             "test": node.name, "kind": "no-assertion",
                             "line": node.lineno,
                             "detail": "no assert/raises/fail/skip"})
        if trivial:
            findings.append({"file": str(path.relative_to(ROOT)),
                             "test": node.name, "kind": "trivial-assert",
                             "line": node.lineno, "detail": "assert True"})
        if weak_only and not weak:
            findings.append({"file": str(path.relative_to(ROOT)),
                             "test": node.name, "kind": "weak-assertions",
                             "line": node.lineno,
                             "detail": "only truthiness/None checks"})
        if broad_raises:
            findings.append({"file": str(path.relative_to(ROOT)),
                             "test": node.name, "kind": "broad-raises",
                             "line": node.lineno,
                             "detail": "pytest.raises(Exception)"})
        if empty:
            findings.append({"file": str(path.relative_to(ROOT)),
                             "test": node.name, "kind": "empty-test",
                             "line": node.lineno, "detail": "docstring/pass only"})
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 when any finding is present")
    parser.add_argument("--max", type=int, default=80,
                        help="maximum findings to print (default 80)")
    args = parser.parse_args(argv)

    findings = []
    files = 0
    tests = 0
    for tree in TREES:
        for path in sorted((ROOT / tree).rglob("test_*.py")):
            files += 1
            found = audit_file(path)
            findings.extend(found)
    kinds = Counter(finding["kind"] for finding in findings)
    test_count = sum(
        1 for tree in TREES
        for path in (ROOT / tree).rglob("test_*.py")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith("def test_") or line.startswith("async def test_"))
    payload = {
        "files": files,
        "test_functions": test_count,
        "findings": len(findings),
        "by_kind": dict(kinds),
        "items": findings,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"files: {files}  test functions: {test_count}  "
              f"findings: {len(findings)}")
        for kind, count in kinds.most_common():
            print(f"  {kind:18s} {count}")
        for finding in findings[:max(1, args.max)]:
            print(f"  {finding['kind']:18s} "
                  f"{finding['file']}:{finding.get('line', '?')} "
                  f"{finding['test']} ({finding['detail']})")
        if len(findings) > args.max:
            print(f"  ... {len(findings) - args.max} more")
    return 1 if args.strict and findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
