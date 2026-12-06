#!/usr/bin/env bash
# Selective test runner. The full suite stays available; day-to-day work runs
# one area. Groups are assigned in tests/conftest.py and documented in
# tests/README.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${HIVE_TEST_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$REPO/.venv/bin/python" ]]; then
    PY="$REPO/.venv/bin/python"
  elif [[ -x "$REPO/../hive-venv/bin/python" ]]; then
    PY="$REPO/../hive-venv/bin/python"
  else
    PY="$(command -v python3)"
  fi
fi

usage() {
  cat <<'USAGE'
usage: scripts/test-suite.sh <group> [pytest args...]

Groups:
  fast        everything except slow/live/optional (the default)
  all         unit + integration, including slow/live/optional
  core        general tests not assigned to a specific area
  serving     models, stacks, backends, launch, residency, OpenAI proxy
  agent       agent runtime, tools, approvals, sandbox, browser, web fetch
  memory      store, retrieval, encoder, dedup, drift, compaction
  cascade     cascade, roles, validators, gates, benches, A/B
  ui          Studio, console, TUI, terminal, web/CLI surfaces
  platform    install, packaging, release, signing, deploy, Windows
  research    experiments, training, labels, matrices, evidence
  conformance CLI/daemon/encoder conformance and live probes
  slow        only the slow fixtures
  live        only tests marked live
  optional    only optional-dependency/artifact tests
  audit       run the test-quality audit (no pytest)

Environment:
  HIVE_TEST_PYTHON  interpreter (default: .venv, ../hive-venv, python3)
  HIVE_TEST_JOBS    pytest-xdist workers (default: 1)
  HIVE_TEST_FAST    set 0 to include slow/live/optional in a named group
USAGE
}

group="${1:-fast}"
shift || true
case "$group" in
  -h|--help|help) usage; exit 0 ;;
esac

targets=("$REPO/tests/unit" "$REPO/tests/integration")
marker=""
case "$group" in
  fast) marker="not slow and not live and not optional" ;;
  all) marker="" ;;
  core) marker="core" ;;
  serving|agent|memory|cascade|ui|platform|research) marker="$group" ;;
  conformance) targets=("$REPO/tests/conformance"); marker="conformance" ;;
  slow) marker="slow" ;;
  live) marker="live" ;;
  optional) marker="optional" ;;
  audit) exec "$PY" "$REPO/scripts/test_audit.py" "$@" ;;
  *) echo "unknown test group: $group" >&2; usage >&2; exit 2 ;;
esac

cmd=("$PY" -m pytest "${targets[@]}")
if [[ -n "$marker" ]]; then
  cmd+=(-m "$marker")
fi
jobs="${HIVE_TEST_JOBS:-}"
if [[ "$jobs" =~ ^[0-9]+$ ]] && (( jobs > 1 )); then
  cmd+=(-n "$jobs" --dist=loadfile)
fi
cmd+=("$@")
exec "${cmd[@]}"
