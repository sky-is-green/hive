#!/usr/bin/env bash
# Launch Facet/Loom and run the Hive game battery.
# Usage: scripts/run-game-bench.sh [extra args for experiments.game_bench.run]
set -euo pipefail

WORK="${WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENG="$WORK/loom-v1.0.1/build-hip-test"
MODEL="$WORK/models-qwen4/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf"
TABLE="$WORK/models-qwen4/Facet-Qwen4-35B-A4B-table-PLE.gguf"
HIVE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8080}"
REASONING="${REASONING:-high}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$HIVE/experiments/game_bench/results/server-$STAMP.log"

mkdir -p "$HIVE/experiments/game_bench/results"

ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" \
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
"$ENG/bin/llama-server" \
  -m "$MODEL" --ple "$TABLE" \
  -c 131072 -np 1 -ngl 99 -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja $( [ "$REASONING" = high ] && echo "--reasoning on --reasoning-effort high" || echo "--reasoning off" ) \
  --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true' EXIT

for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SRV" 2>/dev/null || { echo SERVER_DIED; tail -40 "$LOG"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo SERVER_TIMEOUT; tail -40 "$LOG"; exit 1; }
echo "SERVER_UP ${i}s log=$LOG"

cd "$HIVE"
"$WORK/hive-venv/bin/python" -m experiments.game_bench.run \
  --base-url "http://127.0.0.1:$PORT/v1/chat/completions" "$@"
