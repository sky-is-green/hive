#!/usr/bin/env bash
# Launch the Bonsai 2 27B PTQ1_0 subject and run the Game Bench.
#
# DEFERRED (2026-12-12): the available scion-llama HIP build fell back to CPU
# for this model (no GPU offload), and the first matrix task did not finish in
# 54 minutes. Do not use this launcher for a matrix until a runtime offloads
# PTQ1_0 on the GPU.
#
# Requires the Prism-compatible llama.cpp build that defines PTQ1_0. Override
# BONSAI_BIN / BONSAI_MODEL if they live elsewhere. Bonsai runs no-thinking:
# its xhigh thinking mode consumed the entire output budget on reasoning in the
# contract smoke, so this is a recorded model-adapter difference from Facet.
set -euo pipefail

WORK="${WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HIVE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BONSAI_BIN:-$WORK/scion-llama.cpp/build-hip/bin/llama-server}"
MODEL="${BONSAI_MODEL:-$WORK/models-bonsai/Ternary-Bonsai-2-27B-PTQ1_0.gguf}"
PORT="${PORT:-8897}"
CTX="${BONSAI_CTX:-40960}"
MAX_TOKENS="${BONSAI_MAX_TOKENS:-32768}"

[ -x "$BIN" ] || { echo "missing Bonsai runtime: $BIN" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing Bonsai model: $MODEL" >&2; exit 1; }

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$HIVE/experiments/game_bench/results/server-bonsai-$STAMP.log"
mkdir -p "$HIVE/experiments/game_bench/results"

HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}" "$BIN" \
  -m "$MODEL" -ngl 99 -c "$CTX" -np 1 -fa on \
  --jinja --chat-template-kwargs '{"enable_thinking": false}' \
  --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true' EXIT

for i in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SRV" 2>/dev/null || { echo SERVER_DIED; tail -80 "$LOG"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo SERVER_TIMEOUT; tail -80 "$LOG"; exit 1; }
echo "SERVER_UP ${i}s log=$LOG"

cd "$HIVE"
"$WORK/hive-venv/bin/python" -m experiments.game_bench.run \
  --base-url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --model bonsai-2-27b --runtime scion-llama-hip --quant PTQ1_0 \
  --thinking off --max-tokens "$MAX_TOKENS" "$@"
