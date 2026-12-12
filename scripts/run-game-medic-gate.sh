#!/usr/bin/env bash
# Run the Game Medic teacher gate with Facet as the teacher.
#
# The teacher needs strict JSON, so reasoning is off and the payload asks for a
# deterministic, near-greedy response. The six failing artifacts are the x → x
# set in the handoff.
set -euo pipefail

WORK="${WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HIVE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENG="$WORK/loom-v1.0.1/build-hip-test"
MODEL="$WORK/models-qwen4/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf"
TABLE="$WORK/models-qwen4/Facet-Qwen4-35B-A4B-table-PLE.gguf"
PORT="${PORT:-8080}"
OUT="${OUT:-$HIVE/experiments/game_bench/results/medic-handoff-2026-12-12}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$HIVE/experiments/game_bench/results/server-medic-$STAMP.log"

mkdir -p "$OUT"

ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}" \
HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
"$ENG/bin/llama-server" \
  -m "$MODEL" --ple "$TABLE" \
  -c 131072 -np 1 -ngl 99 -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja --reasoning off \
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

"$WORK/hive-venv/bin/python" - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
payload = {
    "model": "facet",
    "messages": [{"role": "user", "content": 'Return exactly this JSON object: {"ok": true}'}],
    "max_tokens": 64,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=300) as response:
        data = json.loads(response.read())
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    print("TEACHER_PREFLIGHT", json.dumps({"content": content[:200]}))
except Exception as exc:
    print("TEACHER_PREFLIGHT_FAILED", type(exc).__name__, str(exc)[:400])
    raise SystemExit(1)
PY

cd "$HIVE"
"$WORK/hive-venv/bin/python" -m experiments.game_bench.cli medic \
  --out "$OUT" \
  --base-url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --teacher-model facet --temperature 0.1 --teacher-seed 7001 \
  --max-tokens 8192 --max-attempts 3
