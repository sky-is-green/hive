#!/usr/bin/env bash
# Teacher-repair every failing task in the train runs.
#
# Run after the raw generation batch. Starts Facet with reasoning off so the
# teacher returns strict JSON, then records repairs per run.
set -euo pipefail

WORK="${WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HIVE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENG="$WORK/loom-v1.0.1/build-hip-test"
MODEL="$WORK/models-qwen4/Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf"
TABLE="$WORK/models-qwen4/Facet-Qwen4-35B-A4B-table-PLE.gguf"
PORT="${PORT:-8080}"
RUN_GLOB="${RUN_GLOB:-$HIVE/experiments/game_bench/results/2026-12-12-medic-train-s*}"
OUT_ROOT="${OUT_ROOT:-$HIVE/experiments/game_bench/results/medic-train-repairs-2026-12-12}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$HIVE/experiments/game_bench/results/server-medic-repairs-$STAMP.log"

mkdir -p "$OUT_ROOT"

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

cd "$HIVE"
for run in $RUN_GLOB; do
  [ -f "$run/report.json" ] || continue
  name=$(basename "$run")
  echo "=== repairs $name"
  "$WORK/hive-venv/bin/python" -m experiments.game_bench.medic \
    --run "$run" --out "$OUT_ROOT/$name" \
    --base-url "http://127.0.0.1:$PORT/v1/chat/completions" \
    --teacher-model facet --temperature 0.1 --teacher-seed 7001 \
    --max-tokens 8192 --max-attempts 3 || echo "REPAIR_RUN_FAILED $name"
done

# Merge per-run exports into one pair of JSONL files.
"$WORK/hive-venv/bin/python" - "$OUT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
exports = root / "exports"
exports.mkdir(exist_ok=True)
for name in ("repairs-attempts", "repairs-artifacts"):
    rows = []
    seen = set()
    for path in sorted(root.glob(f"*/exports/{name}.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row.get("record_id"), row.get("attempt"))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    (exports / f"{name}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    print(name, len(rows))
PY

echo "TRAIN_REPAIRS_DONE"
