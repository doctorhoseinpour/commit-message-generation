#!/usr/bin/env bash
# Generate CMMS (candidate B) then MMS (candidate C) method summaries for ALL 366 commits,
# faithful few-shot, against the local Llama-3.1-8B vLLM server. Run in a terminal and watch:
#   ./analysis/context/run_summaries.sh
# Records per pipeline: peak GPU mem/util, total LLM calls, and total token cost (prompt/completion).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
M="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
BASE="http://0.0.0.0:8001/v1"
W=32
OUT=analysis/context/out

# --- 0. server must be serving Llama on 8001 ---
if ! curl -s --max-time 5 "$BASE/models" -H "Authorization: Bearer lm-studio" | grep -q "Llama"; then
  echo "ERROR: no Llama SLM on $BASE. Start it first (separate terminal), wait for 'startup complete':"
  echo "  SLM_MODEL=$M SLM_MAXLEN=16384 nohup ./analysis/fidex/serve_slm.sh > /tmp/slm.log 2>&1 &"
  exit 1
fi
echo "server OK: $(curl -s "$BASE/models" -H 'Authorization: Bearer lm-studio' | grep -o '"id":"[^"]*"' | head -1)"

run() {  # $1=pipeline  $2=expected-calls
  local p="$1"
  local exp="$2"
  local gpulog="/tmp/gpu_$p.log"
  echo
  echo "=================== $p  (366 commits, ~$exp calls) ==================="
  date +"start %T"
  # background GPU sampler: append "mem_used_MiB, util_%" every 2s until killed
  ( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 2; done ) > "$gpulog" 2>/dev/null &
  local sampler=$!
  time $PY analysis/context/gen_summaries.py \
      --pipeline "$p" --all --shots 10 --workers "$W" \
      --model "$M" --base-url "$BASE" --out "summaries_$p.jsonl"
  local rc=$?
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  date +"end   %T"
  # peak GPU from the sampler log; merge into the stats json that gen_summaries wrote
  local maxmem maxutil
  maxmem=$(awk -F, '{gsub(/ /,"",$1); if($1+0>m)m=$1+0} END{print m+0}' "$gpulog")
  maxutil=$(awk -F, '{gsub(/ /,"",$2); if($2+0>u)u=$2+0} END{print u+0}' "$gpulog")
  $PY - "$p" "$maxmem" "$maxutil" <<'PY'
import json, sys
p, mem, util = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = f"analysis/context/out/summaries_{p}.stats.json"
d = json.load(open(f)); d["gpu_peak_mib"] = mem; d["gpu_peak_util"] = util
json.dump(d, open(f, "w"), indent=2)
print(f">>> {p}: peak GPU {mem} MiB / {util}%  |  calls={d['llm_calls']:,}  total_tokens={d['total_tokens']:,}")
PY
  return $rc
}

run cmms 28984
run mms  38500

echo
echo "============================ FINAL SUMMARY ============================"
$PY - <<'PY'
import json
from pathlib import Path
print(f"{'pipeline':<8} {'commits':>7} {'llm_calls':>10} {'prompt_tok':>12} {'compl_tok':>11} {'total_tok':>12} {'gpu_MiB':>8} {'gpu%':>5} {'too_long':>8}")
for p in ("cmms", "mms"):
    f = Path(f"analysis/context/out/summaries_{p}.stats.json")
    if not f.exists():
        print(f"{p:<8}  (no stats — run did not finish)"); continue
    d = json.load(open(f))
    print(f"{p:<8} {d['commits']:>7} {d['llm_calls']:>10,} {d['prompt_tokens']:>12,} "
          f"{d['completion_tokens']:>11,} {d['total_tokens']:>12,} "
          f"{d.get('gpu_peak_mib','?'):>8} {d.get('gpu_peak_util','?'):>5} {d['too_long']:>8}")
PY
echo
wc -l $OUT/summaries_cmms.jsonl $OUT/summaries_mms.jsonl 2>/dev/null
