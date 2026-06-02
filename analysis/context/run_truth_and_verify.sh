#!/usr/bin/env bash
# Finish the ground-truth build + verify the tokenless reconstruction, using $GH_TOKEN from the env.
# Usage:
#   export GH_TOKEN=ghp_xxx
#   ./analysis/context/run_truth_and_verify.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
PARENTS=analysis/context/cache/parents.json

# --- 0. token present? ---
if [ -z "${GH_TOKEN:-}" ]; then
  echo "ERROR: GH_TOKEN is empty. Run:  export GH_TOKEN=ghp_yourtoken   then re-run this script." >&2
  exit 1
fi

# --- 1. confirm the token is actually AUTHENTICATED (limit 5000, not the 60 unauth cap) ---
echo "== checking auth =="
LIMIT=$(curl -s -H "Authorization: Bearer ${GH_TOKEN}" https://api.github.com/rate_limit \
        | $PY -c "import sys,json; print(json.load(sys.stdin)['resources']['core']['limit'])")
echo "GitHub core rate limit for this token: ${LIMIT}/hr"
if [ "${LIMIT}" -lt 1000 ]; then
  echo "ERROR: limit is ${LIMIT} -> token NOT authenticated (unauth cap is 60). Fix the token and re-run." >&2
  echo "       (no parent lookups attempted, so nothing was wasted.)" >&2
  exit 1
fi
echo "OK: authenticated."

# --- 2. purge the cached NULL parents from the failed unauth run so they get re-fetched ---
if [ -f "$PARENTS" ]; then
  BEFORE=$($PY -c "import json;print(len(json.load(open('$PARENTS'))))")
  $PY -c "
import json
p=json.load(open('$PARENTS'))
kept={k:v for k,v in p.items() if v}      # drop null/empty parents
json.dump(kept, open('$PARENTS','w'))
print(f'parents.json: purged {len(p)-len(kept)} null entries, kept {len(kept)} good ones')
"
fi

# --- 3. finish the truth build (incremental: cached parents/files are reused) ---
echo "== building ground truth (real parent blobs) =="
GH_TOKEN="${GH_TOKEN}" $PY analysis/context/build_code_context.py --all --out code_context_366_truth.jsonl

# --- 4. verify reconstruction vs ground truth across all 366 ---
echo "== verifying reconstruction vs ground truth =="
$PY analysis/context/verify_reconstruction.py
