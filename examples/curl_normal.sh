#!/usr/bin/env bash
# Normal handoff example: the prefill process delivers every KV batch well
# within prefill_wait_ms; the decode service returns status
# "handoff_complete" with reused_prompt_tokens == prompt_tokens and
# recomputed_prompt_tokens == 0.
#
# Usage: examples/curl_normal.sh [BASE_URL]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${1:-${BASE_URL:-http://127.0.0.1:8000}}"

echo "== POST ${BASE}/complete  (normal handoff, long work-order prompt) =="
curl -sS --fail-with-body \
  -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/normal.json" \
  | python3 -m json.tool
