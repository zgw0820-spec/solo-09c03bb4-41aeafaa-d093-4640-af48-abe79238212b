#!/usr/bin/env bash
# Transport-disconnect example: prefill emits 4 of 6 KV batches then drops
# the stream without a terminal done.  The decode service takes over from the
# contiguous 32-token prefix and recomputes the remaining 15 tokens.
#
# Usage: examples/curl_disconnect.sh [BASE_URL]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${1:-${BASE_URL:-http://127.0.0.1:8000}}"

echo "== POST ${BASE}/complete  (prefill stream dropped -> disconnect takeover) =="
curl -sS --fail-with-body \
  -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/disconnect.json" \
  | python3 -m json.tool
