#!/usr/bin/env bash
# Delayed-tail example: the final KV batch is delayed past the
# prefill_wait_ms cap.  The decode service takes over with the contiguous
# prefix KV and recomputes the first missing suffix; the response reports
# the actual reused/recomputed token counts and the greedy continuation.
#
# Usage: examples/curl_delayed_tail.sh [BASE_URL]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${1:-${BASE_URL:-http://127.0.0.1:8000}}"

echo "== POST ${BASE}/complete  (delayed final KV batch -> timeout takeover) =="
curl -sS --fail-with-body \
  -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/delayed_tail.json" \
  | python3 -m json.tool
