#!/usr/bin/env bash
# Mixed-weight-version handoff example.
#
# Run the optional Compose profile first (the default `docker compose up`
# stack uses identical weights on both ends and cannot reproduce this):
#
#   docker compose --profile mixed up --build -d
#
# That starts an extra pair:
#   prefill-v2  (127.0.0.1:8002) loaded with app/weights/model_weights_v2.npz
#               (a deliberately different weight set, same shapes/dtype)
#   decode-mixed(127.0.0.1:8003) still running the committed v1 weights,
#               pointing at prefill-v2.
#
# The decode service sees the prefill stream's weights digest on the first
# frame, finds it different from its own loaded digest, refuses to reuse any
# remote KV/logits and re-prefills the whole prompt locally with its own
# weights.  Expected response fields:
#   status                 = "takeover_disconnect"
#   fallback_reason        = "weights_mismatch"
#   weights_verified       = false
#   weights_reused         = false
#   reused_prompt_tokens   = 0
#   recomputed_prompt_tokens = prompt_tokens (full local re-prefill)
# and the continuation equals a single-process greedy run with the decode
# (v1) weights.
#
# Usage: examples/curl_mixed_version.sh [BASE_URL]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${1:-${BASE_URL:-http://127.0.0.1:8003}}"

echo "== POST ${BASE}/complete  (wrong-version prefill -> full local re-prefill) =="
curl -sS --fail-with-body \
  -X POST "${BASE}/complete" \
  -H "Content-Type: application/json" \
  --data @"${ROOT}/examples/requests/mixed_version.json" \
  | python3 -m json.tool
