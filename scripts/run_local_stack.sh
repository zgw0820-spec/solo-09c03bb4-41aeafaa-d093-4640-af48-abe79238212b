#!/usr/bin/env bash
# Start the two services as ordinary local processes (used for self-testing
# in environments without Docker).  In production/demo use:
#     docker compose up --build
#
#   prefill : http://127.0.0.1:8001  (POST /prefill/stream, GET /healthz)
#   decode  : http://127.0.0.1:8000  (POST /complete,        GET /healthz)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PREFILL_BASE_URL="${PREFILL_BASE_URL:-http://127.0.0.1:8001}"
PREFILL_PORT="${PREFILL_PORT:-8001}"
API_PORT="${API_PORT:-8000}"

echo "[stack] using python: $PY"
echo "[stack] starting prefill on 127.0.0.1:${PREFILL_PORT}"
"$PY" -m uvicorn app.prefill_server:app \
  --host 127.0.0.1 --port "$PREFILL_PORT" --log-level info &
PREFILL_PID=$!

cleanup() {
  echo "[stack] shutting down"
  kill "$PREFILL_PID" "$API_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

# Wait for prefill health before starting the decode API.
for i in $(seq 1 60); do
  if "$PY" -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:${PREFILL_PORT}/healthz', timeout=2).status==200 else 1)" 2>/dev/null; then
    echo "[stack] prefill healthy"
    break
  fi
  if ! kill -0 "$PREFILL_PID" 2>/dev/null; then
    echo "[stack] prefill process exited early" >&2
    exit 1
  fi
  sleep 0.25
done

echo "[stack] starting decode API on 127.0.0.1:${API_PORT} (PREFILL_BASE_URL=${PREFILL_BASE_URL})"
"$PY" -m uvicorn app.api_server:app \
  --host 127.0.0.1 --port "$API_PORT" --log-level info &
API_PID=$!

for i in $(seq 1 60); do
  if "$PY" -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:${API_PORT}/healthz', timeout=2).status==200 else 1)" 2>/dev/null; then
    echo "[stack] decode API healthy; try: bash examples/curl_normal.sh"
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "[stack] decode API process exited early" >&2
    exit 1
  fi
  sleep 0.25
done

wait
