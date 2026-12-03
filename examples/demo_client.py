"""End-to-end API demo + consistency check for the two-service stack.

Runs the three shipped request files against a running decode service
(``http://127.0.0.1:8000`` by default; override with ``BASE_URL``)::

    .venv/bin/python examples/demo_client.py
    BASE_URL=http://host:8000 .venv/bin/python examples/demo_client.py

For every scenario it:

1. POSTs the exact example request to ``/complete``;
2. prints the handoff status and reused/recomputed token counts;
3. independently runs the same fixed model as a single-process greedy
   generator (``scripts/reference_greedy`` logic via ``app.model``);
4. asserts the API continuation token ids are exactly equal to the
   single-process greedy result.

Exits non-zero if any HTTP call fails or any continuation differs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import weights_path  # noqa: E402
from app.model import CausalLM, greedy_generate  # noqa: E402

REQUEST_DIR = ROOT / "examples" / "requests"
SCENARIOS = [
    ("normal", "normal.json", "正常交接"),
    ("delayed_tail", "delayed_tail.json", "延迟末段-超时接手"),
    ("disconnect", "disconnect.json", "传输断开接手"),
]


def load_request(name: str) -> dict:
    return json.loads((REQUEST_DIR / name).read_text(encoding="utf-8"))


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    base = base.rstrip("/")
    model = CausalLM.load(weights_path())
    print(f"# Work-order prefill handoff demo  base={base}")
    print(f"# model={model.cfg.model_name} sha256={model.weights_sha256()[:16]} "
          f"vocab={model.cfg.vocab_size}")

    failures = 0
    with httpx.Client(base_url=base, timeout=httpx.Timeout(30.0)) as client:
        try:
            health = client.get("/healthz").json()
            print(f"# health: decode status={health['status']} "
                  f"prefill_url={health['prefill_base_url']}")
        except Exception as exc:  # noqa: BLE001
            print(f"!! cannot reach decode service at {base}: {type(exc).__name__}: {exc}")
            print("   start the stack with: docker compose up --build  "
                  "or  bash scripts/run_local_stack.sh")
            return 2

        for key, filename, label in SCENARIOS:
            payload = load_request(filename)
            print("\n" + "=" * 78)
            print(f"[{key}] {label}  request_id={payload['request_id']}")
            print(f"  prompt_tokens={len(payload['tokens'])} "
                  f"max_new_tokens={payload['max_new_tokens']} "
                  f"prefill_wait_ms={payload['prefill_wait_ms']} "
                  f"batch_size={payload['batch_size']} "
                  f"options={payload.get('prefill_options', {})}")

            t0 = time.perf_counter()
            resp = client.post("/complete", json=payload)
            wall = (time.perf_counter() - t0) * 1000
            if resp.status_code != 200:
                print(f"  HTTP {resp.status_code}: {resp.text[:500]}")
                failures += 1
                continue
            data = resp.json()

            print(f"  status={data['status']}")
            print(f"  message={data['status_message']}")
            print(
                "  weights: "
                f"verified={data.get('weights_verified')} "
                f"reused={data.get('weights_reused')} "
                f"fallback_reason={data.get('fallback_reason')} "
                f"decode_sha={data.get('decode_weights_sha256')} "
                f"prefill_sha={data.get('prefill_weights_sha256')} "
                f"unverified_batches_ignored={data.get('unverified_batches_ignored', 0)}"
            )
            print(f"  reused_prompt_tokens={data['reused_prompt_tokens']}  "
                  f"recomputed_prompt_tokens={data['recomputed_prompt_tokens']}  "
                  f"batches={data['batches_received']}/{data['batches_expected']}  "
                  f"late_ignored={data['late_batches_ignored']}")
            print(f"  elapsed: decision={data['decision_elapsed_ms']}ms "
                  f"total={data['total_elapsed_ms']}ms  client_wall={wall:.0f}ms")
            if data.get("prefill_error"):
                print(f"  prefill_error={data['prefill_error']}")
            print(f"  continuation_ids={data['continuation_token_ids']}")
            print(f"  continuation_text={data['continuation_text']!r}")

            # Independent single-process greedy oracle with identical params.
            ref_ids, _ = greedy_generate(
                model,
                payload["tokens"],
                max_new_tokens=payload["max_new_tokens"],
                batch_size=payload["batch_size"],
                eos_token_id=payload.get("eos_token_id"),
            )
            match = ref_ids == data["continuation_token_ids"]
            print(f"  reference_ids={ref_ids}")
            print(f"  CONSISTENCY: {'MATCH ✅ (exact token equality)' if match else 'MISMATCH ❌'}")
            if not match:
                failures += 1
                for i, (a, b) in enumerate(zip(ref_ids, data["continuation_token_ids"])):
                    if a != b:
                        print(f"    first divergence at step {i}: reference={a} api={b}")
                        break

    print("\n" + "=" * 78)
    if failures:
        print(f"DEMO RESULT: {failures} scenario(s) failed")
        return 1
    print("DEMO RESULT: all 3 scenarios returned continuations exactly matching "
          "single-process greedy generation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
