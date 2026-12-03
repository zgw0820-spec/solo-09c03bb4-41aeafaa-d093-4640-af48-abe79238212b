"""End-to-end tests against the real two-service HTTP stack.

Both services run as uvicorn servers (see conftest.py); the decode service
calls the prefill service over real HTTP/NDJSON exactly as in Docker Compose.
Every scenario compares the API continuation with the single-process
greedy reference using the same fixed weights.
"""
from __future__ import annotations

import httpx
import pytest

from app.model import CausalLM, greedy_generate
from app.tokenizer import DEFAULT_TOKENIZER, WORKORDER_PROMPT


def _reference(model: CausalLM, tokens: list[int], steps: int, batch_size: int) -> list[int]:
    ids, _ = greedy_generate(model, tokens, steps, batch_size=batch_size)
    return ids


def test_health_endpoints(stack: dict[str, str], api_client: httpx.Client):
    r = api_client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "decode-api"
    assert "127.0.0.1" in body["prefill_base_url"]

    pre = httpx.get(f"{stack['prefill']}/healthz", timeout=5)
    assert pre.status_code == 200
    assert pre.json()["service"] == "prefill"


def test_normal_handoff_long_prompt_matches_reference(
    api_client: httpx.Client, model: CausalLM
):
    tokens = DEFAULT_TOKENIZER.encode(WORKORDER_PROMPT)  # 163 tokens
    payload = {
        "request_id": "pytest-normal",
        "tokens": tokens,
        "max_new_tokens": 24,
        "prefill_wait_ms": 10_000,
        "batch_size": 8,
    }
    r = api_client.post("/complete", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()

    assert data["status"] == "handoff_complete"
    assert data["prompt_tokens"] == len(tokens)
    assert data["reused_prompt_tokens"] == len(tokens)
    assert data["recomputed_prompt_tokens"] == 0
    assert data["batches_received"] == (len(tokens) + 7) // 8
    assert data["late_batches_ignored"] == 0
    assert len(data["continuation_token_ids"]) == 24

    ref_chunked = _reference(model, tokens, 24, 8)
    assert data["continuation_token_ids"] == ref_chunked

    # Stronger oracle: one-shot full-prompt single-process forward.
    ref_full = _reference(model, tokens, 24, len(tokens))
    assert data["continuation_token_ids"] == ref_full


def test_delayed_tail_timeout_takeover_counts_and_equality(
    api_client: httpx.Client, model: CausalLM
):
    # Exactly 40 tokens -> 5 batches of 8.  First 4 batches (32 tokens) arrive
    # on the 120 ms spacing; the last batch is delayed 1500 ms.  The 700 ms
    # cap expires after batch 3, so the first missing position is 32 and the
    # 8-token tail is recomputed by the decode process.
    tokens = list(range(4, 44))
    payload = {
        "request_id": "pytest-delayed-tail",
        "tokens": tokens,
        "max_new_tokens": 16,
        "prefill_wait_ms": 700,
        "batch_size": 8,
        "prefill_options": {"interval_ms": 120, "tail_delay_ms": 1500},
    }
    r = api_client.post("/complete", json=payload, timeout=30)
    assert r.status_code == 200, r.text
    data = r.json()

    assert data["status"] == "takeover_timeout", data
    assert data["reused_prompt_tokens"] == 32
    assert data["recomputed_prompt_tokens"] == 8
    assert data["batches_received"] == 4
    assert data["reused_prompt_tokens"] + data["recomputed_prompt_tokens"] == len(tokens)
    # Must not have waited for the 1500 ms-delayed tail.
    assert data["total_elapsed_ms"] < 1500

    ref = _reference(model, tokens, 16, 8)
    assert data["continuation_token_ids"] == ref


def test_disconnect_takeover_counts_and_equality(
    api_client: httpx.Client, model: CausalLM
):
    # 48 tokens -> 6 batches; prefill drops after 4 batches (prefix 32).
    tokens = list(range(4, 52))
    payload = {
        "request_id": "pytest-disconnect",
        "tokens": tokens,
        "max_new_tokens": 16,
        "prefill_wait_ms": 3000,
        "batch_size": 8,
        "prefill_options": {"disconnect_after_batches": 4},
    }
    r = api_client.post("/complete", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()

    assert data["status"] == "takeover_disconnect"
    assert data["reused_prompt_tokens"] == 32
    assert data["recomputed_prompt_tokens"] == 16
    assert data["batches_received"] == 4
    assert data["prefill_error"]

    ref = _reference(model, tokens, 16, 8)
    assert data["continuation_token_ids"] == ref


def test_text_input_path(api_client: httpx.Client, model: CausalLM):
    text = "工单补全：3号楼2号电梯12层异响，开门延迟3秒。"
    payload = {
        "text": text,
        "max_new_tokens": 12,
        "prefill_wait_ms": 5000,
        "batch_size": 8,
    }
    r = api_client.post("/complete", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()

    tokens = DEFAULT_TOKENIZER.encode(text)
    assert data["prompt_tokens"] == len(tokens)
    assert data["text_unknown_chars"] == 0
    assert data["status"] == "handoff_complete"
    ref = _reference(model, tokens, 12, 8)
    assert data["continuation_token_ids"] == ref
    assert data["continuation_text"] == DEFAULT_TOKENIZER.decode(
        data["continuation_token_ids"]
    )


def test_validation_errors(api_client: httpx.Client):
    # Out-of-vocabulary token id -> 400.
    r = api_client.post(
        "/complete", json={"tokens": [1, 99999], "max_new_tokens": 4}
    )
    assert r.status_code == 400

    # Neither tokens nor text -> 400 from the handler.
    r = api_client.post("/complete", json={"max_new_tokens": 4})
    assert r.status_code == 400

    # Step count out of range -> 422 by pydantic.
    r = api_client.post(
        "/complete", json={"tokens": [1, 2, 3], "max_new_tokens": 0}
    )
    assert r.status_code == 422

    # Wait cap above limit -> 422.
    r = api_client.post(
        "/complete",
        json={"tokens": [1, 2, 3], "prefill_wait_ms": 10_000_000},
    )
    assert r.status_code == 422


def test_prompt_plus_steps_exceeds_context(api_client: httpx.Client):
    tokens = [4 + (i % 400) for i in range(1000)]  # all valid ids, length 1000
    r = api_client.post(
        "/complete",
        json={"tokens": tokens, "max_new_tokens": 128, "prefill_wait_ms": 1000},
    )
    assert r.status_code == 400
