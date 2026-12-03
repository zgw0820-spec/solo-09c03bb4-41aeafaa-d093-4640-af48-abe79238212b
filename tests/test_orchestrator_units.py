"""Orchestrator state-machine tests with scripted prefill streams.

These exercise the exact ``run_completion`` logic without HTTP: envelopes are
produced by the real model kernels and framed with the real codec, so the
tests also prove KV round-trip and takeover recomputation preserve greedy
equality.
"""
from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from app.kv_codec import decode_array, encode_array, encode_kv_batch
from app.model import CausalLM, KVCache, greedy_generate
from app.orchestrator import (
    STATUS_COMPLETE,
    STATUS_DISCONNECT,
    STATUS_TIMEOUT,
    CompletionParams,
    PrefixSink,
    run_completion,
)
from app.tokenizer import DEFAULT_TOKENIZER


class ScriptedStream:
    """Fake NDJSON stream: yields scripted envelopes, optional per-step delay."""

    def __init__(
        self,
        envelopes: list[dict[str, Any]],
        delays: list[float] | None = None,
        *,
        open_error: Exception | None = None,
    ):
        self._envelopes = envelopes
        self._delays = delays or [0.0] * len(envelopes)
        self._open_error = open_error
        self.idx = 0
        self.closed = False

    async def open(self) -> None:
        if self._open_error is not None:
            raise self._open_error

    async def next_envelope(self) -> dict[str, Any]:
        if self.idx >= len(self._envelopes):
            raise StopAsyncIteration
        delay = self._delays[self.idx] if self.idx < len(self._delays) else 0.0
        if delay:
            await asyncio.sleep(delay)
        env = self._envelopes[self.idx]
        self.idx += 1
        return env

    async def aclose(self) -> None:
        self.closed = True


def _batch_envelope(
    model: CausalLM,
    cache: KVCache,
    tokens: list[int],
    seq: int,
    start: int,
    end: int,
) -> dict[str, Any]:
    logits = model.prefill_chunk(tokens[start:end], cache)
    batch = end - start
    n_layers = model.cfg.n_layers
    chunk_k = [
        cache.k[layer][cache.length - batch : cache.length].copy() for layer in range(n_layers)
    ]
    chunk_v = [
        cache.v[layer][cache.length - batch : cache.length].copy() for layer in range(n_layers)
    ]
    return {
        "type": "batch",
        "request_id": "unit",
        "seq": seq,
        "start": start,
        "end": end,
        "layers": encode_kv_batch(chunk_k, chunk_v),
        "tail_logits": encode_array(logits),
    }


def _build_stream_envelopes(
    model: CausalLM,
    tokens: list[int],
    batch_size: int,
    *,
    emit_batches: int | None = None,
    done: bool = True,
) -> list[dict[str, Any]]:
    """Build the same envelope sequence the prefill server would send."""
    cache = KVCache(model.cfg)
    bounds = [(lo, min(lo + batch_size, len(tokens))) for lo in range(0, len(tokens), batch_size)]
    envelopes: list[dict[str, Any]] = []
    last_logits = None
    for seq, (start, end) in enumerate(bounds):
        if emit_batches is not None and seq >= emit_batches:
            break
        env = _batch_envelope(model, cache, tokens, seq, start, end)
        envelopes.append(env)
        last_logits = decode_array(env["tail_logits"])
    if done and (emit_batches is None or emit_batches >= len(bounds)):
        envelopes.append(
            {
                "type": "done",
                "request_id": "unit",
                "prompt_len": len(tokens),
                "batch_size": batch_size,
                "num_batches": len(bounds),
                "last_logits": encode_array(last_logits),
            }
        )
    return envelopes


def _run(model: CausalLM, tokens: list[int], stream: ScriptedStream, **params: Any):
    defaults = dict(
        max_new_tokens=16,
        prefill_wait_ms=5000,
        batch_size=8,
    )
    defaults.update(params)
    p = CompletionParams(tokens=tokens, **defaults)
    return asyncio.run(
        run_completion(
            model=model,
            tokenizer=DEFAULT_TOKENIZER,
            params=p,
            stream_factory=lambda _payload: stream,
        )
    )


def test_full_handoff_exact_match(model: CausalLM):
    tokens = list(range(4, 44))  # 40 valid ascii-ish ids, 5 batches of 8
    envs = _build_stream_envelopes(model, tokens, 8)
    stream = ScriptedStream(envs)
    result = _run(model, tokens, stream)

    assert result.status == STATUS_COMPLETE
    assert result.reused_prompt_tokens == 40
    assert result.recomputed_prompt_tokens == 0
    assert result.batches_received == 5
    assert stream.closed is True

    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_timeout_takeover_from_first_missing(model: CausalLM):
    tokens = list(range(4, 44))  # 40 tokens; cut after 3 batches -> prefix 24
    envs = _build_stream_envelopes(model, tokens, 8, emit_batches=3, done=False)
    # The 4th envelope (batch starting at 24) is "late": far beyond the cap.
    late = _build_stream_envelopes(
        model, tokens, 8, emit_batches=4, done=False
    )[3]
    envs.append(late)
    delays = [0.0, 0.0, 0.0, 0.5]
    stream = ScriptedStream(envs, delays=delays)

    result = _run(model, tokens, stream, prefill_wait_ms=80)

    assert result.status == STATUS_TIMEOUT
    assert result.reused_prompt_tokens == 24
    assert result.recomputed_prompt_tokens == 16
    assert result.batches_received == 3
    assert stream.closed is True

    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_disconnect_eof_takeover(model: CausalLM):
    tokens = list(range(4, 52))  # 48 tokens; 6 batches; drop after 4 -> prefix 32
    envs = _build_stream_envelopes(model, tokens, 8, emit_batches=4, done=False)
    stream = ScriptedStream(envs)
    result = _run(model, tokens, stream, prefill_wait_ms=2000)

    assert result.status == STATUS_DISCONNECT
    assert "ended before done" in (result.prefill_error or "")
    assert result.reused_prompt_tokens == 32
    assert result.recomputed_prompt_tokens == 16

    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_prefill_unreachable_full_recompute(model: CausalLM):
    tokens = list(range(4, 20))  # 16 tokens, 2 batches
    stream = ScriptedStream([], open_error=ConnectionRefusedError("mock refused"))
    result = _run(model, tokens, stream)

    assert result.status == STATUS_DISCONNECT
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == 16

    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_sink_rejects_late_batch_after_takeover(model: CausalLM):
    from app.model import KVCache

    builder_cache = KVCache(model.cfg)  # used only to synthesize envelopes
    sink_cache = KVCache(model.cfg)     # the context under test
    sink = PrefixSink(sink_cache)
    tokens = list(range(4, 20))
    env0 = _batch_envelope(model, builder_cache, tokens, 0, 0, 8)
    env_late = _batch_envelope(model, builder_cache, tokens, 1, 8, 16)

    assert sink.accept_batch(env0) is True
    assert sink.prefix_length == 8
    sink.takeover()
    # A late prefill batch arriving after takeover must not mutate context.
    assert sink.accept_batch(env_late) is False
    assert sink.prefix_length == 8
    assert sink.late_batches_ignored == 1


def test_sink_rejects_gap_batch(model: CausalLM):
    from app.model import KVCache

    builder_cache = KVCache(model.cfg)
    sink_cache = KVCache(model.cfg)
    sink = PrefixSink(sink_cache)
    tokens = list(range(4, 20))
    env_gap = _batch_envelope(model, builder_cache, tokens, 1, 8, 16)  # no batch 0
    assert sink.accept_batch(env_gap) is False
    assert sink.prefix_length == 0
    assert sink.late_batches_ignored == 1


def test_result_dict_has_required_counts(model: CausalLM):
    tokens = DEFAULT_TOKENIZER.encode("工单补全：电梯异响")
    envs = _build_stream_envelopes(model, tokens, 8)
    result = _run(model, tokens, ScriptedStream(envs), max_new_tokens=8)
    data = result.to_response_dict()
    assert data["reused_prompt_tokens"] == len(tokens)
    assert data["recomputed_prompt_tokens"] == 0
    assert len(data["continuation_token_ids"]) == 8
    assert isinstance(data["continuation_text"], str)
    assert data["model"]["weights_sha256"]
