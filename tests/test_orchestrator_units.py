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
    *,
    weights_digest: str | None = None,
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
    env = {
        "type": "batch",
        "request_id": "unit",
        "seq": seq,
        "start": start,
        "end": end,
        "layers": encode_kv_batch(chunk_k, chunk_v),
        "tail_logits": encode_array(logits),
    }
    if weights_digest is not None:
        env["weights_sha256"] = weights_digest
    return env


def _meta_envelope(model: CausalLM, *, digest: str | None = None) -> dict[str, Any]:
    return {
        "type": "meta",
        "request_id": "unit",
        "model_name": model.cfg.model_name,
        "weights_sha256": model.weights_sha256() if digest is None else digest,
    }


def _build_stream_envelopes(
    model: CausalLM,
    tokens: list[int],
    batch_size: int,
    *,
    emit_batches: int | None = None,
    done: bool = True,
    include_meta: bool = True,
    meta_digest: str | None = None,
    batch_digest: str | None = ...,  # type: ignore[assignment]
    done_digest: str | None = ...,  # type: ignore[assignment]
) -> list[dict[str, Any]]:
    """Build the same envelope sequence the prefill server would send.

    By default a leading ``meta`` frame and every ``batch``/``done`` frame
    carry the model's real digest.  Override any of them to simulate a
    wrong-version prefill or a lost/unverifiable digest.
    """
    own_digest = model.weights_sha256()
    if batch_digest is ...:  # type: ignore[comparison-overlap]
        batch_digest = own_digest
    if done_digest is ...:  # type: ignore[comparison-overlap]
        done_digest = own_digest

    cache = KVCache(model.cfg)
    bounds = [(lo, min(lo + batch_size, len(tokens))) for lo in range(0, len(tokens), batch_size)]
    envelopes: list[dict[str, Any]] = []
    if include_meta:
        envelopes.append(_meta_envelope(model, digest=meta_digest))
    last_logits = None
    for seq, (start, end) in enumerate(bounds):
        if emit_batches is not None and seq >= emit_batches:
            break
        env = _batch_envelope(
            model, cache, tokens, seq, start, end, weights_digest=batch_digest
        )
        envelopes.append(env)
        last_logits = decode_array(env["tail_logits"])
    if done and (emit_batches is None or emit_batches >= len(bounds)):
        done_env = {
            "type": "done",
            "request_id": "unit",
            "prompt_len": len(tokens),
            "batch_size": batch_size,
            "num_batches": len(bounds),
            "last_logits": encode_array(last_logits),
        }
        if done_digest is not None:
            done_env["weights_sha256"] = done_digest
        envelopes.append(done_env)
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
    )[4]
    envs.append(late)
    delays = [0.0, 0.0, 0.0, 0.0, 0.5]
    stream = ScriptedStream(envs, delays=delays)

    result = _run(model, tokens, stream, prefill_wait_ms=80)

    assert result.status == STATUS_TIMEOUT
    assert result.weights_verified is True
    assert result.weights_reused is True
    assert result.fallback_reason == "wait_timeout"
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
    assert data["weights_verified"] is True
    assert data["weights_reused"] is True
    assert data["fallback_reason"] is None
    assert data["decode_weights_sha256"] == model.weights_sha256()[:16]
    assert data["prefill_weights_sha256"] == model.weights_sha256()[:16]
    assert data["unverified_batches_ignored"] == 0


def test_full_handoff_reports_verified_digest(model: CausalLM):
    tokens = list(range(4, 20))
    envs = _build_stream_envelopes(model, tokens, 8)
    result = _run(model, tokens, ScriptedStream(envs))
    assert result.status == STATUS_COMPLETE
    assert result.weights_verified is True
    assert result.weights_reused is True
    assert result.prefill_weights_sha256 == model.weights_sha256()[:16]
    assert result.decode_weights_sha256 == model.weights_sha256()[:16]


def test_wrong_digest_in_meta_forces_full_local_recompute(model: CausalLM, tmp_path):
    """A wrong-version prefill must contribute zero reused KV/logits."""
    v2_path = tmp_path / "v2.npz"
    from scripts.build_weights import build

    build(seed=73, out_path=v2_path)
    model_v2 = CausalLM.load(v2_path)
    assert model_v2.weights_sha256() != model.weights_sha256()

    tokens = list(range(4, 44))  # 40 tokens
    # Stream framed exactly like a real prefill, but every digest is v2's.
    envs = _build_stream_envelopes(
        model_v2,
        tokens,
        8,
        meta_digest=model_v2.weights_sha256(),
        batch_digest=model_v2.weights_sha256(),
        done_digest=model_v2.weights_sha256(),
    )
    stream = ScriptedStream(envs)
    result = _run(model, tokens, stream)

    assert result.status == STATUS_DISCONNECT
    assert result.fallback_reason == "weights_mismatch"
    assert result.weights_verified is False
    assert result.weights_reused is False
    # Nothing from the remote stream is trusted: full local re-prefill.
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == len(tokens)
    assert result.batches_received == 0
    assert result.prefill_weights_sha256 == model_v2.weights_sha256()[:16]
    assert result.decode_weights_sha256 == model.weights_sha256()[:16]
    assert "权重" in result.status_message

    # The continuation must equal a single-process greedy run with the
    # *decode-side* (v1) weights, not the prefill-side v2 weights.
    ref_v1, _ = greedy_generate(model, tokens, 16, batch_size=8)
    ref_v2, _ = greedy_generate(model_v2, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref_v1
    assert result.continuation_token_ids != ref_v2


def test_wrong_digest_on_batch_frame_forces_full_recompute(model: CausalLM, tmp_path):
    from scripts.build_weights import build

    v2_path = tmp_path / "v2b.npz"
    build(seed=73, out_path=v2_path)
    model_v2 = CausalLM.load(v2_path)

    tokens = list(range(4, 36))  # 32 tokens, 4 batches
    # Meta matches (or is absent) but the batch frames carry v2's digest.
    envs = _build_stream_envelopes(
        model_v2,
        tokens,
        8,
        meta_digest=model.weights_sha256(),
        batch_digest=model_v2.weights_sha256(),
        done_digest=model_v2.weights_sha256(),
    )
    result = _run(model, tokens, ScriptedStream(envs))

    assert result.status == STATUS_DISCONNECT
    assert result.fallback_reason == "weights_mismatch"
    assert result.weights_reused is False
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == len(tokens)
    ref_v1, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref_v1


def test_mid_stream_digest_change_discards_collected_prefix(model: CausalLM, tmp_path):
    """If the stream changes identity mid-flight, even applied prefix KV is
    discarded and the whole prompt is re-prefilled locally."""
    from scripts.build_weights import build

    v2_path = tmp_path / "v2c.npz"
    build(seed=73, out_path=v2_path)
    model_v2 = CausalLM.load(v2_path)

    tokens = list(range(4, 36))  # 32 tokens, 4 batches of 8
    good = _build_stream_envelopes(model, tokens, 8, emit_batches=2, done=False)
    # Subsequent frames claim a different digest -> proven mismatch.
    bad = _build_stream_envelopes(
        model_v2,
        tokens,
        8,
        include_meta=False,
        batch_digest=model_v2.weights_sha256(),
        done_digest=model_v2.weights_sha256(),
    )
    stream = ScriptedStream(good + bad)
    result = _run(model, tokens, stream)

    assert result.fallback_reason == "weights_mismatch"
    assert result.weights_verified is False
    assert result.weights_reused is False
    # The two v1 batches (16 tokens) must have been discarded.
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == len(tokens)
    ref_v1, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref_v1


def test_unconfirmed_digest_full_recompute_on_disconnect(model: CausalLM):
    """Frames whose digest cannot be validated are not applied; an EOF before
    confirmation causes a full local re-prefill."""
    tokens = list(range(4, 36))  # 32 tokens
    # No meta frame and the batch frames carry a malformed (non-matching)
    # digest that can never equal the local one, so verification fails
    # without proving a concrete remote identity.
    envs = _build_stream_envelopes(
        model,
        tokens,
        8,
        include_meta=False,
        batch_digest="not-a-sha256-digest",
        done=False,
        emit_batches=2,
    )
    result = _run(model, tokens, ScriptedStream(envs), prefill_wait_ms=2000)

    assert result.status == STATUS_DISCONNECT
    assert result.fallback_reason == "weights_unconfirmed"
    assert result.weights_verified is False
    assert result.weights_reused is False
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == len(tokens)
    assert result.unverified_batches_ignored == 2
    assert result.batches_received == 0
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_unconfirmed_digest_full_recompute_on_timeout(model: CausalLM):
    tokens = list(range(4, 36))
    envs = _build_stream_envelopes(
        model,
        tokens,
        8,
        include_meta=False,
        batch_digest="not-a-sha256-digest",
        done=False,
        emit_batches=3,
    )
    # A fourth, late frame holds the stream open past the wait cap so the
    # deadline (not an EOF) ends the attempt.
    late = _build_stream_envelopes(
        model,
        tokens,
        8,
        include_meta=False,
        batch_digest="not-a-sha256-digest",
        done=False,
        emit_batches=4,
    )[3]
    envs.append(late)
    stream = ScriptedStream(envs, delays=[0.0, 0.0, 0.0, 0.5])
    result = _run(model, tokens, stream, prefill_wait_ms=50)

    assert result.status == STATUS_TIMEOUT
    assert result.fallback_reason == "weights_unconfirmed"
    assert result.weights_reused is False
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == len(tokens)
    assert result.unverified_batches_ignored == 3
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_done_without_digest_is_not_a_handoff(model: CausalLM):
    tokens = list(range(4, 20))
    # No trustworthy digest anywhere (no meta, malformed frame digests):
    # even a structurally complete done must not be accepted as a handoff.
    envs = _build_stream_envelopes(
        model,
        tokens,
        8,
        include_meta=False,
        batch_digest="not-a-sha256-digest",
        done_digest="not-a-sha256-digest",
    )
    result = _run(model, tokens, ScriptedStream(envs))

    assert result.status == STATUS_DISCONNECT
    assert result.fallback_reason == "weights_unconfirmed"
    assert result.weights_verified is False
    assert result.reused_prompt_tokens == 0
    assert result.recomputed_prompt_tokens == len(tokens)
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_verified_disconnect_keeps_contiguous_prefix(model: CausalLM):
    """Same-version stream that drops: verified prefix is still reusable."""
    tokens = list(range(4, 52))  # 48 tokens; 6 batches; drop after 4 -> 32
    envs = _build_stream_envelopes(model, tokens, 8, emit_batches=4, done=False)
    result = _run(model, tokens, ScriptedStream(envs), prefill_wait_ms=2000)

    assert result.status == STATUS_DISCONNECT
    assert result.weights_verified is True
    assert result.weights_reused is True
    assert result.reused_prompt_tokens == 32
    assert result.recomputed_prompt_tokens == 16
    ref, _ = greedy_generate(model, tokens, 16, batch_size=8)
    assert result.continuation_token_ids == ref


def test_loaded_digest_is_frozen_when_disk_file_changes(model: CausalLM, tmp_path):
    """Replacing the weights file on disk must not change the digest a loaded
    instance reports: it always describes the bytes actually read in."""
    original = model.weights_sha256()
    assert model.weights_path is not None
    # Copy the v1 file into a temp location, load it, then overwrite that
    # location with different (v2) bytes.
    v1_copy = tmp_path / "w.npz"
    import shutil

    shutil.copyfile(model.weights_path, v1_copy)
    loaded = CausalLM.load(v1_copy)
    assert loaded.weights_sha256() == original

    from scripts.build_weights import build

    build(seed=73, out_path=v1_copy)
    # The running instance still reports the originally loaded v1 digest.
    assert loaded.weights_sha256() == original
    assert loaded.model_info()["weights_sha256"] == original[:16]
    # A fresh load sees the new file and a different digest.
    reloaded = CausalLM.load(v1_copy)
    assert reloaded.weights_sha256() != original
