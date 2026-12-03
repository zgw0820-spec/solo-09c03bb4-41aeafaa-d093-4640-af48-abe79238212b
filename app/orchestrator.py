"""Decode-side orchestration: consume KV batches, hand off or take over.

The state machine is deliberately small and framework-free so it can be
unit-tested with scripted fake streams:

1. Open the prefill NDJSON stream with an overall deadline of
   ``prefill_wait_ms``.
2. **Weight-version gate.** The prefill process leads the stream with a
   ``meta`` envelope carrying the sha256 of the weights it actually loaded,
   and stamps the same digest on every ``batch``/``done`` envelope.  A KV
   batch or logits frame is only applied when the stream's digest is
   confirmed equal to the digest of the weights *this decode process* loaded.
   Batches seen before confirmation are counted but never touch the cache;
   a digest mismatch (leading frame, any batch, or ``done``) aborts reuse
   immediately and triggers a full local re-prefill.
3. Apply confirmed batch envelopes only when they continue the contiguous
   prefix (``start == cache.length``) and while the session is in
   ``streaming`` phase.  Out-of-order / gap / post-takeover batches are
   counted as ignored and never touch the KV cache.
4. A confirmed ``done`` envelope carrying the final prompt logits means a
   full handoff: all ``T`` prompt tokens are reused, 0 are recomputed.
5. Deadline expiry, clean EOF without ``done`` (transport drop) or a stream
   error triggers takeover: close the upstream stream, freeze the contiguous
   prefix KV ``[0, k)``, then recompute prompt tokens ``[k, T)`` with the
   *same chunk grid* (``batch_size``) used by prefill.  If the weights could
   never be confirmed (or were found mismatched), nothing from the remote
   stream is trusted: a fresh cache is built and all ``T`` tokens are
   re-prefilled locally with the decode process's own weights.
6. Greedy-decode ``max_new_tokens`` steps through the shared
   :func:`app.model.greedy_decode` kernel.

After takeover the sink phase flips to ``takeover``; even if a late batch
were somehow delivered to :meth:`PrefixSink.accept_batch` it is rejected.
Over HTTP the stream is additionally closed immediately, so late prefill
results cannot reach the context at all.  Because every reused frame is
proven to come from identical weights, the continuation is always the same
as a single-process greedy run with the decode-side weights.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import numpy as np

from .kv_codec import decode_array, decode_kv_batch
from .model import CausalLM, KVCache, greedy_decode
from .tokenizer import Tokenizer

STATUS_COMPLETE = "handoff_complete"
STATUS_TIMEOUT = "takeover_timeout"
STATUS_DISCONNECT = "takeover_disconnect"

# Why a remote stream was not (fully) reused.  ``status`` keeps its original
# three values; ``fallback_reason`` explains the fallback without changing the
# public request/response status contract.
FALLBACK_WEIGHTS_MISMATCH = "weights_mismatch"
FALLBACK_WEIGHTS_UNCONFIRMED = "weights_unconfirmed"
FALLBACK_WAIT_TIMEOUT = "wait_timeout"
FALLBACK_STREAM_DISCONNECT = "stream_disconnect"

STATUS_MESSAGES: dict[str, str] = {
    STATUS_COMPLETE: "预填进程在等待上限内交付了完整 KV 状态，且两端权重摘要一致，解码进程直接交接并生成续文。",
    STATUS_TIMEOUT: "等待完整预填状态超过上限，已沿用已核对权重一致的连续前缀 KV，从首个缺位补算提示词后续写。",
    STATUS_DISCONNECT: "预填传输断开或报错，已沿用已核对权重一致的连续前缀 KV，从首个缺位补算提示词后续写。",
}

# Appended to status_message when the version gate forces a full recompute.
MISMATCH_NOTE = "检测到预填端权重摘要与解码端实际加载的权重不一致，已丢弃全部远端 KV/logits，使用解码端权重从头预填。"
UNCONFIRMED_NOTE = "接手时仍无法确认预填端权重与解码端一致，未复用任何远端 KV/logits，已使用解码端权重从头预填。"


@dataclass
class CompletionParams:
    tokens: list[int]
    max_new_tokens: int = 32
    prefill_wait_ms: float = 1000.0
    batch_size: int = 8
    eos_token_id: int | None = None
    request_id: str | None = None
    interval_ms: float = 0.0
    tail_delay_ms: float = 0.0
    disconnect_after_batches: int | None = None


@dataclass
class CompletionResult:
    request_id: str
    status: str
    status_message: str
    prompt_tokens: int
    reused_prompt_tokens: int
    recomputed_prompt_tokens: int
    batches_received: int
    batches_expected: int
    late_batches_ignored: int
    prefill_wait_cap_ms: float
    decision_elapsed_ms: float
    total_elapsed_ms: float
    max_new_tokens: int
    continuation_token_ids: list[int]
    continuation_text: str
    model_info: dict[str, Any] = field(default_factory=dict)
    prefill_error: str | None = None
    text_unknown_chars: int = 0
    # Weight-version handoff gate.
    weights_verified: bool = False
    weights_reused: bool = False
    fallback_reason: str | None = None
    decode_weights_sha256: str = ""
    prefill_weights_sha256: str | None = None
    unverified_batches_ignored: int = 0

    def to_response_dict(self) -> dict[str, Any]:
        data = {
            "request_id": self.request_id,
            "status": self.status,
            "status_message": self.status_message,
            "prompt_tokens": self.prompt_tokens,
            "reused_prompt_tokens": self.reused_prompt_tokens,
            "recomputed_prompt_tokens": self.recomputed_prompt_tokens,
            "batches_received": self.batches_received,
            "batches_expected": self.batches_expected,
            "late_batches_ignored": self.late_batches_ignored,
            "prefill_wait_cap_ms": self.prefill_wait_cap_ms,
            "decision_elapsed_ms": round(self.decision_elapsed_ms, 3),
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "max_new_tokens": self.max_new_tokens,
            "continuation_token_ids": self.continuation_token_ids,
            "continuation_text": self.continuation_text,
            "text_unknown_chars": self.text_unknown_chars,
            "prefill_error": self.prefill_error,
            "weights_verified": self.weights_verified,
            "weights_reused": self.weights_reused,
            "fallback_reason": self.fallback_reason,
            "decode_weights_sha256": self.decode_weights_sha256,
            "prefill_weights_sha256": self.prefill_weights_sha256,
            "unverified_batches_ignored": self.unverified_batches_ignored,
            "model": self.model_info,
        }
        return data


class PrefixSink:
    """Applies ordered KV batch envelopes to a contiguous-prefix cache."""

    def __init__(self, cache: KVCache):
        self.cache = cache
        self.batches_applied = 0
        self.late_batches_ignored = 0
        self.phase = "streaming"  # "streaming" -> "takeover"

    def takeover(self) -> None:
        self.phase = "takeover"

    @property
    def prefix_length(self) -> int:
        return self.cache.length

    def accept_batch(self, env: dict[str, Any]) -> bool:
        """Apply one ``batch`` envelope if it extends the contiguous prefix.

        Returns ``True`` when applied.  Any batch arriving after takeover or
        violating contiguity is counted as ignored and leaves the cache
        untouched.
        """
        if self.phase != "streaming":
            self.late_batches_ignored += 1
            return False

        try:
            start = int(env["start"])
            end = int(env["end"])
            layers = env["layers"]
        except (KeyError, TypeError, ValueError):
            self.late_batches_ignored += 1
            return False

        if start != self.cache.length or end <= start:
            # Gap, overlap or out-of-order batch: the usable prefix is the
            # contiguous one already in the cache.
            self.late_batches_ignored += 1
            return False

        try:
            ks, vs = decode_kv_batch(layers)
            self.cache.append_chunk(ks, vs)
        except (ValueError, KeyError, TypeError):
            self.late_batches_ignored += 1
            return False

        self.batches_applied += 1
        return True


# A stream factory receives the NDJSON payload and returns an object with
# ``open()``, ``next_envelope()`` and ``aclose()`` (see HttpPrefillStream).
StreamFactory = Callable[[dict[str, Any]], Any]


def build_prefill_payload(params: CompletionParams, request_id: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "tokens": params.tokens,
        "batch_size": params.batch_size,
        "interval_ms": params.interval_ms,
        "tail_delay_ms": params.tail_delay_ms,
        "disconnect_after_batches": params.disconnect_after_batches,
    }


async def run_completion(
    model: CausalLM,
    tokenizer: Tokenizer,
    params: CompletionParams,
    stream_factory: StreamFactory,
) -> CompletionResult:
    loop = asyncio.get_running_loop()
    t_start = loop.time()
    request_id = params.request_id or uuid.uuid4().hex
    tokens = list(params.tokens)
    total_prompt = len(tokens)
    wait_s = max(0.0, params.prefill_wait_ms) / 1000.0
    deadline = t_start + wait_s

    # The digest of the weights this decode process actually loaded; frozen
    # at model load time, so replacing the disk file cannot change it.
    local_digest = model.weights_sha256()

    cache = KVCache(model.cfg)
    sink = PrefixSink(cache)
    payload = build_prefill_payload(params, request_id)
    stream = stream_factory(payload)

    status: str | None = None
    prefill_error: str | None = None
    fallback_reason: str | None = None
    last_logits: np.ndarray | None = None
    # Each batch envelope carries the logits at its last token, so a stream
    # that delivered every KV batch but lost its terminal ``done`` can still
    # continue without recomputation -- but only when weights were verified.
    last_batch_logits: np.ndarray | None = None

    # Weight-version gate state.
    prefill_digest: str | None = None
    weights_verified = False
    weights_mismatched = False
    unverified_batches_ignored = 0

    def note_digest(digest: Any) -> bool:
        """Record/verify the digest claimed by a remote envelope.

        Returns ``False`` when the remote stream is proven to run different
        weights (a well-formed sha256 hex string different from the local
        digest), in which case nothing it sends may be reused.  A
        missing/non-hex digest cannot prove a concrete identity: the stream
        stays unverified, callers refuse to apply its frames, and the final
        fallback reason is ``weights_unconfirmed`` rather than a mismatch.
        """
        nonlocal prefill_digest, weights_verified, weights_mismatched
        is_hex = (
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdefABCDEF" for c in digest)
        )
        if not is_hex:
            # Cannot identify the remote weights: stay unverified rather
            # than claiming a concrete mismatch.
            return not weights_mismatched
        if prefill_digest is None:
            prefill_digest = digest
        elif prefill_digest != digest:
            weights_mismatched = True
            weights_verified = False
            return False
        if digest != local_digest:
            weights_mismatched = True
            weights_verified = False
            return False
        weights_verified = True
        return True

    try:
        # Opening the connection is itself bounded by the wait cap.
        enter_timeout = max(0.0, deadline - loop.time())
        try:
            await asyncio.wait_for(stream.open(), timeout=enter_timeout)
        except asyncio.TimeoutError:
            status = STATUS_TIMEOUT
            fallback_reason = FALLBACK_WAIT_TIMEOUT
        except Exception as exc:  # connection refused / bad status / protocol
            status = STATUS_DISCONNECT
            fallback_reason = FALLBACK_STREAM_DISCONNECT
            prefill_error = f"{type(exc).__name__}: {exc}"
        else:
            while status is None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    status = STATUS_TIMEOUT
                    fallback_reason = FALLBACK_WAIT_TIMEOUT
                    break
                try:
                    env = await asyncio.wait_for(
                        stream.next_envelope(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    status = STATUS_TIMEOUT
                    fallback_reason = FALLBACK_WAIT_TIMEOUT
                    break
                except StopAsyncIteration:
                    # Upstream closed without a terminal ``done``: transport
                    # disconnect / simulated drop.
                    status = STATUS_DISCONNECT
                    fallback_reason = FALLBACK_STREAM_DISCONNECT
                    prefill_error = "prefill stream ended before done"
                    break
                except Exception as exc:  # httpx errors, JSON errors, ...
                    status = STATUS_DISCONNECT
                    fallback_reason = FALLBACK_STREAM_DISCONNECT
                    prefill_error = f"{type(exc).__name__}: {exc}"
                    break

                env_type = env.get("type")
                if env_type == "meta":
                    if not note_digest(env.get("weights_sha256")):
                        status = STATUS_DISCONNECT
                        fallback_reason = FALLBACK_WEIGHTS_MISMATCH
                        prefill_error = (
                            "prefill weights digest mismatch in meta envelope: "
                            f"prefill={prefill_digest!r} decode={local_digest!r}"
                        )
                        break
                elif env_type == "batch":
                    # Defense in depth: the digest is stamped on every frame.
                    if not note_digest(env.get("weights_sha256")):
                        status = STATUS_DISCONNECT
                        fallback_reason = FALLBACK_WEIGHTS_MISMATCH
                        prefill_error = (
                            "prefill weights digest mismatch in batch envelope: "
                            f"prefill={prefill_digest!r} decode={local_digest!r}"
                        )
                        break
                    if not weights_verified:
                        # No trustworthy digest yet (e.g. meta frame lost):
                        # count the frame but never let it touch the cache.
                        unverified_batches_ignored += 1
                        continue
                    if sink.accept_batch(env) and "tail_logits" in env:
                        try:
                            last_batch_logits = decode_array(env["tail_logits"])
                        except (KeyError, ValueError, TypeError):
                            pass
                elif env_type == "done":
                    if not note_digest(env.get("weights_sha256")):
                        status = STATUS_DISCONNECT
                        fallback_reason = FALLBACK_WEIGHTS_MISMATCH
                        prefill_error = (
                            "prefill weights digest mismatch in done envelope: "
                            f"prefill={prefill_digest!r} decode={local_digest!r}"
                        )
                        break
                    if not weights_verified:
                        # A done frame that cannot itself prove identical
                        # weights (missing/malformed digest) is never accepted
                        # as a handoff: fall back to a full local prefill,
                        # even if an earlier frame had looked consistent.
                        status = STATUS_DISCONNECT
                        fallback_reason = FALLBACK_WEIGHTS_UNCONFIRMED
                        prefill_error = (
                            "done envelope arrived without a verifiable "
                            "prefill weights digest"
                        )
                        break
                    try:
                        done_len = int(env.get("prompt_len", total_prompt))
                        last_logits = decode_array(env["last_logits"])
                    except (KeyError, ValueError, TypeError) as exc:
                        status = STATUS_DISCONNECT
                        fallback_reason = FALLBACK_STREAM_DISCONNECT
                        prefill_error = f"bad done envelope: {type(exc).__name__}"
                        break
                    if done_len != total_prompt or sink.prefix_length != total_prompt:
                        status = STATUS_DISCONNECT
                        fallback_reason = FALLBACK_STREAM_DISCONNECT
                        prefill_error = (
                            f"incomplete KV state: done prompt_len={done_len}, "
                            f"contiguous={sink.prefix_length}, expected={total_prompt}"
                        )
                        break
                    status = STATUS_COMPLETE
                elif env_type == "error":
                    status = STATUS_DISCONNECT
                    fallback_reason = FALLBACK_STREAM_DISCONNECT
                    prefill_error = f"prefill error envelope: {env.get('error')}"
                    break
                # Unknown envelope types are ignored (forward compatibility).
    finally:
        # Always tear the upstream stream down before takeover/generation so
        # no late batch can mutate the session context.
        await stream.aclose()

    decision_elapsed_ms = (loop.time() - t_start) * 1000.0

    # A digest mismatch (including one discovered only after some prefix KV
    # had been applied, e.g. the stream changed identity mid-flight) means
    # nothing received can be trusted.  Pin the reason; the not-verified
    # takeover branch below discards the cache and re-prefills everything.
    if weights_mismatched and status != STATUS_COMPLETE:
        fallback_reason = FALLBACK_WEIGHTS_MISMATCH

    if status == STATUS_COMPLETE:
        assert weights_verified
        assert last_logits is not None
        reused = total_prompt
        recomputed = 0
        weights_reused = True
    else:
        # Takeover: freeze the contiguous prefix and recompute the first
        # missing suffix using the same batch grid as the prefill job.
        sink.takeover()

        if not weights_verified:
            # Unconfirmed or mismatched weights: nothing from the remote
            # stream may be reused.  Full local re-prefill with the decode
            # process's own (known) weights guarantees single-process greedy
            # equivalence.  The fallback reason reports the version-gate
            # cause, not the incidental timeout/EOF that ended the stream.
            if fallback_reason != FALLBACK_WEIGHTS_MISMATCH:
                fallback_reason = FALLBACK_WEIGHTS_UNCONFIRMED
            cache = KVCache(model.cfg)
            sink = PrefixSink(cache)
            sink.takeover()
            reused = 0
            recomputed = total_prompt

            def _full_recompute() -> np.ndarray:
                return model.prefill_chunks(tokens, cache, params.batch_size)

            last_logits = await asyncio.to_thread(_full_recompute)
            weights_reused = False
        else:
            # Same-version stream: keep the verified contiguous prefix and
            # recompute only the missing suffix on the same chunk grid.
            reused = sink.prefix_length
            recomputed = total_prompt - reused
            missing = tokens[reused:]
            if missing:
                def _recompute() -> np.ndarray:
                    return model.prefill_chunks(missing, cache, params.batch_size)

                last_logits = await asyncio.to_thread(_recompute)
            elif last_batch_logits is not None:
                # Every KV batch arrived contiguously; only the terminal done
                # was lost or its wait expired.  The final batch's tail logits
                # are the exact prompt-last logits from the shared kernel.
                last_logits = last_batch_logits
            else:
                raise RuntimeError(
                    "takeover with full prefix but no terminal/final-batch logits"
                )
            weights_reused = reused > 0

    continuation = await asyncio.to_thread(
        greedy_decode,
        model,
        last_logits,
        cache,
        params.max_new_tokens,
        params.eos_token_id,
    )
    total_elapsed_ms = (loop.time() - t_start) * 1000.0

    status_message = STATUS_MESSAGES[status]
    if fallback_reason == FALLBACK_WEIGHTS_MISMATCH:
        status_message = f"{status_message}{MISMATCH_NOTE}"
    elif fallback_reason == FALLBACK_WEIGHTS_UNCONFIRMED:
        status_message = f"{status_message}{UNCONFIRMED_NOTE}"

    return CompletionResult(
        request_id=request_id,
        status=status,
        status_message=status_message,
        prompt_tokens=total_prompt,
        reused_prompt_tokens=reused,
        recomputed_prompt_tokens=recomputed,
        batches_received=sink.batches_applied,
        batches_expected=(total_prompt + params.batch_size - 1) // params.batch_size,
        late_batches_ignored=sink.late_batches_ignored,
        prefill_wait_cap_ms=params.prefill_wait_ms,
        decision_elapsed_ms=decision_elapsed_ms,
        total_elapsed_ms=total_elapsed_ms,
        max_new_tokens=params.max_new_tokens,
        continuation_token_ids=continuation,
        continuation_text=tokenizer.decode(continuation),
        model_info=model.model_info(),
        prefill_error=prefill_error,
        weights_verified=weights_verified and not weights_mismatched,
        weights_reused=weights_reused,
        fallback_reason=fallback_reason,
        decode_weights_sha256=local_digest[:16],
        prefill_weights_sha256=(prefill_digest[:16] if prefill_digest else None),
        unverified_batches_ignored=unverified_batches_ignored,
    )
