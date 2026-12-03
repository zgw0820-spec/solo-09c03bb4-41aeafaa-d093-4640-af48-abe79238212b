"""Decode-side orchestration: consume KV batches, hand off or take over.

The state machine is deliberately small and framework-free so it can be
unit-tested with scripted fake streams:

1. Open the prefill NDJSON stream with an overall deadline of
   ``prefill_wait_ms``.
2. Apply batch envelopes only when they continue the contiguous prefix
   (``start == cache.length``) and while the session is in ``streaming``
   phase.  Out-of-order / gap / post-takeover batches are counted as ignored
   and never touch the KV cache.
3. A ``done`` envelope carrying the final prompt logits means a full handoff:
   all ``T`` prompt tokens are reused, 0 are recomputed.
4. Deadline expiry, clean EOF without ``done`` (transport drop) or a stream
   error triggers takeover: close the upstream stream, freeze the contiguous
   prefix KV ``[0, k)``, then recompute prompt tokens ``[k, T)`` with the
   *same chunk grid* (``batch_size``) used by prefill.  Because the prefix KV
   is a bit-exact copy and the same NumPy kernels run, the suffix KV/logits
   match what the prefill process would have produced.
5. Greedy-decode ``max_new_tokens`` steps through the shared
   :func:`app.model.greedy_decode` kernel.

After takeover the sink phase flips to ``takeover``; even if a late batch
were somehow delivered to :meth:`PrefixSink.accept_batch` it is rejected.
Over HTTP the stream is additionally closed immediately, so late prefill
results cannot reach the context at all.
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

STATUS_MESSAGES: dict[str, str] = {
    STATUS_COMPLETE: "预填进程在等待上限内交付了完整 KV 状态，解码进程直接交接并生成续文。",
    STATUS_TIMEOUT: "等待完整预填状态超过上限，已沿用已收到的连续前缀 KV，从首个缺位补算提示词后续写。",
    STATUS_DISCONNECT: "预填传输断开或报错，已沿用已收到的连续前缀 KV，从首个缺位补算提示词后续写。",
}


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

    cache = KVCache(model.cfg)
    sink = PrefixSink(cache)
    payload = build_prefill_payload(params, request_id)
    stream = stream_factory(payload)

    status: str | None = None
    prefill_error: str | None = None
    last_logits: np.ndarray | None = None
    # Each batch envelope carries the logits at its last token, so a stream
    # that delivered every KV batch but lost its terminal ``done`` can still
    # continue without recomputation.
    last_batch_logits: np.ndarray | None = None

    try:
        # Opening the connection is itself bounded by the wait cap.
        enter_timeout = max(0.0, deadline - loop.time())
        try:
            await asyncio.wait_for(stream.open(), timeout=enter_timeout)
        except asyncio.TimeoutError:
            status = STATUS_TIMEOUT
        except Exception as exc:  # connection refused / bad status / protocol
            status = STATUS_DISCONNECT
            prefill_error = f"{type(exc).__name__}: {exc}"
        else:
            while status is None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    status = STATUS_TIMEOUT
                    break
                try:
                    env = await asyncio.wait_for(
                        stream.next_envelope(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    status = STATUS_TIMEOUT
                    break
                except StopAsyncIteration:
                    # Upstream closed without a terminal ``done``: transport
                    # disconnect / simulated drop.
                    status = STATUS_DISCONNECT
                    prefill_error = "prefill stream ended before done"
                    break
                except Exception as exc:  # httpx errors, JSON errors, ...
                    status = STATUS_DISCONNECT
                    prefill_error = f"{type(exc).__name__}: {exc}"
                    break

                env_type = env.get("type")
                if env_type == "batch":
                    if sink.accept_batch(env) and "tail_logits" in env:
                        try:
                            last_batch_logits = decode_array(env["tail_logits"])
                        except (KeyError, ValueError, TypeError):
                            pass
                elif env_type == "done":
                    try:
                        done_len = int(env.get("prompt_len", total_prompt))
                        last_logits = decode_array(env["last_logits"])
                    except (KeyError, ValueError, TypeError) as exc:
                        status = STATUS_DISCONNECT
                        prefill_error = f"bad done envelope: {type(exc).__name__}"
                        break
                    if done_len != total_prompt or sink.prefix_length != total_prompt:
                        status = STATUS_DISCONNECT
                        prefill_error = (
                            f"incomplete KV state: done prompt_len={done_len}, "
                            f"contiguous={sink.prefix_length}, expected={total_prompt}"
                        )
                        break
                    status = STATUS_COMPLETE
                elif env_type == "error":
                    status = STATUS_DISCONNECT
                    prefill_error = f"prefill error envelope: {env.get('error')}"
                    break
                # Unknown envelope types are ignored (forward compatibility).
    finally:
        # Always tear the upstream stream down before takeover/generation so
        # no late batch can mutate the session context.
        await stream.aclose()

    decision_elapsed_ms = (loop.time() - t_start) * 1000.0

    if status == STATUS_COMPLETE:
        assert last_logits is not None
        reused = total_prompt
        recomputed = 0
    else:
        # Takeover: freeze the contiguous prefix and recompute the first
        # missing suffix using the same batch grid as the prefill job.
        sink.takeover()
        reused = sink.prefix_length
        recomputed = total_prompt - reused
        missing = tokens[reused:]
        if missing:
            def _recompute() -> np.ndarray:
                return model.prefill_chunks(missing, cache, params.batch_size)

            last_logits = await asyncio.to_thread(_recompute)
        elif last_batch_logits is not None:
            # Every KV batch arrived contiguously; only the terminal done was
            # lost or its wait expired.  The final batch's tail logits are the
            # exact prompt-last logits from the shared kernel.
            last_logits = last_batch_logits
        else:
            raise RuntimeError(
                "takeover with full prefix but no terminal/final-batch logits"
            )

    continuation = await asyncio.to_thread(
        greedy_decode,
        model,
        last_logits,
        cache,
        params.max_new_tokens,
        params.eos_token_id,
    )
    total_elapsed_ms = (loop.time() - t_start) * 1000.0

    return CompletionResult(
        request_id=request_id,
        status=status,
        status_message=STATUS_MESSAGES[status],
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
    )
