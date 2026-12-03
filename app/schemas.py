"""Pydantic request/response schemas shared by the two HTTP services."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from . import config


class PrefillOptions(BaseModel):
    """Demo / fault-injection knobs forwarded to the prefill process.

    These exist so the shipped examples can reproduce the delayed-tail and
    transport-drop handoff paths deterministically-ish.  They are optional
    and default to a fast, fault-free prefill.
    """

    interval_ms: float = Field(
        0.0, ge=0, le=10_000, description="Sleep before each batch after the first."
    )
    tail_delay_ms: float = Field(
        0.0, ge=0, le=60_000, description="Extra delay before the final batch."
    )
    disconnect_after_batches: int | None = Field(
        None,
        ge=0,
        le=10_000,
        description="If set, prefill closes the stream after emitting this many batches.",
    )


class CompleteRequest(BaseModel):
    """Public ``POST /complete`` contract."""

    tokens: list[int] | None = Field(
        None,
        description="Prompt token ids (the canonical input). At least one of "
        "``tokens`` or ``text`` must be supplied.",
    )
    text: str | None = Field(
        None, description="Convenience Chinese text encoded with the fixed tokenizer."
    )
    max_new_tokens: int = Field(
        32, ge=1, le=config.MAX_NEW_TOKENS, description="Continuation step count."
    )
    prefill_wait_ms: float = Field(
        1000.0,
        ge=0,
        le=config.MAX_WAIT_MS,
        description="Upper bound on waiting for the full prefill KV state.",
    )
    batch_size: int = Field(
        8, ge=1, le=config.MAX_BATCH_SIZE, description="KV batch size used by prefill."
    )
    eos_token_id: int | None = Field(None, ge=0, description="Optional stop token id.")
    request_id: str | None = Field(None, max_length=128)
    prefill_options: PrefillOptions = Field(default_factory=PrefillOptions)


class PrefillStreamRequest(BaseModel):
    """Internal ``POST /prefill/stream`` contract."""

    request_id: str
    tokens: list[int] = Field(min_length=1, max_length=config.MAX_PROMPT_TOKENS)
    batch_size: int = Field(8, ge=1, le=config.MAX_BATCH_SIZE)
    interval_ms: float = Field(0.0, ge=0, le=10_000)
    tail_delay_ms: float = Field(0.0, ge=0, le=60_000)
    disconnect_after_batches: int | None = Field(None, ge=0, le=10_000)


StatusKind = Literal[
    "handoff_complete",
    "takeover_timeout",
    "takeover_disconnect",
]


class CompleteResponse(BaseModel):
    request_id: str
    status: StatusKind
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
    text_unknown_chars: int = 0
    prefill_error: str | None = None
    model: dict
