"""Public decode/API service (the second end of the two-service setup).

Exposes ``POST /complete`` with the three required inputs -- token sequence,
continuation step count and prefill wait cap -- plus optional demo fault
hooks.  It drives the independent prefill service over NDJSON, owns the
timeout/disconnect takeover, runs greedy decoding and reports exactly how
many prompt tokens were reused from prefix KV versus recomputed.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request

from . import config
from .model import CausalLM
from .orchestrator import CompletionParams, run_completion
from .prefill_client import HttpPrefillStream
from .schemas import CompleteRequest, CompleteResponse
from .tokenizer import DEFAULT_TOKENIZER

logger = logging.getLogger("decode-api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = CausalLM.load(config.weights_path())
    app.state.http = httpx.AsyncClient(
        base_url=config.prefill_base_url(),
        timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    )
    logger.info(
        "decode API ready; prefill_base_url=%s; model sha=%s",
        config.prefill_base_url(),
        app.state.model.weights_sha256()[:16],
    )
    yield
    await app.state.http.aclose()


app = FastAPI(
    title="WorkOrder Completion API (decode handoff)",
    version="1.0.0",
    description=(
        "Long work-order prompts are prefilled by an independent process and "
        "delivered as KV batches. On wait timeout or transport disconnect the "
        "API keeps the contiguous prefix KV, recomputes from the first missing "
        "position and then greedy-decodes with the fixed NumPy model."
    ),
    lifespan=lifespan,
)


@app.get("/healthz")
async def healthz() -> dict:
    model = getattr(app.state, "model", None)
    return {
        "status": "ok",
        "service": "decode-api",
        "prefill_base_url": config.prefill_base_url(),
        "model_loaded": model is not None,
        # Frozen at process load: replacing the on-disk weights file does not
        # change what a running instance reports here or in /complete.
        "model": model.model_info() if model is not None else None,
        "weights_sha256": model.weights_sha256() if model is not None else None,
    }


@app.get("/")
async def root() -> dict:
    return {
        "service": "decode-api",
        "endpoints": ["GET /healthz", "POST /complete"],
        "note": "See README.md and examples/ for normal-handoff and delayed-tail examples.",
    }


def _resolve_tokens(req: CompleteRequest, model: CausalLM) -> tuple[list[int], int]:
    if req.tokens is not None:
        tokens = list(req.tokens)
        if not tokens:
            raise HTTPException(status_code=400, detail="tokens must not be empty")
        vocab = model.cfg.vocab_size
        bad = [t for t in tokens if not isinstance(t, int) or t < 0 or t >= vocab]
        if bad:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"token ids must be integers in [0, {vocab}); "
                    f"first offending values: {bad[:5]}"
                ),
            )
        return tokens, 0

    if req.text is None:
        raise HTTPException(
            status_code=400, detail="provide either 'tokens' (token id sequence) or 'text'"
        )
    return DEFAULT_TOKENIZER.encode(req.text), DEFAULT_TOKENIZER.count_unk(req.text)


@app.post("/complete", response_model=CompleteResponse)
async def complete(req: CompleteRequest, request: Request) -> CompleteResponse:
    model: CausalLM = request.app.state.model
    tokens, unknown_chars = _resolve_tokens(req, model)

    if len(tokens) > config.MAX_PROMPT_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=f"prompt length {len(tokens)} exceeds MAX_PROMPT_TOKENS "
            f"{config.MAX_PROMPT_TOKENS}",
        )
    if len(tokens) + req.max_new_tokens > model.cfg.max_seq_len:
        raise HTTPException(
            status_code=400,
            detail=(
                f"prompt ({len(tokens)}) + max_new_tokens ({req.max_new_tokens}) "
                f"exceeds model max_seq_len ({model.cfg.max_seq_len})"
            ),
        )

    params = CompletionParams(
        tokens=tokens,
        max_new_tokens=req.max_new_tokens,
        prefill_wait_ms=req.prefill_wait_ms,
        batch_size=req.batch_size,
        eos_token_id=req.eos_token_id,
        request_id=req.request_id,
        interval_ms=req.prefill_options.interval_ms,
        tail_delay_ms=req.prefill_options.tail_delay_ms,
        disconnect_after_batches=req.prefill_options.disconnect_after_batches,
    )

    client: httpx.AsyncClient = request.app.state.http

    def stream_factory(payload: dict) -> HttpPrefillStream:
        return HttpPrefillStream(client, payload)

    try:
        result = await run_completion(
            model=model,
            tokenizer=DEFAULT_TOKENIZER,
            params=params,
            stream_factory=stream_factory,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("completion failed")
        raise HTTPException(
            status_code=500, detail=f"completion failed: {type(exc).__name__}: {exc}"
        ) from exc

    result.text_unknown_chars = unknown_chars
    return CompleteResponse(**result.to_response_dict())
