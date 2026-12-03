"""Independent prefill service (the first end of the two-service setup).

Loads the fixed-weight NumPy model once and serves
``POST /prefill/stream`` as an ``application/x-ndjson`` stream.  For each
request it runs the shared chunked prefill kernel and emits one ``batch``
envelope per KV batch (all layers), followed by a terminal ``done`` envelope
carrying the prompt-last logits.

Demo fault hooks (forwarded by the decode API from ``prefill_options``):

* ``interval_ms``         -- pause before batches after the first (streams
                             batches visibly over time);
* ``tail_delay_ms``       -- extra pause before the final batch (the
                             "delayed tail segment" example);
* ``disconnect_after_batches`` -- close the stream after emitting that many
                             batches without a terminal ``done`` (transport
                             drop example).
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from . import config
from .kv_codec import encode_array, encode_kv_batch
from .model import CausalLM, KVCache
from .schemas import PrefillStreamRequest

logger = logging.getLogger("prefill")

BATCH_CONTENT_TYPE = "application/x-ndjson; charset=utf-8"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = CausalLM.load(config.weights_path())
    logger.info(
        "prefill model loaded: %s sha=%s",
        app.state.model.model_info()["name"],
        app.state.model.weights_sha256()[:16],
    )
    yield


app = FastAPI(
    title="WorkOrder Prefill Service",
    version="1.0.0",
    description="Independent NumPy causal-attention prefill process streaming KV batches.",
    lifespan=lifespan,
)


@app.get("/healthz")
async def healthz() -> dict:
    model = getattr(app.state, "model", None)
    return {
        "status": "ok",
        "service": "prefill",
        "model_loaded": model is not None,
        # The digest is frozen when the process loaded its weights; replacing
        # the on-disk file afterwards does not change this report.
        "model": model.model_info() if model is not None else None,
        "weights_sha256": model.weights_sha256() if model is not None else None,
    }


@app.get("/")
async def root() -> dict:
    return {
        "service": "prefill",
        "endpoints": ["GET /healthz", "POST /prefill/stream (NDJSON)"],
    }


def _chunk_bounds(total: int, batch_size: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + batch_size, total)) for lo in range(0, total, batch_size)]


@app.post("/prefill/stream")
async def prefill_stream(req: PrefillStreamRequest, request: Request) -> StreamingResponse:
    model: CausalLM = request.app.state.model
    tokens = req.tokens
    bounds = _chunk_bounds(len(tokens), req.batch_size)
    started = time.perf_counter()

    async def envelopes() -> AsyncIterator[bytes]:
        cache = KVCache(model.cfg)
        last_logits = None
        # The very first frame identifies the weights this process actually
        # loaded (digest frozen at process startup).  The decode side must
        # confirm this digest matches its own loaded weights before reusing
        # any KV/logits from this stream.
        weights_digest = model.weights_sha256()
        meta = {
            "type": "meta",
            "request_id": req.request_id,
            "model_name": model.cfg.model_name,
            "weights_sha256": weights_digest,
        }
        yield (json_dumps(meta) + "\n").encode("utf-8")
        try:
            for seq, (start, end) in enumerate(bounds):
                # Simulated transport drop: emit exactly N batches then close
                # the connection with no terminal done envelope.
                if (
                    req.disconnect_after_batches is not None
                    and seq >= req.disconnect_after_batches
                ):
                    logger.warning(
                        "request %s: simulated disconnect after %d batches",
                        req.request_id,
                        req.disconnect_after_batches,
                    )
                    return

                if seq > 0 and req.interval_ms > 0:
                    await asyncio.sleep(req.interval_ms / 1000.0)
                if seq == len(bounds) - 1 and req.tail_delay_ms > 0:
                    logger.info(
                        "request %s: delaying final batch by %.0f ms",
                        req.request_id,
                        req.tail_delay_ms,
                    )
                    await asyncio.sleep(req.tail_delay_ms / 1000.0)

                chunk = tokens[start:end]
                # CPU-bound NumPy work off the event loop; the per-request
                # cache is local, so concurrent requests stay isolated.
                logits = await asyncio.to_thread(model.prefill_chunk, chunk, cache)
                last_logits = logits

                batch_rows = end - start
                chunk_k = [
                    cache.k[layer][cache.length - batch_rows : cache.length].copy()
                    for layer in range(model.cfg.n_layers)
                ]
                chunk_v = [
                    cache.v[layer][cache.length - batch_rows : cache.length].copy()
                    for layer in range(model.cfg.n_layers)
                ]
                envelope = {
                    "type": "batch",
                    "request_id": req.request_id,
                    "seq": seq,
                    "start": start,
                    "end": end,
                    # Stamped on every frame so a mismatch is detectable even
                    # if the leading meta frame is lost or untrusted.
                    "weights_sha256": weights_digest,
                    "layers": encode_kv_batch(chunk_k, chunk_v),
                    "tail_logits": encode_array(logits),
                }
                yield (json_dumps(envelope) + "\n").encode("utf-8")

            done = {
                "type": "done",
                "request_id": req.request_id,
                "prompt_len": len(tokens),
                "batch_size": req.batch_size,
                "num_batches": len(bounds),
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "weights_sha256": weights_digest,
                "last_logits": encode_array(last_logits),
            }
            yield (json_dumps(done) + "\n").encode("utf-8")
        except asyncio.CancelledError:
            # Decode side closed the stream after takeover/timeout: expected.
            logger.info("request %s: stream cancelled by decode side", req.request_id)
            raise
        except Exception as exc:  # noqa: BLE001 - report any model error as envelope
            logger.exception("prefill failed for request %s", req.request_id)
            error = {
                "type": "error",
                "request_id": req.request_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
            yield (json_dumps(error) + "\n").encode("utf-8")

    return StreamingResponse(envelopes(), media_type=BATCH_CONTENT_TYPE)


def json_dumps(obj: dict) -> str:
    import json

    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
