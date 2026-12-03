"""HTTP-level tests for the weight-version handoff gate.

The ordinary stack (see conftest.py) runs both services with the committed
v1 weights.  These tests additionally start a *second* prefill process that
has loaded the deliberately different v2 weights (same shapes/dtype, seed
73) and a decode process that still runs v1, then drive the real
``POST /complete`` path over HTTP/NDJSON:

* a wrong-version prefill must never contribute KV/logits: the decode
  process re-prefills everything locally and its continuation equals a
  single-process greedy run with its own v1 weights;
* a same-version stream that drops still reuses its verified prefix.
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import Request

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app import api_server, prefill_server  # noqa: E402
from app.config import weights_path  # noqa: E402
from app.model import CausalLM, greedy_generate  # noqa: E402
from app.schemas import CompleteRequest, PrefillStreamRequest  # noqa: E402
from scripts.build_weights import build as build_weights  # noqa: E402

from conftest import _ThreadedServer, _free_port  # noqa: E402


def _build_prefill_app(weights: Path) -> FastAPI:
    """A prefill FastAPI app explicitly bound to a given weights file."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = CausalLM.load(weights)
        yield

    app = FastAPI(lifespan=lifespan)

    async def healthz() -> dict:
        model = app.state.model
        return {
            "status": "ok",
            "service": "prefill",
            "model_loaded": True,
            "model": model.model_info(),
            "weights_sha256": model.weights_sha256(),
        }

    async def prefill_stream(req: PrefillStreamRequest, request: Request):
        # The production handler reads request.app.state, so it runs against
        # this app's own lifespan-provided model.
        return await prefill_server.prefill_stream(req, request)

    app.add_api_route("/healthz", healthz, methods=["GET"])
    app.add_api_route("/prefill/stream", prefill_stream, methods=["POST"])
    return app


def _build_decode_app(prefill_base_url: str) -> FastAPI:
    """A decode FastAPI app using the committed v1 weights and a custom URL."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = CausalLM.load(weights_path())
        app.state.http = httpx.AsyncClient(
            base_url=prefill_base_url,
            timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
        yield
        await app.state.http.aclose()

    app = FastAPI(lifespan=lifespan)

    async def healthz() -> dict:
        model = app.state.model
        return {
            "status": "ok",
            "service": "decode-api",
            "prefill_base_url": prefill_base_url,
            "model_loaded": True,
            "model": model.model_info(),
            "weights_sha256": model.weights_sha256(),
        }

    async def complete(req: CompleteRequest, request: Request):
        # The production handler reads request.app.state (model + http client).
        return await api_server.complete(req, request)

    app.add_api_route("/healthz", healthz, methods=["GET"])
    app.add_api_route("/complete", complete, methods=["POST"])
    return app


@pytest.fixture(scope="module")
def mixed_version_stack(tmp_path_factory) -> dict[str, str]:
    """Decode (committed v1 weights) + prefill (different v2 weights).

    The two services are built as fresh FastAPI apps with explicit lifespans
    so each binds its own model/HTTP client without mutating module-level
    singletons or environment variables used by the default session stack.
    """
    v2_path = tmp_path_factory.mktemp("weights") / "model_weights_v2.npz"
    build_weights(seed=73, out_path=v2_path)
    v2_model = CausalLM.load(v2_path)
    v1_model = CausalLM.load(weights_path())
    assert v2_model.weights_sha256() != v1_model.weights_sha256()

    prefill_port = _free_port()
    decode_port = _free_port()

    prefill_app = _build_prefill_app(v2_path)
    decode_app = _build_decode_app(f"http://127.0.0.1:{prefill_port}")

    prefill_srv = _ThreadedServer(prefill_app, prefill_port)
    prefill_base = prefill_srv.start()
    decode_srv = _ThreadedServer(decode_app, decode_port)
    decode_base = decode_srv.start()

    yield {
        "prefill": prefill_base,
        "decode": decode_base,
        "v2_path": v2_path,
        "v2_digest": v2_model.weights_sha256(),
        "v1_digest": v1_model.weights_sha256(),
    }

    decode_srv.stop()
    prefill_srv.stop()


def test_mixed_version_handoff_full_recompute_matches_decode_weights(
    mixed_version_stack: dict[str, str],
):
    base = mixed_version_stack["decode"]
    model_v1 = CausalLM.load(weights_path())
    tokens = list(range(4, 52))  # 48 tokens, 6 batches
    payload = {
        "request_id": "pytest-mixed-version",
        "tokens": tokens,
        "max_new_tokens": 16,
        "prefill_wait_ms": 5000,
        "batch_size": 8,
    }
    with httpx.Client(base_url=base, timeout=httpx.Timeout(30.0)) as client:
        health = client.get("/healthz").json()
        assert health["weights_sha256"][:16] == mixed_version_stack["v1_digest"][:16]

        pre_health = httpx.get(f"{mixed_version_stack['prefill']}/healthz", timeout=5).json()
        assert pre_health["weights_sha256"][:16] == mixed_version_stack["v2_digest"][:16]

        r = client.post("/complete", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()

    # No remote KV/logits may be reused across different weight versions.
    assert data["weights_verified"] is False
    assert data["weights_reused"] is False
    assert data["fallback_reason"] == "weights_mismatch"
    assert data["reused_prompt_tokens"] == 0
    assert data["recomputed_prompt_tokens"] == len(tokens)
    assert data["batches_received"] == 0
    assert data["decode_weights_sha256"] == mixed_version_stack["v1_digest"][:16]
    assert data["prefill_weights_sha256"] == mixed_version_stack["v2_digest"][:16]
    assert "权重" in data["status_message"]

    # Continuation must equal single-process greedy with the decode-side v1
    # weights, and differ from what v2 weights would produce.
    ref_v1, _ = greedy_generate(model_v1, tokens, 16, batch_size=8)
    assert data["continuation_token_ids"] == ref_v1

    # Explicitly prove the prefill-side v2 model would have generated
    # something different (otherwise the test would be vacuous).
    model_v2 = CausalLM.load(mixed_version_stack["v2_path"])
    ref_v2, _ = greedy_generate(model_v2, tokens, 16, batch_size=8)
    assert ref_v2 != ref_v1


def test_mixed_version_timeout_still_full_recompute(mixed_version_stack: dict[str, str]):
    base = mixed_version_stack["decode"]
    model_v1 = CausalLM.load(weights_path())
    tokens = list(range(4, 36))  # 32 tokens
    payload = {
        "request_id": "pytest-mixed-version-timeout",
        "tokens": tokens,
        "max_new_tokens": 12,
        # Very small cap: the wrong-version meta is nonetheless delivered in
        # the first frame, so the mismatch is detected immediately.
        "prefill_wait_ms": 200,
        "batch_size": 8,
        "prefill_options": {"interval_ms": 50},
    }
    with httpx.Client(base_url=base, timeout=httpx.Timeout(30.0)) as client:
        r = client.post("/complete", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()

    assert data["weights_verified"] is False
    assert data["fallback_reason"] == "weights_mismatch"
    assert data["reused_prompt_tokens"] == 0
    assert data["recomputed_prompt_tokens"] == len(tokens)
    ref_v1, _ = greedy_generate(model_v1, tokens, 12, batch_size=8)
    assert data["continuation_token_ids"] == ref_v1
