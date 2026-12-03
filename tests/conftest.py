"""Pytest fixtures: fixed model and a real two-service HTTP stack.

The stack runs both FastAPI apps as uvicorn servers in daemon threads on
ephemeral localhost ports.  The decode app is configured (via
``PREFILL_BASE_URL``) to call the prefill app over real HTTP with the NDJSON
stream protocol -- the same wiring as docker-compose, just without Docker.
"""
from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path

# Keep BLAS single-threaded for deterministic, reproducible numerics.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import httpx  # noqa: E402
import pytest  # noqa: E402
import uvicorn  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

from app.config import weights_path  # noqa: E402
from app.model import CausalLM  # noqa: E402


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _wait_health(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    last_exc: Exception | None = None
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/healthz", timeout=2.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
        time.sleep(0.15)
    raise RuntimeError(f"service at {base_url} did not become healthy: {last_exc}")


class _ThreadedServer:
    def __init__(self, app, port: int):
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            lifespan="on",
        )
        self.server = uvicorn.Server(config)
        # Signal handlers can only be installed in the main thread.
        self.server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> str:
        self.thread.start()
        base = f"http://127.0.0.1:{self.server.config.port}"
        _wait_health(base)
        return base

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=15)


@pytest.fixture(scope="session")
def model() -> CausalLM:
    return CausalLM.load(weights_path())


@pytest.fixture(scope="session")
def stack() -> dict[str, str]:
    prefill_port = _free_port()
    api_port = _free_port()
    os.environ["PREFILL_BASE_URL"] = f"http://127.0.0.1:{prefill_port}"

    # Import after setting the env var; the URL is anyway read at lifespan.
    from app.api_server import app as decode_app
    from app.prefill_server import app as prefill_app

    prefill_srv = _ThreadedServer(prefill_app, prefill_port)
    prefill_base = prefill_srv.start()
    decode_srv = _ThreadedServer(decode_app, api_port)
    api_base = decode_srv.start()

    yield {"prefill": prefill_base, "decode": api_base}

    decode_srv.stop()
    prefill_srv.stop()


@pytest.fixture()
def api_client(stack: dict[str, str]) -> httpx.Client:
    with httpx.Client(base_url=stack["decode"], timeout=httpx.Timeout(30.0)) as client:
        yield client
