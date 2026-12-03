"""HTTP client for the prefill service's NDJSON KV-batch stream."""
from __future__ import annotations

import json
from typing import Any

import httpx


class PrefillTransportError(RuntimeError):
    """Raised when the prefill endpoint cannot be used (bad status / framing)."""


class HttpPrefillStream:
    """One streamed ``POST /prefill/stream`` exchange.

    The orchestrator drives ``open()`` / ``next_envelope()`` with its own
    deadline and always calls ``aclose()``, which cancels/closes the upstream
    connection (so a delayed tail batch can never be applied after takeover).
    """

    def __init__(self, client: httpx.AsyncClient, payload: dict[str, Any]):
        self._client = client
        self._payload = payload
        self._cm: Any = None
        self._response: httpx.Response | None = None
        self._lines: Any = None
        self._closed = False

    async def open(self) -> None:
        self._cm = self._client.stream("POST", "/prefill/stream", json=self._payload)
        self._response = await self._cm.__aenter__()
        if self._response.status_code != 200:
            body = await self._response.aread()
            raise PrefillTransportError(
                f"prefill returned HTTP {self._response.status_code}: {body[:200]!r}"
            )
        self._lines = self._response.aiter_lines()

    async def next_envelope(self) -> dict[str, Any]:
        if self._lines is None:
            raise PrefillTransportError("stream is not open")
        while True:
            line = await self._lines.__anext__()
            if line and line.strip():
                return json.loads(line)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                # Closing a cancelled/broken stream can raise; the orchestrator
                # has already made its takeover decision.
                pass
