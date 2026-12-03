"""Bit-exact NumPy array framing for KV batches / logits over NDJSON.

Arrays are serialised as raw C-order float64 bytes and base64-encoded inside
JSON envelopes.  There is no lossy compression or dtype cast, so a KV batch
received by the decode process is byte-identical to the prefill cache rows.
"""
from __future__ import annotations

import base64
from typing import Any

import numpy as np


def encode_array(arr: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    return {
        "shape": list(arr.shape),
        "dtype": "float64",
        "data": base64.b64encode(arr.tobytes(order="C")).decode("ascii"),
    }


def decode_array(frame: dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(frame["data"], validate=True)
    dtype = np.dtype(frame.get("dtype", "float64"))
    arr = np.frombuffer(raw, dtype=dtype)
    shape = tuple(int(s) for s in frame["shape"])
    return arr.reshape(shape).copy()


def encode_kv_batch(
    layer_k: list[np.ndarray], layer_v: list[np.ndarray]
) -> list[dict[str, Any]]:
    return [
        {"layer": layer, "k": encode_array(k), "v": encode_array(v)}
        for layer, (k, v) in enumerate(zip(layer_k, layer_v))
    ]


def decode_kv_batch(layers: list[dict[str, Any]]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    layers = sorted(layers, key=lambda item: int(item["layer"]))
    ks = [decode_array(item["k"]) for item in layers]
    vs = [decode_array(item["v"]) for item in layers]
    return ks, vs
