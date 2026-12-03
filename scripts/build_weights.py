"""Generate the fixed NumPy weights for the tiny causal attention model.

Run once (the resulting ``app/weights/model_weights.npz`` is committed and is
the single source of truth for both services, the reference CLI and tests)::

    .venv/bin/python scripts/build_weights.py

A second, deliberately different weight set (same shapes/dtype, different
seed) can be generated to exercise the mixed-version handoff protection::

    .venv/bin/python scripts/build_weights.py --seed 73 --out app/weights/model_weights_v2.npz

The initialization is deterministic (pinned seed) and uses float64.  No
training is involved: the task contract is a *fixed-weight* toy model used to
validate the prefill/KV-handoff mechanics and exact greedy consistency.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.model import ModelConfig  # noqa: E402
from app.tokenizer import VOCAB_SIZE  # noqa: E402


def build(seed: int = 41, out_path: Path | None = None) -> Path:
    cfg = ModelConfig(vocab_size=VOCAB_SIZE, seed=seed)
    rng = np.random.default_rng(cfg.seed)
    d = cfg.d_model
    h = cfg.mlp_hidden

    w: dict[str, np.ndarray] = {}

    # Token / position embeddings (small scale so logit margins are healthy
    # in float64 and argmax is stable under chunking round-off).
    w["tok_emb"] = rng.normal(0.0, 0.08, size=(cfg.vocab_size, d)).astype(np.float64)
    w["pos_emb"] = rng.normal(0.0, 0.02, size=(cfg.max_seq_len, d)).astype(np.float64)

    for layer in range(cfg.n_layers):
        p = f"l{layer}_"
        # Attention projections (He-style scaling for fan-in d).
        w[f"{p}q_w"] = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, d))
        w[f"{p}k_w"] = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, d))
        w[f"{p}v_w"] = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, d))
        w[f"{p}o_w"] = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, d))
        for name in ("q_b", "k_b", "v_b", "o_b"):
            w[f"{p}{name}"] = np.zeros(d, dtype=np.float64)
        # Pre-LayerNorm parameters.
        w[f"{p}ln1_g"] = np.ones(d, dtype=np.float64)
        w[f"{p}ln1_b"] = np.zeros(d, dtype=np.float64)
        w[f"{p}ln2_g"] = np.ones(d, dtype=np.float64)
        w[f"{p}ln2_b"] = np.zeros(d, dtype=np.float64)
        # MLP.
        w[f"{p}mlp_w1"] = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, h))
        w[f"{p}mlp_b1"] = np.zeros(h, dtype=np.float64)
        w[f"{p}mlp_w2"] = rng.normal(0.0, np.sqrt(2.0 / h), size=(h, d))
        w[f"{p}mlp_b2"] = np.zeros(d, dtype=np.float64)

    w["ln_f_g"] = np.ones(d, dtype=np.float64)
    w["ln_f_b"] = np.zeros(d, dtype=np.float64)

    if out_path is None:
        out_path = REPO_ROOT / "app" / "weights" / "model_weights.npz"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        config_json=json.dumps(asdict(cfg), ensure_ascii=False),
        **w,
    )
    size_kb = out_path.stat().st_size / 1024
    n_params = sum(arr.size for arr in w.values())
    print(f"wrote {out_path}")
    print(f"vocab_size={cfg.vocab_size} layers={cfg.n_layers} d={d} "
          f"heads={cfg.n_heads} mlp={h}")
    print(f"parameters={n_params:,} file_size={size_kb:.1f} KB seed={cfg.seed}")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build fixed toy-model weights.")
    p.add_argument(
        "--seed",
        type=int,
        default=41,
        help="RNG seed (41 reproduces the committed model_weights.npz).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz path (defaults to app/weights/model_weights.npz).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(seed=args.seed, out_path=args.out)
