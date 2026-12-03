"""Kernel-level checks: fixed weights, chunking invariance, determinism."""
from __future__ import annotations

import numpy as np
import pytest

from app.kv_codec import decode_array, encode_array
from app.model import CausalLM, KVCache, greedy_generate
from app.tokenizer import DEFAULT_TOKENIZER, WORKORDER_PROMPT


def test_weights_file_matches_tokenizer_vocab(model: CausalLM):
    info = model.model_info()
    assert info["vocab_size"] == DEFAULT_TOKENIZER.vocab_size == 490
    assert info["n_layers"] == 2
    assert info["d_model"] == 64
    assert info["n_heads"] == 4
    assert len(model.weights_sha256()) == 64


@pytest.mark.parametrize("length", [1, 2, 7, 8, 9, 16, 33, 47])
@pytest.mark.parametrize("batch_size", [1, 4, 8, 16])
def test_chunked_greedy_matches_oneshot_full_forward(
    model: CausalLM, length: int, batch_size: int
):
    """The distributed chunk grid must not change greedy token choices."""
    rng = np.random.default_rng(1000 + length)
    prompt = [int(t) for t in rng.integers(4, model.cfg.vocab_size, size=length)]
    steps = 20

    chunked_ids, _ = greedy_generate(
        model, prompt, steps, batch_size=batch_size
    )
    # One single prefill chunk over the whole prompt = the straightforward
    # single-process full-sequence causal forward reference.
    full_ids, _ = greedy_generate(
        model, prompt, steps, batch_size=length
    )
    assert chunked_ids == full_ids, (
        f"length={length} batch={batch_size}: "
        f"first diff at {next((i for i,(a,b) in enumerate(zip(chunked_ids, full_ids)) if a!=b), min(len(chunked_ids), len(full_ids)))}"
    )


def test_workorder_prompt_matches_oneshot(model: CausalLM):
    prompt = DEFAULT_TOKENIZER.encode(WORKORDER_PROMPT)
    assert DEFAULT_TOKENIZER.count_unk(WORKORDER_PROMPT) == 0
    steps = 24
    chunked, _ = greedy_generate(model, prompt, steps, batch_size=8)
    full, _ = greedy_generate(model, prompt, steps, batch_size=len(prompt))
    assert chunked == full


def test_generation_is_deterministic(model: CausalLM):
    prompt = DEFAULT_TOKENIZER.encode("工单补全：电梯异响")
    a, _ = greedy_generate(model, prompt, 16, batch_size=8)
    b, _ = greedy_generate(model, prompt, 16, batch_size=8)
    assert a == b


def test_kv_cache_positions_and_shapes(model: CausalLM):
    cache = KVCache(model.cfg)
    logits = model.prefill_chunk([99, 100, 101], cache)
    assert cache.length == 3
    assert logits.shape == (model.cfg.vocab_size,)
    for layer in range(model.cfg.n_layers):
        assert cache.k[layer].shape == (
            model.cfg.max_seq_len,
            model.cfg.n_heads,
            model.cfg.head_dim,
        )
    # One decode step appends exactly one position.
    model.prefill_chunk([102], cache)
    assert cache.length == 4


def test_array_codec_is_bit_exact():
    arr = np.random.default_rng(7).normal(size=(3, 4, 16)).astype(np.float64)
    frame = encode_array(arr)
    back = decode_array(frame)
    assert back.shape == arr.shape
    assert back.dtype == np.float64
    assert np.array_equal(back, arr)
    assert back.tobytes() == arr.tobytes()


def test_out_of_range_tokens_rejected(model: CausalLM):
    cache = KVCache(model.cfg)
    with pytest.raises(ValueError):
        model.prefill_chunk([model.cfg.vocab_size], cache)
    with pytest.raises(ValueError):
        model.prefill_chunk([-1], cache)
