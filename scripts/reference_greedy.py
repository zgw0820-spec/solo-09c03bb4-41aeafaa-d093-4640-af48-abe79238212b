"""Single-process reference greedy generation with the same fixed model.

This is the oracle for the consistency requirement: the distributed
prefill-handoff API must return exactly the same continuation token ids as

    .venv/bin/python scripts/reference_greedy.py \
        --text "$(cat examples/workorder_prompt.txt)" --steps 24

or, for an explicit token sequence,

    .venv/bin/python scripts/reference_greedy.py --tokens 4,5,6 --steps 16

The reference uses the same ``app.model`` kernels and the same chunked
prefill grid (``--batch-size``, default 8) as the prefill service.  The
test-suite additionally cross-checks it against a one-shot full-prompt
forward to prove chunking invariance at the greedy-token level.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.config import weights_path  # noqa: E402
from app.model import CausalLM, greedy_generate  # noqa: E402
from app.tokenizer import DEFAULT_TOKENIZER, WORKORDER_PROMPT  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-process greedy reference.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", help="Prompt text (encoded with the fixed char tokenizer).")
    src.add_argument("--tokens", help="Comma-separated prompt token ids.")
    p.add_argument("--steps", type=int, default=32, help="Continuation steps.")
    p.add_argument("--batch-size", type=int, default=8, help="Prefill chunk size.")
    p.add_argument("--eos", type=int, default=None, help="Optional eos token id.")
    p.add_argument("--weights", default=str(weights_path()))
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    model = CausalLM.load(args.weights)

    if args.tokens is not None:
        prompt = [int(x) for x in args.tokens.split(",") if x.strip() != ""]
        source = "tokens"
    elif args.text is not None:
        prompt = DEFAULT_TOKENIZER.encode(args.text)
        source = "text"
    else:
        prompt = DEFAULT_TOKENIZER.encode(WORKORDER_PROMPT)
        source = "workorder_prompt"

    continuation, _cache = greedy_generate(
        model,
        prompt,
        max_new_tokens=args.steps,
        batch_size=args.batch_size,
        eos_token_id=args.eos,
    )
    text = DEFAULT_TOKENIZER.decode(continuation)

    if args.json:
        print(
            json.dumps(
                {
                    "source": source,
                    "prompt_tokens": prompt,
                    "prompt_length": len(prompt),
                    "batch_size": args.batch_size,
                    "steps": args.steps,
                    "continuation_token_ids": continuation,
                    "continuation_text": text,
                    "model_sha256": model.weights_sha256(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"source={source} prompt_length={len(prompt)} steps={args.steps} "
              f"batch_size={args.batch_size}")
        print("prompt tokens:", ",".join(map(str, prompt)))
        print("continuation ids:", ",".join(map(str, continuation)))
        print("continuation text:", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
