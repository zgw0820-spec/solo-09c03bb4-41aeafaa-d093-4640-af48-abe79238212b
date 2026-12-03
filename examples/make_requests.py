"""Generate the shipped example prompt and curl request JSON files.

Run with the project virtualenv (or any Python with the app package on the
path)::

    .venv/bin/python examples/make_requests.py

The generated ``examples/requests/*.json`` embed real token-id sequences so
the curl examples work without a tokenizer.  Re-run after changing
``app/tokenizer.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.tokenizer import DEFAULT_TOKENIZER, WORKORDER_PROMPT  # noqa: E402

# Short, fully in-vocabulary work-order prompt used by the timing-sensitive
# delayed-tail / disconnect examples (48 tokens after encoding).
SHORT_PROMPT = (
    "工单补全：3号楼2号电梯12层异响，开门延迟3秒；"
    "导靴磨损、皮带松弛，建议更换导靴并润滑导轨。"
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {path.relative_to(ROOT)} ({len(payload['tokens'])} tokens)")


def main() -> int:
    examples = ROOT / "examples"
    (examples / "workorder_prompt.txt").write_text(WORKORDER_PROMPT, encoding="utf-8")
    print(f"wrote examples/workorder_prompt.txt ({len(WORKORDER_PROMPT)} chars)")

    long_ids = DEFAULT_TOKENIZER.encode(WORKORDER_PROMPT)
    short_ids = DEFAULT_TOKENIZER.encode(SHORT_PROMPT)
    unk_long = DEFAULT_TOKENIZER.count_unk(WORKORDER_PROMPT)
    unk_short = DEFAULT_TOKENIZER.count_unk(SHORT_PROMPT)
    assert unk_long == 0, f"long prompt has {unk_long} unknown chars"
    assert unk_short == 0, f"short prompt has {unk_short} unknown chars"
    print(f"long prompt tokens={len(long_ids)}; short prompt tokens={len(short_ids)}")

    write_json(
        examples / "requests" / "normal.json",
        {
            "request_id": "example-normal-handoff",
            "tokens": long_ids,
            "max_new_tokens": 24,
            "prefill_wait_ms": 10000,
            "batch_size": 8,
        },
    )

    # Delayed tail: 47 tokens / batch 8 -> 6 batches (last one has 7).
    # The first five batches (40 tokens) arrive within ~400 ms (100 ms
    # spacing); the final batch is held back by 1500 ms.  The 600 ms wait cap
    # therefore triggers takeover with the contiguous prefix of 40 tokens and
    # 7 recomputed tokens (actual counts are always returned in the response).
    write_json(
        examples / "requests" / "delayed_tail.json",
        {
            "request_id": "example-delayed-tail",
            "tokens": short_ids,
            "max_new_tokens": 24,
            "prefill_wait_ms": 600,
            "batch_size": 8,
            "prefill_options": {
                "interval_ms": 100,
                "tail_delay_ms": 1500,
            },
        },
    )

    # Transport drop: prefill emits 4 of 6 batches then closes the stream.
    write_json(
        examples / "requests" / "disconnect.json",
        {
            "request_id": "example-disconnect",
            "tokens": short_ids,
            "max_new_tokens": 24,
            "prefill_wait_ms": 3000,
            "batch_size": 8,
            "prefill_options": {
                "disconnect_after_batches": 4,
            },
        },
    )

    # Mixed-version handoff: used against the optional ``--profile mixed``
    # Compose pair, where the prefill process loads a different weight file.
    # No fault hooks are needed: the weight-version gate detects the digest
    # mismatch on the first frame and the decode process re-prefills the
    # whole prompt locally (reused=0, recomputed=prompt length).
    write_json(
        examples / "requests" / "mixed_version.json",
        {
            "request_id": "example-mixed-version",
            "tokens": short_ids,
            "max_new_tokens": 24,
            "prefill_wait_ms": 3000,
            "batch_size": 8,
        },
    )

    # Keep the short prompt text next to the requests for reference.
    (examples / "short_workorder_prompt.txt").write_text(SHORT_PROMPT, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
