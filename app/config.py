"""Path and runtime configuration for the two services."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "app" / "weights" / "model_weights.npz"


def weights_path() -> Path:
    """Weights file location (``MODEL_WEIGHTS`` overrides the bundled file)."""
    return Path(os.environ.get("MODEL_WEIGHTS", str(DEFAULT_WEIGHTS_PATH)))


def prefill_base_url() -> str:
    """Base URL of the independent prefill service.

    Inside Docker Compose the default is the ``prefill`` service name.  Local
    two-process runs override it with ``http://127.0.0.1:8001``.
    """
    return os.environ.get("PREFILL_BASE_URL", "http://prefill:8001").rstrip("/")


# Small, safe bounds for the public API.
MAX_PROMPT_TOKENS = 1024
MAX_NEW_TOKENS = 256
MAX_WAIT_MS = 60_000
MAX_BATCH_SIZE = 128
