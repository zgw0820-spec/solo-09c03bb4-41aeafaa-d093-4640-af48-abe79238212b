"""Work-order prefill handoff demo package.

Two independently runnable FastAPI services share this code:

* ``app.prefill_server`` -- the independent prefill process; streams KV
  batches over NDJSON.
* ``app.api_server``    -- the public decode/API process; owns the request
  contract, drives the prefill stream, takes over on timeout/disconnect and
  runs greedy decoding.

The model is a fixed-weight, float64 NumPy causal attention network.
"""

__version__ = "1.0.0"
