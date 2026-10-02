"""Optional Arize Phoenix tracing (OpenTelemetry / OpenInference). Off unless asked for.

Enable with ``CASEFILE_TRACING=phoenix`` (and ``pip install -e ".[phoenix]"``); spans go to
``PHOENIX_COLLECTOR_ENDPOINT`` (default http://127.0.0.1:6006). LangGraph runs through LangChain's
callback system, so the LangChain instrumentor yields one span per graph node. Note: the offline stub
makes no LLM calls, so there are no token/cost attributes until the Anthropic provider is used; with
the stub you see node-level spans and latency only.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)
_done = False


def setup() -> bool:
    """Idempotent. Returns True when tracing is active; never raises (tracing must not break the app)."""
    global _done
    if os.environ.get("CASEFILE_TRACING", "").lower() != "phoenix":
        return False
    if _done:
        return True
    try:
        from phoenix.otel import register
        register(project_name="casefile", auto_instrument=True,
                 endpoint=os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006") + "/v1/traces")
        _done = True
        return True
    except Exception as e:  # extra not installed, collector unreachable, ...
        log.warning("Phoenix tracing requested but unavailable: %s: %s", type(e).__name__, e)
        return False
