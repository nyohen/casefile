"""Paths and tunables in one place. Everything can be overridden by environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CASEFILE_DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.environ.get("CASEFILE_DB", DATA_DIR / "casefile.db"))
MODEL_PATH = Path(os.environ.get("CASEFILE_MODEL_PATH", DATA_DIR / "risk_model.joblib"))
UI_DIR = Path(os.environ.get("CASEFILE_UI_DIR", ROOT / "frontend" / "dist"))
EVAL_OUT = DATA_DIR / "eval_results.json"

# Agent
MAX_VERIFY_LOOPS = 3          # times the verifier may send the case back to the investigator
REPORTING_THRESHOLD = 10_000  # CAD; structuring rule looks just below this. [VERIFY against FINTRAC]

# LLM provider: "stub" (offline, deterministic) or "anthropic" (needs ANTHROPIC_API_KEY)
PROVIDER = os.environ.get("CASEFILE_PROVIDER", "stub")
ANTHROPIC_MODEL = os.environ.get("CASEFILE_ANTHROPIC_MODEL", "claude-sonnet-5-5")
COMPAT_MODEL = os.environ.get("CASEFILE_MODEL")  # gemini / groq / openrouter: override the service's default model
# Stub-only: probability that the stub writer corrupts a claim. Lets us exercise the verifier loop.
STUB_FAULT_RATE = float(os.environ.get("CASEFILE_FAULT_RATE", "0"))

# Indicator retrieval: "auto" (bge-small if loadable, else TF-IDF) | "bge" (fail if unavailable) | "tfidf"
RETRIEVER = os.environ.get("CASEFILE_RETRIEVER", "auto")
