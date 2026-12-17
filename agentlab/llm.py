"""LLM client factory.

Everything in this repo talks to models through the OpenAI-compatible
Chat Completions API, so the same code runs against OpenAI, Ollama, vLLM,
OpenRouter, etc. (book ch.2.2). Configure with environment variables or a
`.env` file at the repo root:

    LLM_BASE_URL   optional, e.g. http://localhost:11434/v1 for Ollama
    LLM_API_KEY    API key (Ollama accepts any string)
    LLM_MODEL      model name that supports tool calling
"""

from __future__ import annotations

import os
from pathlib import Path

_ENV_LOADED = False


def load_dotenv(path: str | Path | None = None) -> None:
    """Tiny .env loader so we don't need python-dotenv. Existing env vars win."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    env_path = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def make_client():
    """Return an `openai.OpenAI` client configured from the environment."""
    from openai import OpenAI

    load_dotenv()
    return OpenAI(
        base_url=os.getenv("LLM_BASE_URL") or None,
        api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY",
    )


def default_model() -> str:
    load_dotenv()
    model = os.getenv("LLM_MODEL")
    if not model:
        raise RuntimeError("請在 .env 設定 LLM_MODEL（參考 .env.example）")
    return model
