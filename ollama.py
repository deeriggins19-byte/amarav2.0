#!/usr/bin/env python3
import os
import logging
import requests
import time
from requests.adapters import HTTPAdapter

try:
    import openai
except Exception:
    openai = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_HTTP_SESSION = requests.Session()
_HTTP_SESSION.mount("http://", HTTPAdapter(pool_connections=8, pool_maxsize=16))
_HTTP_SESSION.mount("https://", HTTPAdapter(pool_connections=8, pool_maxsize=16))
_OLLAMA_HEALTH = {"ts": 0.0, "ok": None}


def _ollama_reachable(ollama_url: str) -> bool:
    now = time.time()
    cache_ttl = int(os.getenv("OLLAMA_HEALTH_CACHE_SECONDS", "8"))
    if _OLLAMA_HEALTH["ok"] is not None and (now - _OLLAMA_HEALTH["ts"]) < cache_ttl:
        return bool(_OLLAMA_HEALTH["ok"])

    try:
        _HTTP_SESSION.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=(1.5, 1.5))
        ok = True
    except Exception:
        ok = False

    _OLLAMA_HEALTH["ts"] = now
    _OLLAMA_HEALTH["ok"] = ok
    return ok


def _friendly_error_message(provider: str, error: Exception) -> str:
    text = str(error)
    lowered = text.lower()
    if "insufficient_quota" in lowered or "error code: 429" in lowered:
        return "OpenAI quota is exceeded. Add billing/credits, or switch to local Ollama mode."
    if "openai_api_key" in lowered and "required" in lowered:
        return "OPENAI_API_KEY is missing. Set it to use OpenAI provider."
    return text


def _openai_chat(model, messages, temperature=0.7, max_tokens=800):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required for OpenAI provider")
    if OpenAI is None and openai is None:
        raise RuntimeError("openai package not installed")

    base_url = os.getenv("OPENAI_BASE_URL")
    openai_model = os.getenv("OPENAI_MODEL", model or "gpt-4o-mini")
    if OpenAI is not None:
        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=openai_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content
    else:
        openai.api_key = api_key
        if base_url:
            openai.base_url = base_url
        resp = openai.ChatCompletion.create(
            model=openai_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp["choices"][0]["message"]["content"]
    return text


def _ollama_chat(model, messages, temperature=0.5, max_tokens=180):
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    fail_fast = os.getenv("OLLAMA_FAIL_FAST", "true").lower() in ("1", "true", "yes")
    if fail_fast and not _ollama_reachable(ollama_url):
        raise RuntimeError("Ollama is unreachable (fail-fast enabled)")

    url = f"{ollama_url.rstrip('/')}/api/chat"
    # Keep timeout generous enough for cold starts but tuned for interactive chat latency.
    configured_timeout = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "12"))
    max_wait_cap = int(os.getenv("OLLAMA_MAX_WAIT_SECONDS", "30"))
    timeout_seconds = max(2, min(configured_timeout, max_wait_cap))
    configured_num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "48"))
    requested_max_tokens = int(max_tokens) if isinstance(max_tokens, (int, float)) else configured_num_predict
    num_predict_cap = int(os.getenv("OLLAMA_NUM_PREDICT_CAP", "48"))
    num_predict = max(32, min(configured_num_predict, requested_max_tokens, num_predict_cap))
    num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "768"))
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        "options": {
            "num_predict": num_predict,
            "temperature": float(temperature),
            "num_ctx": num_ctx,
        },
    }
    r = _HTTP_SESSION.post(url, json=payload, timeout=(5, timeout_seconds))
    r.raise_for_status()
    data = r.json()
    # Ollama responses vary by version. Try common fields.
    if isinstance(data, dict):
        if "response" in data:
            return data["response"]
        if "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content")
    return str(data)


def chat(model: str, messages: list, stream: bool = False, temperature: float = 0.7, max_tokens: int = 800):
    """A small compatibility wrapper named `chat` so main_enhanced.py (which calls
    `ollama.chat(...)`) works while defaulting to Ollama unless OpenAI is requested.

    Returns: dict with structure {'message': {'content': '<text>'}}
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    try:
        if provider == "openai":
            text = _openai_chat(model, messages, temperature=temperature, max_tokens=max_tokens)
        elif provider == "auto":
            try:
                text = _ollama_chat(model, messages, temperature=temperature, max_tokens=max_tokens)
            except Exception as ollama_error:
                # In auto mode, fail over to OpenAI when configured.
                if os.getenv("OPENAI_API_KEY"):
                    logger.warning("Ollama failed, trying OpenAI fallback: %s", ollama_error)
                    text = _openai_chat(model, messages, temperature=temperature, max_tokens=max_tokens)
                else:
                    raise
        else:
            text = _ollama_chat(model, messages, temperature=temperature, max_tokens=max_tokens)

        if text is None:
            text = ""
        return {"message": {"content": text}}

    except Exception as e:
        logger.error("LLM chat error (%s): %s", provider, e)
        # Keep the error surface minimal for callers
        return {"message": {"content": f"[LLM error] {_friendly_error_message(provider, e)}"}}