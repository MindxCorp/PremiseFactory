"""
Standalone Multi-Provider LLM Client for Optional Deep Semantic Extraction.

PremiseFactory works 100% offline with its deterministic Copi rule-based engine
by default (`provider = "none"`). Users may optionally configure an LLM provider
for deep semantic premise extraction (still strictly verified against the Copi AST):

Supported providers:
- `none`      : Deterministic Copi engine only (default, zero network/API keys)
- `ollama`    : Local or remote Ollama server (e.g. `deepseek-r1:14b`, `llama3.1`)
- `openai`    : OpenAI Chat Completions API (requires `OPENAI_API_KEY`)
- `anthropic` : Anthropic Messages API (requires `ANTHROPIC_API_KEY`)
- `custom`    : Any OpenAI-compatible HTTP endpoint (DeepSeek, Groq, OpenRouter, LM Studio, vLLM)
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from premise_factory.config import ENV_FILE

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "deepseek-r1:14b"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"

VALID_PROVIDERS = {"none", "ollama", "openai", "anthropic", "custom"}

_CONFIG: Dict[str, Any] = {
    "provider": os.getenv("LLM_PROVIDER", "none").strip().lower() or "none",
    "model": os.getenv("LLM_MODEL", DEFAULT_OLLAMA_MODEL).strip(),
    "ollama_base_url": os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).strip(),
    "openai_api_key": os.getenv("OPENAI_API_KEY", "").strip(),
    "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", "").strip(),
    "custom_base_url": os.getenv("CUSTOM_BASE_URL", "https://api.deepseek.com/v1").strip(),
    "custom_api_key": os.getenv("CUSTOM_API_KEY", "").strip(),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.1")),
    "timeout": float(os.getenv("LLM_TIMEOUT", "45.0")),
}


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) > 12:
        return f"{value[:6]}...{value[-4:]}"
    return "***"


def _normalize_ollama_url(url: str) -> str:
    clean = (url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if "://localhost" in clean:
        clean = clean.replace("://localhost", "://127.0.0.1")
    return clean


def _is_openai_reasoning_model(model: str) -> bool:
    m = (model or "").strip().lower()
    return m.startswith(("o1", "o3", "o4"))


def strip_think_tags(text: str) -> str:
    """Removes <think>...</think> reasoning traces emitted by models like DeepSeek-R1."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    # Some Ollama DeepSeek-R1 templates prefill <think>, so the output contains only a closing </think>
    if "</think>" in cleaned.lower():
        cleaned = re.sub(r"^[\s\S]*?</think>", "", cleaned, count=1, flags=re.IGNORECASE)
    # Remove any stray opening <think> tag if unclosed
    cleaned = re.sub(r"<think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def has_active_llm() -> Tuple[bool, str]:
    """Checks whether an LLM provider is enabled and has required configuration."""
    provider = (_CONFIG.get("provider") or "none").lower()
    if provider == "none":
        return False, "LLM extraction is disabled (provider=none)."
    if provider == "ollama":
        return True, ""
    if provider == "openai":
        key = _CONFIG.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")
        return (bool(key), "" if key else "Missing OPENAI_API_KEY.")
    if provider == "anthropic":
        key = _CONFIG.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY", "")
        return (bool(key), "" if key else "Missing ANTHROPIC_API_KEY.")
    if provider == "custom":
        base_url = _CONFIG.get("custom_base_url") or os.getenv("CUSTOM_BASE_URL", "")
        return (bool(base_url), "" if base_url else "Missing CUSTOM_BASE_URL.")
    return False, f"Unsupported LLM provider '{provider}'."


def get_llm_config() -> Dict[str, Any]:
    """Returns a UI-safe configuration dictionary with API keys masked."""
    ready, reason = has_active_llm()
    return {
        "provider": _CONFIG["provider"],
        "model": _CONFIG["model"],
        "ollama_base_url": _CONFIG["ollama_base_url"],
        "custom_base_url": _CONFIG["custom_base_url"],
        "temperature": _CONFIG["temperature"],
        "timeout": _CONFIG["timeout"],
        "openai_api_key_set": bool(_CONFIG.get("openai_api_key")),
        "openai_api_key_masked": _mask_secret(_CONFIG.get("openai_api_key", "")),
        "anthropic_api_key_set": bool(_CONFIG.get("anthropic_api_key")),
        "anthropic_api_key_masked": _mask_secret(_CONFIG.get("anthropic_api_key", "")),
        "custom_api_key_set": bool(_CONFIG.get("custom_api_key")),
        "custom_api_key_masked": _mask_secret(_CONFIG.get("custom_api_key", "")),
        "ready": ready,
        "status_note": reason or f"Ready ({_CONFIG['provider']}:{_CONFIG['model']})",
    }


def _persist_env_updates(updates: Dict[str, str]) -> bool:
    """Safely updates or appends key=value lines in PremiseFactory's local `.env`."""
    lines: List[str] = []
    if ENV_FILE.exists():
        try:
            lines = ENV_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
        except Exception:
            lines = []

    updated_keys = set()
    new_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}\n")
                updated_keys.add(k)
                continue
        new_lines.append(line)

    for k, v in updates.items():
        if k not in updated_keys:
            new_lines.append(f"{k}={v}\n")

    try:
        ENV_FILE.write_text("".join(new_lines), encoding="utf-8")
        return True
    except Exception:
        return False


def set_llm_config(new_config: Dict[str, Any], persist_to_env: bool = True) -> Dict[str, Any]:
    """Updates standalone LLM configuration in memory and optionally writes `.env`."""
    env_updates: Dict[str, str] = {}

    str_fields = {
        "provider": "LLM_PROVIDER",
        "model": "LLM_MODEL",
        "ollama_base_url": "OLLAMA_BASE_URL",
        "openai_api_key": "OPENAI_API_KEY",
        "anthropic_api_key": "ANTHROPIC_API_KEY",
        "custom_base_url": "CUSTOM_BASE_URL",
        "custom_api_key": "CUSTOM_API_KEY",
    }

    for field_name, env_key in str_fields.items():
        if field_name not in new_config or new_config[field_name] is None:
            continue
        val = str(new_config[field_name]).strip()
        # Do not overwrite an existing API key when the UI sends an empty placeholder
        if field_name.endswith("_api_key") and val == "":
            continue
        if field_name == "provider":
            val = val.lower()
            if val not in VALID_PROVIDERS:
                raise ValueError(f"Invalid provider '{val}'. Choose one of: {', '.join(sorted(VALID_PROVIDERS))}.")
        _CONFIG[field_name] = val
        os.environ[env_key] = val
        env_updates[env_key] = val

    for num_field, env_key in (("temperature", "LLM_TEMPERATURE"), ("timeout", "LLM_TIMEOUT")):
        if num_field in new_config and new_config[num_field] is not None:
            try:
                fval = float(new_config[num_field])
                _CONFIG[num_field] = fval
                os.environ[env_key] = str(fval)
                env_updates[env_key] = str(fval)
            except (TypeError, ValueError):
                pass

    if persist_to_env and env_updates:
        _persist_env_updates(env_updates)

    return get_llm_config()


def fetch_ollama_models(base_url: Optional[str] = None) -> Dict[str, Any]:
    """Queries a local or remote Ollama server for installed models."""
    url = _normalize_ollama_url(base_url or _CONFIG.get("ollama_base_url", DEFAULT_OLLAMA_URL))
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{url}/api/tags")
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name") for m in data.get("models", []) if m.get("name")]
                return {"connected": True, "url": url, "models": models, "count": len(models)}
            return {
                "connected": False,
                "url": url,
                "error": f"HTTP {resp.status_code}: {resp.text[:120]}",
                "models": [],
            }
    except Exception as e:
        return {"connected": False, "url": url, "error": str(e), "models": []}


def request_chat_completion(
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = None,
    timeout: Optional[float] = None,
    json_mode: bool = False,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Dispatches a chat completion request to the currently configured standalone LLM provider.
    Returns `(content_or_None, {"provider": ..., "model": ..., ...})`.
    """
    ready, _ = has_active_llm()
    provider = (_CONFIG.get("provider") or "none").lower()
    model = _CONFIG.get("model") or DEFAULT_OLLAMA_MODEL
    meta: Dict[str, Any] = {"provider": provider, "model": model}
    if not ready:
        return None, meta

    temp = _CONFIG["temperature"] if temperature is None else float(temperature)
    req_timeout = _CONFIG["timeout"] if timeout is None else float(timeout)

    # 1. Ollama
    if provider == "ollama":
        url = _normalize_ollama_url(_CONFIG.get("ollama_base_url", DEFAULT_OLLAMA_URL))
        # Ollama defaults num_ctx to 2048/4096 unless specified, which truncates large chunks + system prompt!
        est_input_tokens = (len(system_prompt) + len(user_prompt)) // 3 + 512
        num_ctx = min(32768, max(8192, est_input_tokens + 4096))
        num_predict = 4096

        def _ollama_call(use_json_format: bool, disable_think: bool = False) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
            body: Dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": temp,
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                },
            }
            if use_json_format:
                body["format"] = "json"
            if disable_think:
                body["think"] = False
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(f"{url}/api/chat", json=body)
                if resp.status_code != 200:
                    return None, f"Ollama HTTP {resp.status_code}: {resp.text[:160]}", {}
                j = resp.json()
                msg = j.get("message") or {}
                content = (msg.get("content") or "").strip()
                thinking = (msg.get("thinking") or "").strip()
                info = {
                    "done_reason": j.get("done_reason"),
                    "prompt_eval_count": j.get("prompt_eval_count"),
                    "eval_count": j.get("eval_count"),
                    "num_ctx": num_ctx,
                }
                # If Ollama put text in `thinking` and left `content` empty (e.g. token cap inside think)
                if not content and thinking:
                    content = thinking
                    info["from_thinking_field"] = True
                return content, None, info

        try:
            # For JSON extraction with reasoning models (e.g. deepseek-r1), format="json" enforces valid JSON
            content, err, info = _ollama_call(use_json_format=json_mode, disable_think=json_mode)
            if err and json_mode:
                # Older Ollama versions reject `think: false` -> retry with format="json" only
                content, err, info = _ollama_call(use_json_format=True, disable_think=False)
            if (err or not content) and json_mode:
                # Final fallback without format constraint
                content, err, info = _ollama_call(use_json_format=False, disable_think=False)

            meta.update(info)
            if err:
                meta["error"] = err
                return None, meta
            return content, meta
        except Exception as e:
            meta["error"] = f"Ollama request error ({type(e).__name__}): {e}"
            return None, meta

    # 2. OpenAI (pure httpx — no extra SDK required)
    if provider == "openai":
        api_key = _CONFIG.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            meta["error"] = "Missing OPENAI_API_KEY"
            return None, meta
        try:
            if _is_openai_reasoning_model(model):
                payload: Dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "developer", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
            else:
                payload = {
                    "model": model,
                    "temperature": temp,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                )
                if resp.status_code == 200:
                    choices = resp.json().get("choices") or []
                    if choices:
                        return choices[0].get("message", {}).get("content", ""), meta
                meta["error"] = f"OpenAI HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            meta["error"] = f"OpenAI request error ({type(e).__name__}): {e}"
            return None, meta
        return None, meta

    # 3. Anthropic Messages API
    if provider == "anthropic":
        api_key = _CONFIG.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            meta["error"] = "Missing ANTHROPIC_API_KEY"
            return None, meta
        try:
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(
                    ANTHROPIC_API_URL,
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": ANTHROPIC_API_VERSION,
                        "content-type": "application/json",
                    },
                    json={
                        "model": model,
                        "max_tokens": 4096,
                        "temperature": temp,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}],
                    },
                )
                if resp.status_code == 200:
                    blocks = resp.json().get("content") or []
                    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
                    return "\n".join(texts).strip(), meta
                meta["error"] = f"Anthropic HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            meta["error"] = f"Anthropic request error ({type(e).__name__}): {e}"
            return None, meta
        return None, meta

    # 4. Custom OpenAI-compatible endpoint
    if provider == "custom":
        base_url = (_CONFIG.get("custom_base_url") or "").rstrip("/")
        if not base_url:
            meta["error"] = "Missing CUSTOM_BASE_URL"
            return None, meta
        api_key = _CONFIG.get("custom_api_key") or os.getenv("CUSTOM_API_KEY", "") or "not-required"
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        try:
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "temperature": temp,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                if resp.status_code == 200:
                    choices = resp.json().get("choices") or []
                    if choices:
                        return choices[0].get("message", {}).get("content", ""), meta
                meta["error"] = f"Custom LLM HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            meta["error"] = f"Custom LLM request error ({type(e).__name__}): {e}"
            return None, meta
        return None, meta

    return None, meta
