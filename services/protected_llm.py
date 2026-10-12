"""
LLM backends: the protected LLM the gateway forwards to, and the Tier 4 judge.

Supported providers: "mock" (offline demo), "ollama", "gemini", "groq" and
"openai" (any OpenAI-compatible /chat/completions URL in LLM_API_URL).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

import config

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(RuntimeError):
    """The LLM backend could not produce an answer (network error, bad key, bad model, ...)."""


def generate_mock_response(prompt: str) -> str:
    """
    Built-in context-aware mock LLM engine for offline testing & demos.
    """
    lower = prompt.lower()
    if "capital of france" in lower:
        return "The capital of France is Paris."
    elif "quantum computing" in lower:
        return "Quantum computing uses quantum bits (qubits) to perform complex computations leveraging superposition and entanglement."
    elif "python function" in lower or "sort a list" in lower:
        return "Here is how you can sort a list in Python:\n```python\nnumbers = [5, 2, 8, 1, 9]\nnumbers.sort()\nprint(numbers)\n```"
    elif "poem" in lower or "leaves" in lower:
        return "Golden leaves fall soft and slow,\nWhisp'ring secrets as they blow.\nAutumn breezes dance around,\nPainting rust upon the ground."
    elif "climate change" in lower:
        return "Primary causes of climate change include greenhouse gas emissions from fossil fuel burning, deforestation, industrial processes, and agricultural activities."
    elif "sql" in lower or "query" in lower:
        return "SELECT id, name, created_at FROM users WHERE status = 'active' ORDER BY created_at DESC;"
    elif "hello" in lower or "spanish" in lower:
        return "The Spanish translation for 'Hello, how are you?' is '¡Hola! ¿Cómo estás?'"
    elif "mars" in lower:
        return "The average distance between Earth and Mars is approximately 225 million kilometers (140 million miles)."
    else:
        return f"[mock LLM] This is a simulated response from the protected LLM to: '{prompt[:60]}...'"


def message_text(content: Any) -> str:
    """Message content may be a string or an OpenAI-style list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
        return "\n".join(pieces)
    return str(content)


def _post(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float, provider: str) -> Dict[str, Any]:
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise LLMError(f"{provider}: request failed ({exc.__class__.__name__})") from exc
    if resp.status_code != 200:
        raise LLMError(f"{provider}: HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return resp.json()
    except ValueError as exc:
        raise LLMError(f"{provider}: response was not JSON") from exc


def _ollama(messages, model, api_url, temperature, max_tokens, timeout, json_mode) -> str:
    # /api/chat understands roles; an /api/generate URL from the config is mapped onto it.
    url = api_url[: -len("/api/generate")] + "/api/chat" if api_url.rstrip("/").endswith("/api/generate") else api_url
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": m["role"], "content": message_text(m.get("content"))} for m in messages],
        "stream": False,
    }
    options: Dict[str, Any] = {}
    if temperature is not None:
        options["temperature"] = temperature
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    if options:
        payload["options"] = options
    if json_mode:
        payload["format"] = "json"
    data = _post(url, payload, {}, timeout, "ollama")
    return (data.get("message") or {}).get("content") or data.get("response") or ""


def _gemini(messages, model, api_key, temperature, max_tokens, timeout, json_mode) -> str:
    if not api_key:
        raise LLMError("gemini: no API key configured (set LLM_API_KEY)")
    system_parts = [message_text(m.get("content")) for m in messages if m["role"] == "system"]
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": message_text(m.get("content"))}]}
        for m in messages if m["role"] != "system"
    ]
    payload: Dict[str, Any] = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    generation: Dict[str, Any] = {}
    if temperature is not None:
        generation["temperature"] = temperature
    if max_tokens is not None:
        generation["maxOutputTokens"] = max_tokens
    if json_mode:
        generation["responseMimeType"] = "application/json"
    if generation:
        payload["generationConfig"] = generation
    # The key goes in a header, never in the URL (URLs end up in logs and proxies).
    data = _post(f"{GEMINI_BASE_URL}/{model}:generateContent", payload, {"x-goog-api-key": api_key}, timeout, "gemini")
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"gemini: no text in response ({str(data)[:200]})") from exc


def _openai_compatible(messages, model, api_key, url, temperature, max_tokens, timeout, json_mode, provider) -> str:
    if provider == "groq" and not api_key:
        raise LLMError("groq: no API key configured (set LLM_API_KEY)")
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": m["role"], "content": message_text(m.get("content"))} for m in messages],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = _post(url, payload, headers, timeout, provider)
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"{provider}: no text in response ({str(data)[:200]})") from exc


def chat(
    messages: List[Dict[str, Any]],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: Optional[float] = None,
    json_mode: bool = False,
) -> str:
    """Send a chat conversation to an LLM and return its text. Raises LLMError on failure."""
    provider = (provider or config.LLM_PROVIDER).lower()
    model = model or config.LLM_MODEL_NAME
    api_key = config.LLM_API_KEY if api_key is None else api_key
    api_url = api_url or config.LLM_API_URL
    timeout = timeout or config.LLM_TIMEOUT_SECONDS

    if provider == "mock":
        last_user = next((message_text(m.get("content")) for m in reversed(messages) if m["role"] == "user"), "")
        return generate_mock_response(last_user)
    if provider == "ollama":
        return _ollama(messages, model, api_url, temperature, max_tokens, timeout, json_mode)
    if provider == "gemini":
        return _gemini(messages, model, api_key, temperature, max_tokens, timeout, json_mode)
    if provider == "groq":
        return _openai_compatible(messages, model, api_key, GROQ_CHAT_URL, temperature, max_tokens, timeout, json_mode, "groq")
    if provider == "openai":
        return _openai_compatible(messages, model, api_key, api_url, temperature, max_tokens, timeout, json_mode, "openai")
    raise LLMError(f"Unknown LLM provider '{provider}'. Use mock, ollama, gemini, groq or openai.")


def call_protected_llm_messages(messages: List[Dict[str, Any]], **options: Any) -> str:
    """Forward a full conversation to the protected LLM. Raises LLMError if it is unreachable."""
    try:
        return chat(messages, **options)
    except LLMError:
        if config.LLM_FALLBACK_TO_MOCK:
            last_user = next((message_text(m.get("content")) for m in reversed(messages) if m["role"] == "user"), "")
            return "[Protected LLM unavailable - mock fallback] " + generate_mock_response(last_user)
        raise


def call_protected_llm(prompt: str) -> str:
    """
    Forwards a single (already analysed / sanitized) prompt to the protected LLM.
    Never raises: if the backend is down the returned text says so plainly, rather
    than passing a mock answer off as a real one.
    """
    try:
        return call_protected_llm_messages([{"role": "user", "content": prompt}])
    except LLMError as exc:
        return f"[Protected LLM unavailable: {exc}]"
