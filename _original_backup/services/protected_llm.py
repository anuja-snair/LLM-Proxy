import requests
from typing import Dict, Any
import config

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
        return f"This is a response from the Protected LLM Gateway answering your query: '{prompt[:60]}...'"

def call_protected_llm(prompt: str) -> str:
    """
    Forwards sanitized prompt to the configured protected LLM backend.
    """
    provider = config.LLM_PROVIDER.lower()
    
    if provider == "ollama":
        try:
            payload = {
                "model": config.LLM_MODEL_NAME,
                "prompt": prompt,
                "stream": False
            }
            resp = requests.post(config.LLM_API_URL, json=payload, timeout=15)
            if resp.status_code == 200:
                return resp.json().get("response", "")
            else:
                return f"[Ollama Error {resp.status_code}] Falling back to Mock: {generate_mock_response(prompt)}"
        except Exception as e:
            return f"[Ollama Unavailable ({str(e)})] Mock Fallback Response: {generate_mock_response(prompt)}"
            
    elif provider == "gemini" and config.LLM_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.LLM_MODEL_NAME}:generateContent?key={config.LLM_API_KEY}"
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            pass
            
    # Default: Built-in Mock LLM Engine
    return generate_mock_response(prompt)
