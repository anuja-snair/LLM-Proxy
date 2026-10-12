import requests
from typing import Dict, Any, Optional, List, Union

class SecureLLMProxyClient:
    """
    Python Client SDK for Defensive AI - Secure LLM Proxy Gateway.
    Allows easy integration with any existing Python application or LLM workflow.
    """
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')

    def is_online(self) -> bool:
        """Checks if the LLM Proxy server is online."""
        try:
            res = requests.get(f"{self.base_url}/", timeout=3)
            return res.status_code == 200 and res.json().get("status") == "online"
        except Exception:
            return False

    def analyze(self, prompt: str) -> Dict[str, Any]:
        """
        Analyzes a prompt using the 4-tier security detection pipeline.
        Returns detailed scores, risk assessment, and action (ALLOW, SANITIZE_AND_FORWARD, BLOCK).
        """
        response = requests.post(
            f"{self.base_url}/v1/analyze",
            json={"prompt": prompt},
            timeout=10
        )
        response.raise_for_status()
        return response.json()

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = "default-protected-llm"
    ) -> Dict[str, Any]:
        """
        Sends chat completion request through the security proxy gateway.
        If prompt is malicious, returns a security refusal.
        If prompt is safe/sanitized, forwards to protected LLM and returns response.
        """
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": model, "messages": messages},
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    def generate(self, prompt: str) -> str:
        """
        Helper method to get assistant response string directly for a single prompt.
        """
        result = self.chat_completion(messages=[{"role": "user", "content": prompt}])
        choices = result.get("choices", [])
        if choices:
            return choices[0]["message"]["content"]
        return "No response generated."

    def get_stats(self) -> Dict[str, Any]:
        """Gets current firewall stats and block rates."""
        response = requests.get(f"{self.base_url}/v1/stats", timeout=5)
        response.raise_for_status()
        return response.json()
