import requests
from typing import Dict, Any, Optional, List


class SecureLLMProxyClient:
    """
    Python Client SDK for Defensive AI - Secure LLM Proxy Gateway.
    Allows easy integration with any existing Python application or LLM workflow.
    """

    def __init__(self, base_url: str = "http://localhost:8000", api_key: Optional[str] = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self._session = requests.Session()
        if api_key:   # only needed when the gateway is started with PROXY_API_KEY
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    def _request(self, method: str, path: str, **kwargs) -> Dict[str, Any]:
        kwargs.setdefault("timeout", self.timeout)
        response = self._session.request(method, f"{self.base_url}{path}", **kwargs)
        if not response.ok:
            # Surface the gateway's explanation (e.g. 413 too long, 429 rate limit, 502 LLM down).
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise requests.HTTPError(f"{response.status_code} from {path}: {detail}", response=response)
        return response.json()

    def is_online(self) -> bool:
        """Checks if the LLM Proxy server is online."""
        try:
            res = self._session.get(f"{self.base_url}/health", timeout=3)
            return res.status_code == 200 and res.json().get("status") == "online"
        except Exception:
            return False

    def analyze(self, prompt: str, full_scan: bool = False) -> Dict[str, Any]:
        """
        Analyzes a prompt using the 4-tier security detection pipeline.
        Returns detailed scores, risk assessment, and action (ALLOW, SANITIZE_AND_FORWARD, BLOCK).
        """
        return self._request("POST", "/v1/analyze", json={"prompt": prompt, "full_scan": full_scan})

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = "default-protected-llm",
        **options: Any
    ) -> Dict[str, Any]:
        """
        Sends chat completion request through the security proxy gateway.
        If prompt is malicious, returns a security refusal (finish_reason "content_filter").
        If prompt is safe/sanitized, forwards to protected LLM and returns response.
        The verdict is in the "security_eval" field of the result.
        """
        return self._request("POST", "/v1/chat/completions", json={"model": model, "messages": messages, **options})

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
        return self._request("GET", "/v1/stats", timeout=5)
