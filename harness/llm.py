"""Thin OpenAI-compatible chat-completions client with tool calling.

Works with OpenRouter (default), OpenAI, DeepInfra, a local vLLM/Ollama, ...
anything that speaks POST {base_url}/chat/completions. Stdlib only.
The API key is read from an environment variable and never logged.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
DEFAULT_KEY_ENV = os.environ.get("LLM_API_KEY_ENV", "OPENROUTER_API_KEY")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-4.1-mini")

TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class LLMError(RuntimeError):
    pass


class Usage:
    """Thread-safe running totals shared by every agent in a run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.cost = 0.0

    def add(self, usage):
        with self._lock:
            self.calls += 1
            self.prompt_tokens += usage.get("prompt_tokens", 0) or 0
            self.completion_tokens += usage.get("completion_tokens", 0) or 0
            self.cost += float(usage.get("cost") or usage.get("estimated_cost") or 0)

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self):
        return {"llm_calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens, "cost_usd": round(self.cost, 5)}


class LLM:
    def __init__(self, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL, api_key_env=DEFAULT_KEY_ENV,
                 log=None, temperature=0.2, max_tokens=32768, max_retries=5, timeout=120):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = (os.environ.get(api_key_env) or "").strip()
        if not self.api_key:
            raise LLMError(f"environment variable {api_key_env} is not set")
        self.log, self.temperature, self.max_tokens = log, temperature, max_tokens
        self.max_retries, self.timeout = max_retries, timeout
        self.usage = Usage()

    def chat(self, messages, tools=None, agent="agent"):
        """One chat completion. Returns the assistant message dict."""
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens,
                "usage": {"include": True}}
        if tools:
            body["tools"] = tools
        t0 = time.time()
        data = self._post(body)
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage") or {}
        self.usage.add(usage)
        if self.log:
            self.log.emit("llm_call", agent=agent, model=self.model,
                          latency=round(time.time() - t0, 2),
                          prompt_tokens=usage.get("prompt_tokens"),
                          completion_tokens=usage.get("completion_tokens"),
                          finish_reason=choice.get("finish_reason"),
                          tool_calls=[tc["function"]["name"] for tc in msg.get("tool_calls") or []],
                          text=(msg.get("content") or "")[:500])
        return msg

    def _post(self, body):
        payload = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "X-Title": "edge-harness"}
        last = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", payload, headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                if "choices" in data and data["choices"]:
                    return data
                last = LLMError(f"no choices in response: {str(data)[:300]}")
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                last = LLMError(f"HTTP {e.code}: {detail}")
                if e.code not in TRANSIENT:
                    raise last
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last = LLMError(f"network error: {e}")
            if self.log:
                self.log.emit("llm_retry", attempt=attempt, error=str(last)[:300])
            time.sleep(min(30, 2 ** attempt))
        raise last
