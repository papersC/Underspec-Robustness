"""OpenAI-compatible LLM client with per-step max_tokens, retries, and failure tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol

import requests


class RuntimeFailureError(RuntimeError):
    """Raised when no usable completion is obtained after configured retries."""

    def __init__(self, category: str, message: str, attempts: int = 0) -> None:
        super().__init__(message)
        self.category = category
        self.attempts = attempts


@dataclass
class LLMResponse:
    """Normalized response from a single chat-completion call."""

    text: str
    finish_reason: Optional[str]
    input_tokens: int
    output_tokens: int
    model: str
    latency_s: float = 0.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class LLMClient(Protocol):
    """Minimal protocol implemented by live and mock clients."""

    def chat_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


class OpenAICompatibleClient:
    """HTTP client for Groq, vLLM, Ollama, HuggingFace, xAI, and OpenAI endpoints.

    Follows the retry & failure semantics of Table 3 / Section 5.4:
    - Request timeout (default 60 s)
    - Up to 'max_api_retries' retries for request exceptions, HTTP 429,
      non-200 status codes, and malformed JSON payloads
    - Up to 'max_empty_retries' retries for empty-text completions
    - Configurable 'post_call_delay_s' pause between requests
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_s: float = 60.0,
        max_api_retries: int = 6,
        max_empty_retries: int = 3,
        post_call_delay_s: float = 2.0,
        backoff_base_s: float = 1.0,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_api_retries = max_api_retries
        self.max_empty_retries = max_empty_retries
        self.post_call_delay_s = post_call_delay_s
        self.backoff_base_s = backoff_base_s
        self._session = session or requests.Session()
        self._sleep = sleep_fn

    def chat_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }

        api_attempts = 0
        empty_attempts = 0
        last_category = "unknown_error"
        last_error = "Unknown failure"

        while True:
            t0 = time.monotonic()
            try:
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as exc:
                api_attempts += 1
                last_category = "request_exception"
                last_error = f"{type(exc).__name__}: {exc}"
                if api_attempts > self.max_api_retries:
                    raise RuntimeFailureError(
                        last_category,
                        f"API request failed after {api_attempts} attempts: {last_error}",
                        attempts=api_attempts,
                    ) from exc
                self._sleep(self.backoff_base_s * (2 ** (api_attempts - 1)))
                continue

            latency_s = time.monotonic() - t0

            if resp.status_code == 429:
                api_attempts += 1
                last_category = "http_429_rate_limit"
                last_error = f"HTTP 429: {resp.text[:200]}"
                if api_attempts > self.max_api_retries:
                    raise RuntimeFailureError(
                        last_category,
                        f"Rate-limited after {api_attempts} attempts: {last_error}",
                        attempts=api_attempts,
                    )
                retry_after = resp.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else self.backoff_base_s * (2 ** (api_attempts - 1))
                )
                self._sleep(delay)
                continue

            if resp.status_code != 200:
                api_attempts += 1
                last_category = f"http_{resp.status_code}"
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if api_attempts > self.max_api_retries:
                    raise RuntimeFailureError(
                        last_category,
                        f"Non-200 status after {api_attempts} attempts: {last_error}",
                        attempts=api_attempts,
                    )
                self._sleep(self.backoff_base_s * (2 ** (api_attempts - 1)))
                continue

            try:
                data = resp.json()
                choice = data["choices"][0]
                message = choice.get("message") or {}
                content = message.get("content")
                finish_reason = choice.get("finish_reason")
                usage = data.get("usage") or {}
                input_tokens = int(usage.get("prompt_tokens", 0) or 0)
                output_tokens = int(usage.get("completion_tokens", 0) or 0)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                api_attempts += 1
                last_category = "invalid_structured_output"
                last_error = f"Malformed response payload: {exc}"
                if api_attempts > self.max_api_retries:
                    raise RuntimeFailureError(
                        last_category,
                        f"Malformed payload after {api_attempts} attempts: {last_error}",
                        attempts=api_attempts,
                    ) from exc
                self._sleep(self.backoff_base_s * (2 ** (api_attempts - 1)))
                continue

            text = (content or "").strip()
            if not text:
                empty_attempts += 1
                last_category = (
                    "empty_output_truncated"
                    if finish_reason == "length"
                    else "empty_output"
                )
                last_error = (
                    f"Empty text completion (finish_reason={finish_reason!r}, "
                    f"attempt {empty_attempts}/{self.max_empty_retries})"
                )
                if empty_attempts > self.max_empty_retries:
                    raise RuntimeFailureError(
                        last_category,
                        f"Empty output after {empty_attempts} attempts: {last_error}",
                        attempts=empty_attempts,
                    )
                self._sleep(self.backoff_base_s)
                continue

            if self.post_call_delay_s > 0:
                self._sleep(self.post_call_delay_s)

            return LLMResponse(
                text=text,
                finish_reason=finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                model=str(data.get("model", model)),
                latency_s=latency_s,
            )
