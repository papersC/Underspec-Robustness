"""Unit tests for OpenAICompatibleClient retries, truncation, and failure tracking."""

import pytest
import requests

from underspec_robustness.client import OpenAICompatibleClient, RuntimeFailureError


class _FakeHTTPResponse:
    def __init__(self, status_code: int, payload=None, text: str = "", headers=None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeSession:
    def __init__(self, actions) -> None:
        self._actions = list(actions)
        self.calls = 0
        self.last_json = None

    def post(self, url, headers=None, json=None, timeout=None):
        self.last_json = json
        action = self._actions[min(self.calls, len(self._actions) - 1)]
        self.calls += 1
        if isinstance(action, Exception):
            raise action
        return action


def test_retries_429_and_empty_then_succeeds():
    session = _FakeSession(
        [
            _FakeHTTPResponse(429, text="rate limit"),
            _FakeHTTPResponse(
                200,
                payload={
                    "choices": [{"message": {"content": "   "}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 256},
                },
            ),
            _FakeHTTPResponse(
                200,
                payload={
                    "model": "openai/gpt-oss-20b",
                    "choices": [{"message": {"content": "Final Answer: 42"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                },
            ),
        ]
    )
    sleeps = []
    client = OpenAICompatibleClient(
        base_url="http://localhost:8000/v1",
        api_key="test-key",
        max_api_retries=3,
        max_empty_retries=2,
        post_call_delay_s=0.5,
        backoff_base_s=0.1,
        session=session,
        sleep_fn=sleeps.append,
    )
    resp = client.chat_completion(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "Solve"}],
        max_tokens=256,
        temperature=0.0,
    )
    assert resp.text == "Final Answer: 42"
    assert resp.input_tokens == 20
    assert resp.output_tokens == 12
    assert resp.truncated is False
    assert session.last_json["max_tokens"] == 256
    assert session.last_json["temperature"] == 0.0
    assert len(sleeps) == 3  # 429 backoff + empty retry + post-call delay


def test_exhausted_empty_truncated_raises_runtime_failure():
    session = _FakeSession(
        [
            _FakeHTTPResponse(
                200,
                payload={
                    "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 256},
                },
            )
        ]
    )
    client = OpenAICompatibleClient(
        base_url="http://localhost:8000/v1",
        api_key="test-key",
        max_empty_retries=2,
        post_call_delay_s=0.0,
        session=session,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RuntimeFailureError) as exc_info:
        client.chat_completion(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "Solve"}],
            max_tokens=256,
        )
    assert exc_info.value.category == "empty_output_truncated"


def test_request_exception_retries_and_fails():
    session = _FakeSession([requests.Timeout("timed out")])
    client = OpenAICompatibleClient(
        base_url="http://localhost:8000/v1",
        api_key="test-key",
        max_api_retries=2,
        post_call_delay_s=0.0,
        session=session,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RuntimeFailureError) as exc_info:
        client.chat_completion(
            model="qwen/qwen3-32b",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=512,
        )
    assert exc_info.value.category == "request_exception"
    assert session.calls == 3
