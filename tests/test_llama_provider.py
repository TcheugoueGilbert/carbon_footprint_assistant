"""Llama (Ollama-compatible) provider tests with a mocked HTTP layer."""

from __future__ import annotations

import pytest

from carbon_assistant.llm.base import LLMProviderError
from carbon_assistant.llm.llama_provider import LlamaProvider


class _Resp:
    def __init__(self, data, ok=True):
        self._data, self._ok = data, ok

    def raise_for_status(self):
        if not self._ok:
            raise RuntimeError("HTTP 500")

    def json(self):
        return self._data


def _provider(monkeypatch, post):
    monkeypatch.setattr("time.sleep", lambda s: None)
    p = LlamaProvider(base_url="http://x:1/", model="llama3.1", max_retries=1)
    p._requests = type("R", (), {"post": staticmethod(post)})
    return p


def test_generate_sends_json_format_and_returns_content(monkeypatch):
    seen = {}

    def post(url, json, timeout):
        seen.update(url=url, payload=json)
        return _Resp({"message": {"content": "hello"}})

    out = _provider(monkeypatch, post).generate("hi", system="sys", json_mode=True)
    assert out == "hello"
    assert seen["url"] == "http://x:1/api/chat"
    assert seen["payload"]["format"] == "json"
    assert seen["payload"]["messages"][0]["role"] == "system"


def test_failure_is_wrapped_in_provider_error(monkeypatch):
    def post(url, json, timeout):
        return _Resp({}, ok=False)

    with pytest.raises(LLMProviderError, match="Llama request failed"):
        _provider(monkeypatch, post).generate("hi")
