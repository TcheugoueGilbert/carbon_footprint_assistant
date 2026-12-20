"""Tests for provider selection logic in llm/factory.py.

These tests never make real network calls: for hosted providers we simply
assert that a clear, actionable error is raised when credentials are
missing, and that a valid instance is constructed once a key is present
(construction only - we don't invoke .generate()).
"""

from __future__ import annotations

import pytest

from carbon_assistant.config import Settings
from carbon_assistant.llm.base import LLMProviderError
from carbon_assistant.llm.factory import get_llm_provider


def _settings(**overrides) -> Settings:
    base = dict(
        default_provider="groq",
        openai_api_key=None,
        gemini_api_key=None,
        groq_api_key=None,
        llama_api_base="http://localhost:11434",
    )
    base.update(overrides)
    return Settings(**base)


def test_unknown_provider_raises():
    with pytest.raises(LLMProviderError):
        get_llm_provider(provider="not-a-real-provider", settings=_settings())  # type: ignore[arg-type]


def test_openai_without_key_raises():
    with pytest.raises(LLMProviderError, match="OPENAI_API_KEY"):
        get_llm_provider(provider="openai", settings=_settings(openai_api_key=None))


def test_gemini_without_key_raises():
    with pytest.raises(LLMProviderError, match="GEMINI_API_KEY"):
        get_llm_provider(provider="gemini", settings=_settings(gemini_api_key=None))


def test_groq_without_key_raises():
    with pytest.raises(LLMProviderError, match="GROQ_API_KEY"):
        get_llm_provider(provider="groq", settings=_settings(groq_api_key=None))


def test_llama_requires_no_key():
    """The local Llama provider should construct fine without any API key."""
    provider = get_llm_provider(provider="llama", settings=_settings())
    assert provider.name == "llama"
    assert provider.model  # non-empty default model tag


def test_openai_with_key_constructs():
    pytest.importorskip("openai")
    provider = get_llm_provider(provider="openai", settings=_settings(openai_api_key="sk-test"))
    assert provider.name == "openai"


def test_default_provider_used_when_omitted():
    provider = get_llm_provider(settings=_settings(default_provider="llama"))
    assert provider.name == "llama"
