"""
llm/factory.py
================

Single entry point for obtaining an ``BaseLLMProvider`` instance by name.

This is the only place in the codebase that knows how to map a provider
name -> concrete class -> required credentials. Everything downstream
(``CarbonAssistant``, the API, the CLI) depends only on ``BaseLLMProvider``.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..config import ProviderName, Settings, get_settings
from .base import BaseLLMProvider, LLMProviderError

logger = logging.getLogger(__name__)


def get_llm_provider(
    provider: Optional[ProviderName] = None,
    settings: Optional[Settings] = None,
) -> BaseLLMProvider:
    """Instantiate the requested LLM provider using application settings.

    Args:
        provider: Which backend to construct: "openai", "gemini", "groq", or
            "llama". If omitted, falls back to ``settings.default_provider``.
        settings: Optional pre-built ``Settings`` instance (useful for tests
            that need custom configuration). Defaults to the cached global
            settings from ``get_settings()``.

    Returns:
        BaseLLMProvider: A ready-to-use provider instance.

    Raises:
        LLMProviderError: If the selected provider is missing required
            credentials, or if ``provider`` is not a recognized name.

    Example:
        >>> provider = get_llm_provider("groq")
        >>> provider.generate("Say hello in one word.")
    """
    settings = settings or get_settings()
    selected = provider or settings.default_provider

    if selected == "openai":
        if not settings.openai_api_key:
            raise LLMProviderError(
                "OPENAI_API_KEY is not set. Export it or add it to your .env file."
            )
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )

    if selected == "gemini":
        if not settings.gemini_api_key:
            raise LLMProviderError(
                "GEMINI_API_KEY is not set. Export it or add it to your .env file."
            )
        from .gemini_provider import GeminiProvider

        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )

    if selected == "groq":
        if not settings.groq_api_key:
            raise LLMProviderError(
                "GROQ_API_KEY is not set. Export it or add it to your .env file."
            )
        from .groq_provider import GroqProvider

        return GroqProvider(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )

    if selected == "llama":
        from .llama_provider import LlamaProvider

        return LlamaProvider(
            base_url=settings.llama_api_base,
            model=settings.llama_model,
            timeout=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )

    raise LLMProviderError(
        f"Unknown provider {selected!r}. Expected one of: openai, gemini, groq, llama."
    )
