"""
llm/openai_provider.py
========================

LLM provider backed by OpenAI's Chat Completions API.

Requires the ``openai`` package (``pip install openai``) and an
``OPENAI_API_KEY`` environment variable.
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseLLMProvider, LLMProviderError
from .retry import with_retries

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """LLM provider using OpenAI's chat completion endpoint."""

    name = "openai"

    def __init__(self, api_key: str, model: str, timeout: float = 30.0, max_retries: int = 2):
        """Initialize the OpenAI provider.

        Args:
            api_key: OpenAI API key.
            model: Chat model name (e.g. "gpt-4o-mini").
            timeout: Per-request timeout in seconds.
            max_retries: Number of retry attempts on transient failure.

        Raises:
            LLMProviderError: If the ``openai`` package is not installed.
        """
        super().__init__(model=model)
        try:
            from openai import OpenAI  # local import: optional dependency
        except ImportError as exc:  # pragma: no cover
            raise LLMProviderError(
                "The 'openai' package is required for OpenAIProvider. "
                "Install it with: pip install openai"
            ) from exc

        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._max_retries = max_retries

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> str:
        """Generate a completion using OpenAI's chat completions API.

        See ``BaseLLMProvider.generate`` for full argument documentation.
        """

        @with_retries(max_retries=self._max_retries)
        def _call() -> str:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            kwargs = {}
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            return response.choices[0].message.content or ""

        try:
            return _call()
        except Exception as exc:  # noqa: BLE001
            logger.exception("OpenAI generation failed")
            raise LLMProviderError(f"OpenAI request failed: {exc}") from exc
