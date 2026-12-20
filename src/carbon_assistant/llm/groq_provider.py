"""
llm/groq_provider.py
======================

LLM provider backed by Groq's LPU-accelerated inference API.

Groq exposes an OpenAI-compatible chat completions endpoint, typically
serving very low-latency Llama / Mixtral / Gemma models. Requires the
``groq`` package (``pip install groq``) and a ``GROQ_API_KEY`` environment
variable.
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseLLMProvider, LLMProviderError
from .retry import with_retries

logger = logging.getLogger(__name__)


class GroqProvider(BaseLLMProvider):
    """LLM provider using Groq's chat completion endpoint."""

    name = "groq"

    def __init__(self, api_key: str, model: str, timeout: float = 30.0, max_retries: int = 2):
        """Initialize the Groq provider.

        Args:
            api_key: Groq API key.
            model: Model name hosted by Groq (e.g. "llama-3.3-70b-versatile").
            timeout: Per-request timeout in seconds.
            max_retries: Number of retry attempts on transient failure.

        Raises:
            LLMProviderError: If the ``groq`` package is not installed.
        """
        super().__init__(model=model)
        try:
            from groq import Groq  # local import: optional dependency
        except ImportError as exc:  # pragma: no cover
            raise LLMProviderError(
                "The 'groq' package is required for GroqProvider. "
                "Install it with: pip install groq"
            ) from exc

        self._client = Groq(api_key=api_key, timeout=timeout)
        self._max_retries = max_retries

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> str:
        """Generate a completion using Groq's chat completions API.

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
            logger.exception("Groq generation failed")
            raise LLMProviderError(f"Groq request failed: {exc}") from exc
