"""
llm/gemini_provider.py
=========================

LLM provider backed by Google's Gemini API.

Requires the ``google-generativeai`` package
(``pip install google-generativeai``) and a ``GEMINI_API_KEY`` environment
variable.
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseLLMProvider, LLMProviderError
from .retry import with_retries

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    """LLM provider using Google's Gemini generative model API."""

    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout: float = 30.0, max_retries: int = 2):
        """Initialize the Gemini provider.

        Args:
            api_key: Google Gemini API key.
            model: Model name (e.g. "gemini-1.5-flash").
            timeout: Per-request timeout in seconds (best-effort; enforced by SDK).
            max_retries: Number of retry attempts on transient failure.

        Raises:
            LLMProviderError: If the ``google-generativeai`` package is not installed.
        """
        super().__init__(model=model)
        try:
            import google.generativeai as genai  # local import: optional dependency
        except ImportError as exc:  # pragma: no cover
            raise LLMProviderError(
                "The 'google-generativeai' package is required for GeminiProvider. "
                "Install it with: pip install google-generativeai"
            ) from exc

        genai.configure(api_key=api_key)
        self._genai = genai
        self._timeout = timeout
        self._max_retries = max_retries

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> str:
        """Generate a completion using the Gemini API.

        See ``BaseLLMProvider.generate`` for full argument documentation.
        """

        @with_retries(max_retries=self._max_retries)
        def _call() -> str:
            generation_config = {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }
            if json_mode:
                generation_config["response_mime_type"] = "application/json"

            model = self._genai.GenerativeModel(
                model_name=self.model,
                system_instruction=system,
                generation_config=generation_config,
            )
            response = model.generate_content(
                prompt,
                request_options={"timeout": self._timeout},
            )
            return response.text or ""

        try:
            return _call()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Gemini generation failed")
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc
