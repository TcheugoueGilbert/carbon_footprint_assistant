"""
llm/llama_provider.py
========================

LLM provider for a self-hosted / local Llama model, served through an
Ollama-compatible HTTP API (the same interface exposed by ``ollama serve``,
and by many self-hosted llama.cpp front ends).

This provider exists so the assistant can run **fully offline / on-prem**
when data residency or cost requirements rule out a hosted API. No API key
is required; only a reachable ``base_url``.

Requires the ``requests`` package (``pip install requests``) and a running
Ollama-compatible server (default: ``http://localhost:11434``), e.g.:

    ollama pull llama3.1
    ollama serve
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseLLMProvider, LLMProviderError
from .retry import with_retries

logger = logging.getLogger(__name__)


class LlamaProvider(BaseLLMProvider):
    """LLM provider for a local/self-hosted Llama model via Ollama's HTTP API."""

    name = "llama"

    def __init__(self, base_url: str, model: str, timeout: float = 60.0, max_retries: int = 2):
        """Initialize the Llama provider.

        Args:
            base_url: Base URL of the Ollama-compatible server, e.g.
                "http://localhost:11434".
            model: Model tag as registered on the server (e.g. "llama3.1").
            timeout: Per-request timeout in seconds. Local inference can be
                slower than hosted APIs, so this defaults higher than other
                providers.
            max_retries: Number of retry attempts on transient failure.

        Raises:
            LLMProviderError: If the ``requests`` package is not installed.
        """
        super().__init__(model=model)
        try:
            import requests  # local import: optional dependency
        except ImportError as exc:  # pragma: no cover
            raise LLMProviderError(
                "The 'requests' package is required for LlamaProvider. "
                "Install it with: pip install requests"
            ) from exc

        self._requests = requests
        self._base_url = base_url.rstrip("/")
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
        """Generate a completion via the Ollama ``/api/chat`` endpoint.

        See ``BaseLLMProvider.generate`` for full argument documentation.
        """

        @with_retries(max_retries=self._max_retries)
        def _call() -> str:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            }
            if json_mode:
                payload["format"] = "json"

            resp = self._requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")

        try:
            return _call()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Local Llama generation failed")
            raise LLMProviderError(
                f"Llama request failed (is the server running at {self._base_url}?): {exc}"
            ) from exc
