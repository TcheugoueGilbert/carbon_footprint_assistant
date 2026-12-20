"""
llm/base.py
============

Provider-agnostic interface that every LLM backend implements.

Keeping this interface small (one method) is deliberate: the assistant layer
only ever needs "given a system prompt and a user prompt, give me text back".
Provider-specific concerns (auth, SDK quirks, retries, streaming) are fully
encapsulated behind this boundary so that swapping OpenAI for Gemini, Groq,
or a local Llama model requires zero changes to ``assistant.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider fails to produce a response.

    Wraps the underlying SDK/HTTP exception so callers can handle all
    provider failures uniformly, regardless of backend.
    """


class BaseLLMProvider(ABC):
    """Abstract interface implemented by every concrete LLM backend.

    Attributes:
        name: Short identifier for the provider (e.g. "openai", "groq").
        model: The specific model name/tag this instance targets.
    """

    name: str = "base"

    def __init__(self, model: str) -> None:
        """Initialize the provider.

        Args:
            model: The model name/tag to use for all completions.
        """
        self.model = model

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> str:
        """Generate a completion for the given prompt.

        Args:
            prompt: The user-facing prompt / question.
            system: Optional system instruction steering the model's behavior.
            temperature: Sampling temperature; lower is more deterministic.
                Extraction calls should use a low value (e.g. 0.0-0.2).
            max_tokens: Maximum number of tokens to generate.
            json_mode: If True, instruct/configure the backend to return
                strictly valid JSON (used for structured activity extraction).

        Returns:
            str: The raw text of the model's response.

        Raises:
            LLMProviderError: If the underlying API call fails after retries.
        """
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"<{self.__class__.__name__} model={self.model!r}>"
