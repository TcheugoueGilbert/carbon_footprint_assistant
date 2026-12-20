"""
config.py
=========

Centralized, environment-driven configuration for the carbon assistant.

All secrets and provider selection are read from environment variables (or a
local ``.env`` file loaded via ``python-dotenv``). This keeps credentials out
of source control and lets the same code run unmodified across local, CI,
and production environments (12-factor style).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["openai", "gemini", "groq", "llama"]


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / ``.env``.

    Attributes:
        default_provider: Which LLM backend to use when the caller doesn't
            explicitly choose one.
        openai_api_key: API key for OpenAI. Required only if provider="openai".
        openai_model: Chat model name to use for OpenAI.
        gemini_api_key: API key for Google Gemini. Required only if provider="gemini".
        gemini_model: Model name to use for Gemini.
        groq_api_key: API key for Groq. Required only if provider="groq".
        groq_model: Model name to use for Groq (Groq hosts fast Llama/Mixtral models).
        llama_api_base: Base URL of an OpenAI/Ollama-compatible endpoint serving a
            local or self-hosted Llama model (e.g. ``http://localhost:11434``).
        llama_model: Model name/tag as registered on the Llama server (e.g. "llama3.1").
        request_timeout_seconds: HTTP timeout applied to every LLM call.
        max_retries: Number of retry attempts on transient LLM failures.
        log_level: Python logging level name.
        cors_origins: Comma-separated CORS allow-list for the REST API.
        max_input_chars: Upper bound on free-text input length.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    default_provider: ProviderName = Field(default="groq")

    # --- OpenAI ---
    openai_api_key: Optional[str] = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    # --- Gemini ---
    gemini_api_key: Optional[str] = Field(default=None)
    gemini_model: str = Field(default="gemini-1.5-flash")

    # --- Groq ---
    groq_api_key: Optional[str] = Field(default=None)
    groq_model: str = Field(default="llama-3.3-70b-versatile")

    # --- Local / self-hosted Llama (Ollama-compatible) ---
    llama_api_base: str = Field(default="http://localhost:11434")
    llama_model: str = Field(default="llama3.1")

    # --- Cross-cutting ---
    request_timeout_seconds: float = Field(default=30.0)
    max_retries: int = Field(default=2)
    log_level: str = Field(default="INFO")

    # --- API hardening ---
    cors_origins: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins ('*' = any).",
    )
    max_input_chars: int = Field(
        default=4000, description="Maximum length of free text accepted by /assistant/analyze."
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return ``cors_origins`` parsed into a clean list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()] or ["*"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached, process-wide ``Settings`` instance.

    Using ``lru_cache`` ensures the ``.env`` file and environment are parsed
    only once per process, while still allowing tests to override behaviour
    by calling ``get_settings.cache_clear()`` after monkeypatching env vars.

    Returns:
        Settings: The resolved application settings.
    """
    return Settings()
