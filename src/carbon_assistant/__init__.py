"""
carbon_assistant
================

An AI-powered assistant for calculating and explaining personal / organizational
carbon footprints, with pluggable support for multiple LLM providers
(OpenAI, Google Gemini, Groq, and local Llama models via Ollama).

Public API
----------
- ``CarbonCalculator``   : deterministic, auditable emissions math (no LLM required)
- ``CarbonAssistant``    : LLM-orchestrated pipeline (extract -> calculate -> explain)
- ``get_llm_provider``   : factory for LLM backends
- ``Settings``           : environment-driven configuration

See README.md for usage examples and deployment instructions.
"""

from .config import Settings, get_settings
from .emissions.calculator import CarbonCalculator
from .emissions.models import (
    ActivityInput,
    EmissionBreakdown,
    FootprintResult,
)
from .llm.factory import get_llm_provider
from .assistant import CarbonAssistant

__all__ = [
    "Settings",
    "get_settings",
    "CarbonCalculator",
    "ActivityInput",
    "EmissionBreakdown",
    "FootprintResult",
    "get_llm_provider",
    "CarbonAssistant",
]

__version__ = "1.0.0"
