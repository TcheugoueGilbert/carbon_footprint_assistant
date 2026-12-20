"""
assistant.py
=============

``CarbonAssistant`` is the high-level orchestrator that turns a free-text
description of someone's lifestyle/activities into a full carbon-footprint
report with a plain-language explanation.

Pipeline (end to end):

    1. EXTRACT  - LLM reads free text, returns structured JSON matching
                  ``ActivityInput``'s schema (low temperature, JSON mode).
    2. VALIDATE - Pydantic parses/validates the JSON. Invalid or missing
                  data is caught here, before any arithmetic happens.
    3. CALCULATE - ``CarbonCalculator`` performs deterministic emissions
                  math. The LLM is never trusted to do arithmetic itself.
    4. EXPLAIN  - LLM turns the numeric ``FootprintResult`` into a
                  friendly, actionable explanation with reduction tips.

Steps 1 and 4 are the only steps that touch the network; steps 2-3 are pure,
fast, and fully testable offline.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from pydantic import ValidationError

from .config import ProviderName, Settings, get_settings
from .emissions.calculator import CarbonCalculator
from .emissions.models import ActivityInput, FootprintResult
from .llm.base import BaseLLMProvider, LLMProviderError
from .llm.factory import get_llm_provider

logger = logging.getLogger(__name__)


EXTRACTION_SYSTEM_PROMPT = """\
You are a data-extraction engine for a carbon footprint calculator. \
Read the user's description of their lifestyle and convert it into STRICT JSON \
matching exactly this schema (omit any category the user gave no information about):

{
  "transport": [
    {"mode": "car_petrol|car_diesel|car_electric|car_hybrid|bus|train|motorcycle|flight_short_haul|flight_long_haul",
     "distance_km": <number>, "passengers": <int, default 1>}
  ],
  "energy": [
    {"source": "grid_electricity|natural_gas|heating_oil|lpg",
     "amount_kwh": <number>, "household_size": <int, default 1>}
  ],
  "diet": {"diet_type": "meat_heavy|average|vegetarian|vegan", "days": <int, default 365>},
  "waste": {"kg_landfill": <number>}
}

Rules:
- Output ONLY valid JSON. No prose, no markdown fences, no commentary.
- Convert vague quantities to reasonable numeric estimates (e.g. "I drive a lot" -> a plausible annual km figure) rather than omitting the field, but never fabricate a category the user did not mention at all.
- Use "average" diet_type if the user describes a mixed/typical diet.
- If truly no information exists for a category, omit that key entirely (do not invent zeros).
"""

EXPLANATION_SYSTEM_PROMPT = """\
You are a friendly, knowledgeable sustainability advisor. Given a structured \
carbon footprint breakdown (already computed - do not recompute or alter any numbers), \
explain the results to a general audience in plain language:

- Summarize the total footprint and put it in context (e.g. vs. global average).
- Call out the single largest contributing category and why it likely dominates.
- Give 3-4 concrete, realistic, prioritized suggestions to reduce the footprint,
  focused on the highest-impact categories first.
- Keep it encouraging, not preachy. Use short paragraphs or a short bullet list.
- Do not invent numbers that were not provided to you.
"""


class CarbonAssistant:
    """End-to-end AI assistant for calculating and explaining carbon footprints.

    Example:
        >>> assistant = CarbonAssistant(provider="groq")
        >>> result = assistant.analyze(
        ...     "I drive about 12000 km a year in a petrol car, mostly alone, "
        ...     "and eat a pretty average diet."
        ... )
        >>> print(result.explanation)
    """

    def __init__(
        self,
        provider: Optional[ProviderName] = None,
        llm: Optional[BaseLLMProvider] = None,
        settings: Optional[Settings] = None,
        calculator: Optional[CarbonCalculator] = None,
    ) -> None:
        """Initialize the assistant.

        Args:
            provider: Name of the LLM backend to use ("openai", "gemini",
                "groq", "llama"). Ignored if ``llm`` is provided directly.
            llm: A pre-built ``BaseLLMProvider`` instance. Takes precedence
                over ``provider`` -- useful for dependency injection in tests.
            settings: Optional custom ``Settings``. Defaults to global settings.
            calculator: Optional custom ``CarbonCalculator``. Defaults to a
                fresh instance.
        """
        self._settings = settings or get_settings()
        self._llm = llm or get_llm_provider(provider=provider, settings=self._settings)
        self._calculator = calculator or CarbonCalculator()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_activities(self, user_text: str) -> ActivityInput:
        """Use the LLM to turn free text into structured ``ActivityInput``.

        Args:
            user_text: Free-form description of the user's activities/lifestyle.

        Returns:
            ActivityInput: Validated, structured activity data.

        Raises:
            LLMProviderError: If the LLM call itself fails.
            ValueError: If the LLM's output cannot be parsed/validated as
                a well-formed ``ActivityInput`` (message includes the raw
                output for debugging).
        """
        raw = self._llm.generate(
            prompt=user_text,
            system=EXTRACTION_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=600,
            json_mode=True,
        )
        cleaned = _strip_code_fences(raw)

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LLM did not return valid JSON. Raw output: {raw!r}"
            ) from exc

        try:
            return ActivityInput.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(
                f"LLM output did not match the expected schema: {exc}\nRaw: {payload}"
            ) from exc

    def calculate(self, activities: ActivityInput) -> FootprintResult:
        """Run the deterministic calculator on structured activity data.

        Args:
            activities: Validated activity data (from ``extract_activities``
                or supplied directly by a caller / UI form).

        Returns:
            FootprintResult: Total emissions and per-category breakdown.
        """
        return self._calculator.calculate(activities)

    def explain(self, result: FootprintResult) -> str:
        """Use the LLM to generate a plain-language explanation of a result.

        Args:
            result: A previously computed ``FootprintResult``.

        Returns:
            str: Human-readable explanation with reduction suggestions.

        Raises:
            LLMProviderError: If the LLM call fails.
        """
        prompt = (
            "Here is the computed carbon footprint result (kgCO2e):\n\n"
            f"{result.model_dump_json(indent=2)}"
        )
        return self._llm.generate(
            prompt=prompt,
            system=EXPLANATION_SYSTEM_PROMPT,
            temperature=0.5,
            max_tokens=500,
        )

    def analyze(self, user_text: str) -> "AssistantResponse":
        """Run the full pipeline: extract -> calculate -> explain.

        Args:
            user_text: Free-form description of the user's lifestyle/activities.

        Returns:
            AssistantResponse: Bundles the extracted input, the numeric
                result, and the natural-language explanation.
        """
        activities = self.extract_activities(user_text)
        result = self.calculate(activities)
        explanation = self.explain(result)
        return AssistantResponse(
            activities=activities, result=result, explanation=explanation
        )


class AssistantResponse:
    """Container bundling every artifact produced by ``CarbonAssistant.analyze``.

    Attributes:
        activities: The structured activities extracted from user input.
        result: The computed footprint result.
        explanation: The LLM-generated plain-language explanation.
    """

    def __init__(self, activities: ActivityInput, result: FootprintResult, explanation: str):
        self.activities = activities
        self.result = result
        self.explanation = explanation

    def to_dict(self) -> dict:
        """Serialize the full response to a plain dict (JSON-friendly).

        Returns:
            dict: Contains "activities", "result", and "explanation" keys.
        """
        return {
            "activities": self.activities.model_dump(),
            "result": self.result.model_dump(),
            "explanation": self.explanation,
        }


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` fences some LLMs add despite instructions.

    Args:
        text: Raw LLM output that may or may not be wrapped in markdown fences.

    Returns:
        str: The text with any surrounding code fences removed and whitespace trimmed.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned
