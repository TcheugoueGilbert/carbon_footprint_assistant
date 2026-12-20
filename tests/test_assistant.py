"""End-to-end pipeline tests using a scripted fake LLM (no network)."""

from __future__ import annotations

import json

import pytest

from carbon_assistant.assistant import CarbonAssistant, _strip_code_fences
from carbon_assistant.config import Settings
from carbon_assistant.llm.base import BaseLLMProvider


class ScriptedLLM(BaseLLMProvider):
    name = "scripted"

    def __init__(self, extraction: str, explanation: str = "Take the train more."):
        super().__init__(model="fake")
        self.extraction, self.explanation, self.calls = extraction, explanation, []

    def generate(self, prompt, system=None, temperature=0.3, max_tokens=800, json_mode=False):
        self.calls.append({"json_mode": json_mode, "prompt": prompt})
        return self.extraction if json_mode else self.explanation


def _assistant(extraction: str) -> tuple[CarbonAssistant, ScriptedLLM]:
    llm = ScriptedLLM(extraction)
    return CarbonAssistant(llm=llm, settings=Settings()), llm


def test_full_pipeline_numbers_come_from_calculator_not_llm():
    payload = {"transport": [{"mode": "car_petrol", "distance_km": 12000}],
               "diet": {"diet_type": "average"}}
    assistant, llm = _assistant(json.dumps(payload))
    resp = assistant.analyze("I drive 12000 km and eat normally")
    assert resp.result.total_kg_co2e == pytest.approx(0.192 * 12000 + 4.67 * 365, rel=1e-4)
    assert resp.explanation == "Take the train more."
    assert [c["json_mode"] for c in llm.calls] == [True, False]


def test_code_fenced_json_is_accepted():
    raw = "```json\n" + json.dumps({"waste": {"kg_landfill": 100}}) + "\n```"
    assistant, _ = _assistant(raw)
    assert assistant.analyze("100 kg of waste").result.total_kg_co2e == pytest.approx(58.0)


def test_invalid_json_raises_value_error():
    assistant, _ = _assistant("not json at all")
    with pytest.raises(ValueError, match="valid JSON"):
        assistant.analyze("hello")


def test_schema_violation_raises_value_error():
    assistant, _ = _assistant(json.dumps({"transport": [{"mode": "teleport", "distance_km": 5}]}))
    with pytest.raises(ValueError, match="schema"):
        assistant.analyze("hello")


def test_hallucinated_absurd_quantity_is_rejected():
    assistant, _ = _assistant(json.dumps({"transport": [{"mode": "bus", "distance_km": 9e12}]}))
    with pytest.raises(ValueError):
        assistant.analyze("hello")


def test_empty_extraction_raises_on_calculate():
    assistant, _ = _assistant("{}")
    with pytest.raises(ValueError, match="at least one activity"):
        assistant.analyze("nothing useful")


def test_strip_code_fences_noop_on_plain_text():
    assert _strip_code_fences("  {\"a\": 1} ") == '{"a": 1}'
