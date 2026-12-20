"""Tests for the retry helper and the CLI."""

from __future__ import annotations

import pytest

import carbon_assistant.cli as cli
from carbon_assistant.assistant import AssistantResponse
from carbon_assistant.emissions.models import ActivityInput, EmissionBreakdown, FootprintResult
from carbon_assistant.llm.base import LLMProviderError
from carbon_assistant.llm.retry import with_retries


def test_retry_succeeds_after_transient_failures(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    state = {"n": 0}

    @with_retries(max_retries=2, base_delay_seconds=0.01)
    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("transient")
        return "ok"

    assert flaky() == "ok" and state["n"] == 3


def test_retry_reraises_after_exhaustion(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)

    @with_retries(max_retries=1)
    def always():
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        always()


class _FakeAssistant:
    def __init__(self, provider=None):
        pass

    def analyze(self, text):
        res = FootprintResult(total_kg_co2e=100.0, equivalent_trees_to_offset=4.8,
                              breakdown=[EmissionBreakdown(category="diet", kg_co2e=100.0)])
        return AssistantResponse(ActivityInput(), res, "Eat more plants.")


def test_cli_happy_path(monkeypatch, capsys):
    monkeypatch.setattr(cli, "CarbonAssistant", _FakeAssistant)
    assert cli.main(["--provider", "llama", "--text", "hi"]) == 0
    out = capsys.readouterr().out
    assert "TOTAL FOOTPRINT: 100.00" in out and "Eat more plants." in out


def test_cli_provider_error_returns_1(monkeypatch, capsys):
    class Boom(_FakeAssistant):
        def analyze(self, text):
            raise LLMProviderError("no key")

    monkeypatch.setattr(cli, "CarbonAssistant", Boom)
    assert cli.main(["--text", "hi"]) == 1
    assert "no key" in capsys.readouterr().err
