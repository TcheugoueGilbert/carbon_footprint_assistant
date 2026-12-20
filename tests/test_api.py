"""
Tests for the FastAPI application.

The `/calculate` endpoint is pure and tested directly. The `/assistant/*`
endpoints depend on an LLM provider, so we monkeypatch `CarbonAssistant`
to avoid any real network calls while still exercising the HTTP layer,
request/response validation, and error handling.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import carbon_assistant.api as api_module
from carbon_assistant.emissions.models import (
    ActivityInput,
    EmissionBreakdown,
    FootprintResult,
    TransportActivity,
)
from carbon_assistant.assistant import AssistantResponse
from carbon_assistant.llm.base import LLMProviderError

client = TestClient(api_module.app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_providers():
    resp = client.get("/providers")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["available"]) == {"openai", "gemini", "groq", "llama"}


def test_calculate_endpoint_happy_path():
    payload = {
        "transport": [{"mode": "bus", "distance_km": 100, "passengers": 1}],
    }
    resp = client.post("/calculate", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_kg_co2e"] == pytest.approx(10.5, rel=1e-2)


def test_calculate_endpoint_empty_input_returns_400():
    resp = client.post("/calculate", json={})
    assert resp.status_code == 400


def test_calculate_endpoint_invalid_mode_returns_422():
    resp = client.post(
        "/calculate",
        json={"transport": [{"mode": "spaceship", "distance_km": 10}]},
    )
    assert resp.status_code == 422


def _fake_result() -> FootprintResult:
    return FootprintResult(
        total_kg_co2e=192.0,
        breakdown=[EmissionBreakdown(category="transport", kg_co2e=192.0, details=["..."])],
        equivalent_trees_to_offset=9.1,
    )


class FakeAssistant:
    """Stand-in assistant: no LLM, no network, no API key."""

    def __init__(self, analyze=None, explain=None):
        self._analyze, self._explain = analyze, explain

    def analyze(self, text):
        return self._analyze(text)

    def explain(self, result):
        return self._explain(result)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    api_module.app.dependency_overrides.clear()


def _use(fake):
    api_module.app.dependency_overrides[api_module.get_assistant] = lambda provider=None: fake


def test_assistant_analyze_success():
    def fake_analyze(text):
        activities = ActivityInput(transport=[TransportActivity(mode="car_petrol", distance_km=1000)])
        return AssistantResponse(activities=activities, result=_fake_result(),
                                 explanation="Your biggest lever is transport.")

    _use(FakeAssistant(analyze=fake_analyze))
    resp = client.post("/assistant/analyze", json={"text": "I drive 1000km in a petrol car."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["result"]["total_kg_co2e"] == 192.0
    assert "transport" in body["explanation"]


def test_assistant_analyze_llm_failure_returns_502():
    def boom(text):
        raise LLMProviderError("provider unreachable")

    _use(FakeAssistant(analyze=boom))
    assert client.post("/assistant/analyze", json={"text": "anything"}).status_code == 502


def test_assistant_analyze_missing_credentials_returns_502():
    def no_key(provider=None):
        raise LLMProviderError("GROQ_API_KEY is not set")

    api_module.app.dependency_overrides[api_module.get_assistant] = no_key
    assert client.post("/assistant/analyze", json={"text": "x"}).status_code == 502


def test_assistant_analyze_bad_extraction_returns_422():
    def bad(text):
        raise ValueError("LLM did not return valid JSON")

    _use(FakeAssistant(analyze=bad))
    assert client.post("/assistant/analyze", json={"text": "gibberish"}).status_code == 422


def test_assistant_analyze_rejects_oversized_text():
    too_long = "a" * (api_module.settings.max_input_chars + 1)
    assert client.post("/assistant/analyze", json={"text": too_long}).status_code == 422


def test_assistant_explain_success():
    _use(FakeAssistant(explain=lambda result: "Nice and low footprint!"))
    resp = client.post("/assistant/explain", json={"result": _fake_result().model_dump()})
    assert resp.status_code == 200
    assert resp.json() == {"explanation": "Nice and low footprint!"}


def test_dashboard_served():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Carbon Footprint Assistant" in resp.text


def test_factors_endpoint_exposes_reference_data():
    body = client.get("/factors").json()
    assert body["transport_kg_per_km"]["train"] == 0.041
    assert body["paris_2030_target_kg"] == 2300.0
