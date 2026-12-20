"""
api.py
=======

Production HTTP API for the carbon footprint assistant, built with FastAPI.

Run locally with:

    uvicorn carbon_assistant.api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /                       - interactive web dashboard
    GET  /factors                - emission factors + global benchmarks (reference data)
    GET  /health                 - liveness/readiness probe
    GET  /providers              - list supported LLM providers
    POST /calculate              - deterministic calculation from structured input (no LLM)
    POST /assistant/analyze      - full pipeline from free text (extract -> calculate -> explain)
    POST /assistant/explain      - explain a pre-computed FootprintResult
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .assistant import CarbonAssistant
from .config import ProviderName, get_settings
from .emissions import factors as F
from .emissions.calculator import CarbonCalculator
from .emissions.models import ActivityInput, FootprintResult
from .llm.base import LLMProviderError

logger = logging.getLogger(__name__)

settings = get_settings()
logging.basicConfig(level=settings.log_level)

app = FastAPI(
    title="Carbon Footprint Assistant API",
    description=(
        "AI assistant for calculating and explaining carbon footprints, "
        "with pluggable OpenAI / Gemini / Groq / local-Llama backends."
    ),
    version="1.0.0",
)

# CORS origins come from CORS_ORIGINS (default "*" for local/demo use);
# set explicit origins before deploying publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

_calculator = CarbonCalculator()
_DASHBOARD_PATH = Path(__file__).parent / "web" / "dashboard.html"


def get_assistant(provider: Optional[ProviderName] = None) -> CarbonAssistant:
    """FastAPI dependency building a ``CarbonAssistant`` for a request.

    Exposed as a dependency so tests (and alternative deployments) can swap
    it via ``app.dependency_overrides`` without any network access or keys.

    Args:
        provider: Optional provider override for this request.

    Returns:
        CarbonAssistant: A ready-to-use assistant.

    Raises:
        LLMProviderError: If the provider is unknown or lacks credentials.
    """
    return CarbonAssistant(provider=provider)


class AnalyzeRequest(BaseModel):
    """Request body for the free-text analysis endpoint."""

    text: str = Field(
        ..., min_length=1, max_length=settings.max_input_chars,
        description="Free-text description of activities.",
    )
    provider: Optional[ProviderName] = Field(
        default=None, description="Override the default LLM provider for this request."
    )


class AnalyzeResponse(BaseModel):
    """Response body returned by the full analysis pipeline."""

    activities: ActivityInput
    result: FootprintResult
    explanation: str


class ExplainRequest(BaseModel):
    """Request body for explaining an already-computed result."""

    result: FootprintResult
    provider: Optional[ProviderName] = None


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> HTMLResponse:
    """Serve the self-contained interactive dashboard (no external assets)."""
    return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))


@app.get("/factors", tags=["reference"])
def factors() -> dict:
    """Return every emission factor and benchmark used by the calculator.

    Returns:
        dict: Factors per category plus global benchmark constants, so UIs
            and auditors can display the exact values behind every result.
    """
    return {
        "transport_kg_per_km": F.TRANSPORT_FACTORS_KG_PER_KM,
        "energy_kg_per_kwh": F.ENERGY_FACTORS_KG_PER_KWH,
        "diet_kg_per_day": F.DIET_FACTORS_KG_PER_DAY,
        "waste_kg_per_kg_landfill": F.WASTE_FACTOR_KG_PER_KG_LANDFILL,
        "kg_co2_absorbed_per_tree_per_year": F.KG_CO2_ABSORBED_PER_TREE_PER_YEAR,
        "global_average_annual_footprint_kg": F.GLOBAL_AVERAGE_ANNUAL_FOOTPRINT_KG,
        "paris_2030_target_kg": F.PARIS_AGREEMENT_2030_TARGET_KG,
    }


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness/readiness probe.

    Returns:
        dict: Simple status payload for load balancers / orchestrators.
    """
    return {"status": "ok"}


@app.get("/providers", tags=["ops"])
def list_providers() -> dict:
    """List supported LLM providers and the currently configured default.

    Returns:
        dict: Available provider names and the default provider from settings.
    """
    return {
        "available": ["openai", "gemini", "groq", "llama"],
        "default": settings.default_provider,
    }


def _resolve_assistant(provider: Optional[ProviderName]) -> CarbonAssistant:
    """Build the assistant through the (overridable) ``get_assistant`` dependency."""
    factory = app.dependency_overrides.get(get_assistant, get_assistant)
    return factory(provider)


@app.post("/calculate", response_model=FootprintResult, tags=["calculation"])
def calculate(activities: ActivityInput) -> FootprintResult:
    """Compute a carbon footprint from structured activity data.

    This endpoint performs **no LLM call** -- it is pure, deterministic
    arithmetic, suitable for use by a UI form that collects structured
    input directly (e.g. sliders/dropdowns) rather than free text.

    Args:
        activities: Structured activity data.

    Returns:
        FootprintResult: Total emissions and per-category breakdown.

    Raises:
        HTTPException: 400 if no activities were provided.
    """
    try:
        return _calculator.calculate(activities)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/assistant/analyze", response_model=AnalyzeResponse, tags=["assistant"])
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Run the full AI pipeline on free text: extract, calculate, explain.

    Args:
        request: Contains the free-text description and an optional
            provider override.

    Returns:
        AnalyzeResponse: Extracted activities, computed result, and a
            plain-language explanation.

    Raises:
        HTTPException: 502 if the LLM provider fails; 422 if the LLM's
            output cannot be parsed into valid structured activity data.
    """
    try:
        assistant = _resolve_assistant(request.provider)
        response = assistant.analyze(request.text)
        return AnalyzeResponse(
            activities=response.activities,
            result=response.result,
            explanation=response.explanation,
        )
    except LLMProviderError as exc:
        logger.error("LLM provider error during /assistant/analyze: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Extraction/validation error during /assistant/analyze: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/assistant/explain", tags=["assistant"])
def explain(request: ExplainRequest) -> dict:
    """Generate a plain-language explanation for an already-computed result.

    Useful when the structured input/result was produced by the ``/calculate``
    endpoint (no LLM involved) and the caller now wants a narrative summary.

    Args:
        request: Contains the pre-computed ``FootprintResult`` and an
            optional provider override.

    Returns:
        dict: ``{"explanation": <str>}``.

    Raises:
        HTTPException: 502 if the LLM provider fails.
    """
    try:
        assistant = _resolve_assistant(request.provider)
        explanation = assistant.explain(request.result)
        return {"explanation": explanation}
    except LLMProviderError as exc:
        logger.error("LLM provider error during /assistant/explain: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
