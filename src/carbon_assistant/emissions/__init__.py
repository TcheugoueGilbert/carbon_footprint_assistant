"""Deterministic carbon-footprint calculation engine and data models."""

from .calculator import CarbonCalculator
from .models import ActivityInput, EmissionBreakdown, FootprintResult

__all__ = ["CarbonCalculator", "ActivityInput", "EmissionBreakdown", "FootprintResult"]
