"""
emissions/models.py
====================

Typed data contracts shared across the calculator, the LLM extraction layer,
and the API. Using Pydantic models gives us input validation, JSON-schema
generation (for LLM function-calling / structured output), and clear
documentation of what "an activity" means in this domain.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

TransportMode = Literal[
    "car_petrol", "car_diesel", "car_electric", "car_hybrid",
    "bus", "train", "motorcycle", "flight_short_haul", "flight_long_haul",
]

DietType = Literal["meat_heavy", "average", "vegetarian", "vegan"]

EnergySource = Literal["grid_electricity", "natural_gas", "heating_oil", "lpg"]


class TransportActivity(BaseModel):
    """A single transportation activity for a given reporting period.

    Attributes:
        mode: The mode of transport used.
        distance_km: Distance traveled in kilometers over the reporting period.
        passengers: Number of passengers sharing the trip/vehicle (for
            per-person allocation on car/motorcycle trips). Defaults to 1.
    """

    mode: TransportMode
    distance_km: float = Field(gt=0, le=1_000_000, description="Distance in kilometers")
    passengers: int = Field(default=1, ge=1, le=100)


class EnergyActivity(BaseModel):
    """A single household/office energy-consumption activity.

    Attributes:
        source: The energy source/carrier consumed.
        amount_kwh: Energy consumed, expressed in kWh (equivalent) for the
            reporting period. Callers should convert other units (e.g. therms,
            liters of heating oil) to kWh-equivalent before submission; the
            calculator documents the conversion factors used per source.
        household_size: Number of people the consumption is shared across,
            used to compute a per-person share. Defaults to 1 (no sharing).
    """

    source: EnergySource
    amount_kwh: float = Field(gt=0, le=10_000_000)
    household_size: int = Field(default=1, ge=1, le=100)


class DietActivity(BaseModel):
    """Dietary footprint for the reporting period.

    Attributes:
        diet_type: Broad dietary category.
        days: Number of days the diet applies to. Defaults to 365 (one year).
    """

    diet_type: DietType
    days: int = Field(default=365, gt=0, le=3660)


class WasteActivity(BaseModel):
    """Waste-generation activity.

    Attributes:
        kg_landfill: Kilograms of waste sent to landfill (not recycled/composted).
    """

    kg_landfill: float = Field(ge=0, le=1_000_000)


class ActivityInput(BaseModel):
    """
    A complete set of activities describing one footprint-calculation request.

    All fields are optional lists so callers (human or LLM) can submit only
    the categories they have information about; missing categories are simply
    excluded from the total rather than causing an error.
    """

    transport: List[TransportActivity] = Field(default_factory=list)
    energy: List[EnergyActivity] = Field(default_factory=list)
    diet: Optional[DietActivity] = None
    waste: Optional[WasteActivity] = None

    @field_validator("transport", "energy")
    @classmethod
    def _dedupe_not_required(cls, v):  # noqa: D401 - simple passthrough validator
        """Activities are additive by design, so duplicates are allowed as-is."""
        return v


class EmissionBreakdown(BaseModel):
    """Per-category emissions, in kilograms of CO2-equivalent (kgCO2e).

    Attributes:
        category: Human-readable category label (e.g. "transport").
        kg_co2e: Emissions attributable to this category.
        details: Optional line-item breakdown (e.g. per activity) for
            transparency/auditability.
    """

    category: str
    kg_co2e: float
    details: List[str] = Field(default_factory=list)


class FootprintResult(BaseModel):
    """The final, structured result of a footprint calculation.

    Attributes:
        total_kg_co2e: Sum of all category emissions, in kgCO2e.
        breakdown: Per-category breakdown, ordered by descending contribution.
        equivalent_trees_to_offset: Rough number of mature trees required to
            offset the total footprint over one year (illustrative only).
    """

    total_kg_co2e: float
    breakdown: List[EmissionBreakdown]
    equivalent_trees_to_offset: float

    def as_percentage_map(self) -> Dict[str, float]:
        """Return each category's share of the total as a percentage.

        Returns:
            Dict[str, float]: Mapping of category name to percentage (0-100).
                Returns an empty dict if total emissions are zero.
        """
        if self.total_kg_co2e <= 0:
            return {}
        return {
            b.category: round(100 * b.kg_co2e / self.total_kg_co2e, 1)
            for b in self.breakdown
        }
