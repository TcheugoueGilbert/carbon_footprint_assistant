"""
emissions/calculator.py
========================

Deterministic, dependency-free carbon footprint calculator.

This module intentionally contains **no LLM calls**. Keeping the arithmetic
separate from the AI layer means:

1. Results are reproducible and auditable (same input -> same output, always).
2. The calculator can be unit-tested exhaustively without mocking network calls.
3. The LLM's role is strictly limited to *extraction* (turning free text into
   structured ``ActivityInput``) and *explanation* (turning numbers into
   plain-language insight) -- it never invents the numbers themselves.
"""

from __future__ import annotations

import logging
from typing import List

from .factors import (
    DIET_FACTORS_KG_PER_DAY,
    ENERGY_FACTORS_KG_PER_KWH,
    KG_CO2_ABSORBED_PER_TREE_PER_YEAR,
    TRANSPORT_FACTORS_KG_PER_KM,
    WASTE_FACTOR_KG_PER_KG_LANDFILL,
)
from .models import ActivityInput, EmissionBreakdown, FootprintResult

logger = logging.getLogger(__name__)


class CarbonCalculator:
    """Computes carbon footprints from structured activity data.

    The calculator is stateless and thread-safe; a single instance can be
    reused (or instantiated fresh) per request with no side effects.
    """

    def calculate(self, activities: ActivityInput) -> FootprintResult:
        """Calculate a full footprint from a structured ``ActivityInput``.

        Args:
            activities: The set of transport/energy/diet/waste activities to
                include in the calculation.

        Returns:
            FootprintResult: Total emissions plus an itemized, auditable
                per-category breakdown, sorted by descending contribution.

        Raises:
            ValueError: If ``activities`` contains no data in any category.
        """
        if not any(
            [activities.transport, activities.energy, activities.diet, activities.waste]
        ):
            raise ValueError(
                "ActivityInput must contain at least one activity "
                "(transport, energy, diet, or waste)."
            )

        breakdown: List[EmissionBreakdown] = []

        if activities.transport:
            breakdown.append(self._calculate_transport(activities))
        if activities.energy:
            breakdown.append(self._calculate_energy(activities))
        if activities.diet:
            breakdown.append(self._calculate_diet(activities))
        if activities.waste:
            breakdown.append(self._calculate_waste(activities))

        breakdown.sort(key=lambda b: b.kg_co2e, reverse=True)
        total = round(sum(b.kg_co2e for b in breakdown), 2)
        trees = round(total / KG_CO2_ABSORBED_PER_TREE_PER_YEAR, 1)

        logger.info("Calculated footprint: total=%.2f kgCO2e across %d categories",
                     total, len(breakdown))

        return FootprintResult(
            total_kg_co2e=total,
            breakdown=breakdown,
            equivalent_trees_to_offset=trees,
        )

    # ------------------------------------------------------------------
    # Per-category calculators
    # ------------------------------------------------------------------

    def _calculate_transport(self, activities: ActivityInput) -> EmissionBreakdown:
        """Sum emissions across all transport activities.

        Emissions are allocated per passenger by dividing total trip
        emissions by the number of passengers sharing the vehicle.
        """
        total = 0.0
        details: List[str] = []
        for a in activities.transport:
            factor = TRANSPORT_FACTORS_KG_PER_KM[a.mode]
            kg = (factor * a.distance_km) / a.passengers
            total += kg
            details.append(
                f"{a.mode}: {a.distance_km} km / {a.passengers} passenger(s) "
                f"-> {kg:.2f} kgCO2e"
            )
        return EmissionBreakdown(category="transport", kg_co2e=round(total, 2), details=details)

    def _calculate_energy(self, activities: ActivityInput) -> EmissionBreakdown:
        """Sum emissions across all energy activities, allocated per household member."""
        total = 0.0
        details: List[str] = []
        for a in activities.energy:
            factor = ENERGY_FACTORS_KG_PER_KWH[a.source]
            kg = (factor * a.amount_kwh) / a.household_size
            total += kg
            details.append(
                f"{a.source}: {a.amount_kwh} kWh / {a.household_size} occupant(s) "
                f"-> {kg:.2f} kgCO2e"
            )
        return EmissionBreakdown(category="energy", kg_co2e=round(total, 2), details=details)

    def _calculate_diet(self, activities: ActivityInput) -> EmissionBreakdown:
        """Compute diet-related emissions for the configured number of days."""
        diet = activities.diet
        factor = DIET_FACTORS_KG_PER_DAY[diet.diet_type]
        kg = round(factor * diet.days, 2)
        details = [f"{diet.diet_type} diet: {diet.days} day(s) -> {kg:.2f} kgCO2e"]
        return EmissionBreakdown(category="diet", kg_co2e=kg, details=details)

    def _calculate_waste(self, activities: ActivityInput) -> EmissionBreakdown:
        """Compute landfill-waste emissions."""
        waste = activities.waste
        kg = round(WASTE_FACTOR_KG_PER_KG_LANDFILL * waste.kg_landfill, 2)
        details = [f"{waste.kg_landfill} kg landfill waste -> {kg:.2f} kgCO2e"]
        return EmissionBreakdown(category="waste", kg_co2e=kg, details=details)
