"""Unit tests for CarbonCalculator. Pure logic - no network, no mocking needed."""

from __future__ import annotations

import pytest

from carbon_assistant.emissions.calculator import CarbonCalculator
from carbon_assistant.emissions.models import (
    ActivityInput,
    DietActivity,
    EnergyActivity,
    TransportActivity,
    WasteActivity,
)


@pytest.fixture
def calculator() -> CarbonCalculator:
    return CarbonCalculator()


def test_raises_on_empty_input(calculator: CarbonCalculator):
    with pytest.raises(ValueError):
        calculator.calculate(ActivityInput())


def test_transport_only(calculator: CarbonCalculator):
    activities = ActivityInput(
        transport=[TransportActivity(mode="car_petrol", distance_km=1000, passengers=1)]
    )
    result = calculator.calculate(activities)
    assert result.total_kg_co2e == pytest.approx(192.0, rel=1e-3)
    assert result.breakdown[0].category == "transport"


def test_transport_splits_by_passengers(calculator: CarbonCalculator):
    solo = ActivityInput(
        transport=[TransportActivity(mode="car_petrol", distance_km=100, passengers=1)]
    )
    shared = ActivityInput(
        transport=[TransportActivity(mode="car_petrol", distance_km=100, passengers=4)]
    )
    solo_result = calculator.calculate(solo)
    shared_result = calculator.calculate(shared)
    assert shared_result.total_kg_co2e == pytest.approx(solo_result.total_kg_co2e / 4, rel=1e-3)


def test_energy_splits_by_household_size(calculator: CarbonCalculator):
    activities = ActivityInput(
        energy=[EnergyActivity(source="grid_electricity", amount_kwh=1000, household_size=2)]
    )
    result = calculator.calculate(activities)
    assert result.total_kg_co2e == pytest.approx(0.233 * 1000 / 2, rel=1e-3)


def test_diet_scales_with_days(calculator: CarbonCalculator):
    activities = ActivityInput(diet=DietActivity(diet_type="vegan", days=30))
    result = calculator.calculate(activities)
    assert result.total_kg_co2e == pytest.approx(2.89 * 30, rel=1e-3)


def test_waste_uses_landfill_factor(calculator: CarbonCalculator):
    activities = ActivityInput(waste=WasteActivity(kg_landfill=50))
    result = calculator.calculate(activities)
    assert result.total_kg_co2e == pytest.approx(0.58 * 50, rel=1e-3)


def test_multi_category_totals_and_breakdown_sorted(calculator: CarbonCalculator):
    activities = ActivityInput(
        transport=[TransportActivity(mode="flight_long_haul", distance_km=10000, passengers=1)],
        diet=DietActivity(diet_type="average", days=365),
        waste=WasteActivity(kg_landfill=10),
    )
    result = calculator.calculate(activities)

    # Transport (10000km * 0.15 = 1500) should dominate over diet (~1704.55) or not -
    # just assert breakdown is sorted descending and totals add up.
    kg_values = [b.kg_co2e for b in result.breakdown]
    assert kg_values == sorted(kg_values, reverse=True)
    assert result.total_kg_co2e == pytest.approx(sum(kg_values), rel=1e-6)


def test_equivalent_trees_is_positive(calculator: CarbonCalculator):
    activities = ActivityInput(waste=WasteActivity(kg_landfill=100))
    result = calculator.calculate(activities)
    assert result.equivalent_trees_to_offset > 0


def test_as_percentage_map_sums_to_roughly_100(calculator: CarbonCalculator):
    activities = ActivityInput(
        transport=[TransportActivity(mode="bus", distance_km=500)],
        energy=[EnergyActivity(source="natural_gas", amount_kwh=200)],
    )
    result = calculator.calculate(activities)
    pct_map = result.as_percentage_map()
    assert sum(pct_map.values()) == pytest.approx(100.0, abs=0.5)


def test_invalid_transport_mode_rejected():
    with pytest.raises(Exception):
        TransportActivity(mode="teleporter", distance_km=10)  # type: ignore[arg-type]


def test_negative_distance_rejected():
    with pytest.raises(Exception):
        TransportActivity(mode="bus", distance_km=-5)
