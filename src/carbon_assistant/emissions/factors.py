"""
emissions/factors.py
=====================

Reference emission factors used by ``CarbonCalculator``.

Values are approximate, widely-cited averages (order-of-magnitude consistent
with public sources such as DEFRA/BEIS UK conversion factors, US EPA's
Greenhouse Gas Equivalencies Calculator, and IPCC AR5/AR6 diet-lifecycle
studies). They are intended for **educational / illustrative** footprint
estimates, not for regulatory or financial carbon accounting.

If you need audit-grade figures, replace this module's constants with
factors sourced directly from your jurisdiction's official inventory
(e.g. DEFRA's annually-published GHG conversion factor tables) and cite the
source + publication year alongside each constant.

All factors are expressed in **kilograms of CO2-equivalent (kgCO2e)** per
the stated unit.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Transport: kgCO2e per passenger-kilometer
# ---------------------------------------------------------------------------
TRANSPORT_FACTORS_KG_PER_KM: dict[str, float] = {
    "car_petrol": 0.192,
    "car_diesel": 0.171,
    "car_electric": 0.053,   # grid-average; varies heavily by local grid mix
    "car_hybrid": 0.111,
    "bus": 0.105,
    "train": 0.041,
    "motorcycle": 0.113,
    "flight_short_haul": 0.255,  # < ~1500 km, includes radiative forcing uplift
    "flight_long_haul": 0.150,   # > ~1500 km, per km, lower per-km due to cruise efficiency
}

# ---------------------------------------------------------------------------
# Energy: kgCO2e per kWh (or kWh-equivalent) consumed
# ---------------------------------------------------------------------------
ENERGY_FACTORS_KG_PER_KWH: dict[str, float] = {
    "grid_electricity": 0.233,  # global blended average grid intensity
    "natural_gas": 0.184,
    "heating_oil": 0.267,
    "lpg": 0.214,
}

# ---------------------------------------------------------------------------
# Diet: kgCO2e per day, by broad dietary pattern
# (based on lifecycle food-emissions studies; higher meat/dairy -> higher factor)
# ---------------------------------------------------------------------------
DIET_FACTORS_KG_PER_DAY: dict[str, float] = {
    "meat_heavy": 7.19,
    "average": 4.67,
    "vegetarian": 3.81,
    "vegan": 2.89,
}

# ---------------------------------------------------------------------------
# Waste: kgCO2e per kg of landfill waste
# ---------------------------------------------------------------------------
WASTE_FACTOR_KG_PER_KG_LANDFILL: float = 0.58

# ---------------------------------------------------------------------------
# Offsetting reference: kg of CO2 absorbed by one mature tree per year
# ---------------------------------------------------------------------------
KG_CO2_ABSORBED_PER_TREE_PER_YEAR: float = 21.0

# ---------------------------------------------------------------------------
# Global context, used by the assistant to explain results in relative terms
# ---------------------------------------------------------------------------
GLOBAL_AVERAGE_ANNUAL_FOOTPRINT_KG: float = 4_700.0
PARIS_AGREEMENT_2030_TARGET_KG: float = 2_300.0
