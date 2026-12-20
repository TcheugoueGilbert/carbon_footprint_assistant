"""Generate all report figures from the real calculator (no hard-coded results)."""
from __future__ import annotations
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from carbon_assistant import ActivityInput, CarbonCalculator
from carbon_assistant.emissions import factors as F
from carbon_assistant.emissions.models import (DietActivity, EnergyActivity,
                                               TransportActivity, WasteActivity)

OUT = pathlib.Path(__file__).parent / "figures"; OUT.mkdir(exist_ok=True)
GREEN, AMBER, RUST, BLUE, GREY = "#2e7d4f", "#e0a526", "#c2562f", "#5b7fa6", "#8a948d"
COL = {"transport": GREEN, "energy": AMBER, "diet": RUST, "waste": BLUE}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
calc = CarbonCalculator()

SCENARIOS = {
    "Typical commuter": ActivityInput(
        transport=[TransportActivity(mode="car_petrol", distance_km=12000)],
        energy=[EnergyActivity(source="grid_electricity", amount_kwh=3500, household_size=2)],
        diet=DietActivity(diet_type="average"), waste=WasteActivity(kg_landfill=250)),
    "Frequent flyer": ActivityInput(
        transport=[TransportActivity(mode="flight_long_haul", distance_km=24000),
                   TransportActivity(mode="flight_short_haul", distance_km=6000),
                   TransportActivity(mode="car_hybrid", distance_km=8000)],
        energy=[EnergyActivity(source="grid_electricity", amount_kwh=2800),
                EnergyActivity(source="natural_gas", amount_kwh=9000, household_size=2)],
        diet=DietActivity(diet_type="meat_heavy"), waste=WasteActivity(kg_landfill=300)),
    "Low-carbon": ActivityInput(
        transport=[TransportActivity(mode="train", distance_km=6000),
                   TransportActivity(mode="bus", distance_km=2000)],
        energy=[EnergyActivity(source="grid_electricity", amount_kwh=2200, household_size=3)],
        diet=DietActivity(diet_type="vegan"), waste=WasteActivity(kg_landfill=60)),
}
RESULTS = {k: calc.calculate(v) for k, v in SCENARIOS.items()}

def save(name): plt.tight_layout(); plt.savefig(OUT / name, dpi=170); plt.close()

# 1 architecture
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
steps = [("1  EXTRACT", "LLM · free text\n→ JSON", AMBER), ("2  VALIDATE", "Pydantic\nschema + ranges", BLUE),
         ("3  CALCULATE", "pure Python\nkgCO₂e math", GREEN), ("4  EXPLAIN", "LLM · numbers\n→ advice", AMBER)]
for i, (t, s, c) in enumerate(steps):
    x = 2 + i * 25
    ax.add_patch(FancyBboxPatch((x, 12), 20, 18, boxstyle="round,pad=0.4", fc=c, ec="none", alpha=.92))
    ax.text(x + 10, 24, t, ha="center", color="white", weight="bold"); ax.text(x + 10, 17, s, ha="center", color="white", fontsize=8.5)
    if i < 3: ax.annotate("", (x + 24.5, 21), (x + 21, 21), arrowprops=dict(arrowstyle="->", color="#333"))
ax.text(50, 5, "Only steps 1 and 4 touch the network. Steps 2–3 are deterministic and fully testable offline.", ha="center", color="#444")
ax.text(50, 36, "Carbon Footprint Assistant — processing pipeline", ha="center", weight="bold", fontsize=12)
save("architecture.png")

# 2 factors
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (title, d, c) in zip(axs, [("Transport (kgCO₂e / km)", F.TRANSPORT_FACTORS_KG_PER_KM, GREEN),
                                   ("Energy (kgCO₂e / kWh)", F.ENERGY_FACTORS_KG_PER_KWH, AMBER),
                                   ("Diet (kgCO₂e / day)", F.DIET_FACTORS_KG_PER_DAY, RUST)]):
    items = sorted(d.items(), key=lambda kv: kv[1])
    ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items], color=c)
    for y, (_, v) in enumerate(items): ax.text(v, y, f" {v}", va="center", fontsize=8)
    ax.set_title(title, fontsize=10); ax.margins(x=.18)
save("factors.png")

# 3 scenarios stacked
fig, ax = plt.subplots(figsize=(8, 4)); names = list(RESULTS); bottom = [0] * len(names)
for cat in ["transport", "energy", "diet", "waste"]:
    vals = [next((b.kg_co2e for b in RESULTS[n].breakdown if b.category == cat), 0) for n in names]
    ax.bar(names, vals, bottom=bottom, color=COL[cat], label=cat); bottom = [a + b for a, b in zip(bottom, vals)]
for i, n in enumerate(names): ax.text(i, bottom[i] + 80, f"{bottom[i]:,.0f}", ha="center", weight="bold")
ax.axhline(F.GLOBAL_AVERAGE_ANNUAL_FOOTPRINT_KG, ls="--", color=GREY); ax.text(2.45, F.GLOBAL_AVERAGE_ANNUAL_FOOTPRINT_KG + 90, "global avg", color=GREY, ha="right", fontsize=8)
ax.axhline(F.PARIS_AGREEMENT_2030_TARGET_KG, ls="--", color=BLUE); ax.text(2.45, F.PARIS_AGREEMENT_2030_TARGET_KG + 90, "Paris 2030", color=BLUE, ha="right", fontsize=8)
ax.set_ylabel("kgCO₂e / year"); ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.08)); ax.set_title("Example scenarios computed by the engine")
save("scenarios.png")

# 4 donut of typical commuter
r = RESULTS["Typical commuter"]; fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.pie([b.kg_co2e for b in r.breakdown], labels=[b.category for b in r.breakdown], colors=[COL[b.category] for b in r.breakdown],
       autopct="%1.0f%%", pctdistance=.78, wedgeprops=dict(width=.42, edgecolor="white"), textprops={"fontsize": 9})
ax.text(0, 0, f"{r.total_kg_co2e:,.0f}\nkgCO₂e", ha="center", va="center", weight="bold")
ax.set_title("Typical commuter — breakdown"); save("breakdown_donut.png")

# 5 sensitivity: transport mode for 10,000 km
fig, ax = plt.subplots(figsize=(7, 3.6)); modes = sorted(F.TRANSPORT_FACTORS_KG_PER_KM.items(), key=lambda kv: kv[1])
ax.bar([m.replace("_", "\n") for m, _ in modes], [v * 10000 for _, v in modes], color=GREEN)
ax.set_ylabel("kgCO₂e for 10,000 km"); ax.set_title("What the choice of transport mode is worth"); ax.tick_params(axis="x", labelsize=7.5)
save("transport_modes.png")

# 6 diet over a year
fig, ax = plt.subplots(figsize=(6, 3.4)); d = F.DIET_FACTORS_KG_PER_DAY
ax.bar(list(d), [v * 365 for v in d.values()], color=[RUST, "#d98a5f", "#8fb996", GREEN]); ax.set_ylabel("kgCO₂e / year"); ax.set_title("Annual footprint of dietary patterns")
for i, v in enumerate(d.values()): ax.text(i, v * 365 + 30, f"{v*365:,.0f}", ha="center", fontsize=8)
save("diet_annual.png")

# dump numbers used in the docs
import json
(OUT / "scenario_results.json").write_text(json.dumps({k: v.model_dump() for k, v in RESULTS.items()}, indent=1))
print({k: v.total_kg_co2e for k, v in RESULTS.items()})
