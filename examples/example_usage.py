"""
example_usage.py
==================

Runnable demonstration of the carbon assistant, covering:
  1. The pure, LLM-free calculator path (structured input).
  2. The full LLM-orchestrated pipeline (free text -> report).

Run with:
    python examples/example_usage.py --provider groq
"""

from __future__ import annotations

import argparse
import sys

from carbon_assistant import ActivityInput, CarbonAssistant, CarbonCalculator
from carbon_assistant.emissions.models import DietActivity, TransportActivity


def demo_pure_calculator() -> None:
    """Demonstrate the deterministic calculator with no LLM involved."""
    print("\n--- 1. Pure calculator (structured input, no LLM) ---")
    calculator = CarbonCalculator()
    activities = ActivityInput(
        transport=[TransportActivity(mode="car_petrol", distance_km=12000, passengers=1)],
        diet=DietActivity(diet_type="average", days=365),
    )
    result = calculator.calculate(activities)
    print(f"Total: {result.total_kg_co2e:,.2f} kgCO2e")
    for item in result.breakdown:
        print(f"  - {item.category}: {item.kg_co2e:,.2f} kgCO2e")


def demo_full_pipeline(provider: str) -> None:
    """Demonstrate the full extract -> calculate -> explain pipeline."""
    print(f"\n--- 2. Full AI pipeline (provider={provider}) ---")
    assistant = CarbonAssistant(provider=provider)  # type: ignore[arg-type]
    response = assistant.analyze(
        "I drive about 12,000 km a year in a petrol car, mostly alone, "
        "eat a pretty average diet, and my apartment uses about 3,500 kWh "
        "of grid electricity a year, shared between 2 people."
    )
    print(f"Total: {response.result.total_kg_co2e:,.2f} kgCO2e")
    print(f"Breakdown: {response.result.as_percentage_map()}")
    print("\nExplanation:\n" + response.explanation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        default="groq",
        choices=["openai", "gemini", "groq", "llama"],
        help="Only used for the full-pipeline demo (step 2).",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Run only the pure-calculator demo (no API key required).",
    )
    args = parser.parse_args()

    demo_pure_calculator()

    if not args.skip_llm:
        try:
            demo_full_pipeline(args.provider)
        except Exception as exc:  # noqa: BLE001
            print(f"\n(Skipping full pipeline demo: {exc})", file=sys.stderr)
