"""
cli.py
=======

Simple command-line interface for the carbon footprint assistant.

Usage:
    python -m carbon_assistant.cli --provider groq
    python -m carbon_assistant.cli --provider openai --text "I fly twice a year long-haul..."
"""

from __future__ import annotations

import argparse
import logging
import sys

from .assistant import CarbonAssistant
from .config import get_settings
from .llm.base import LLMProviderError


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Returns:
        argparse.ArgumentParser: Configured parser for the assistant CLI.
    """
    parser = argparse.ArgumentParser(
        prog="carbon-assistant",
        description="AI assistant for calculating and explaining carbon footprints.",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "gemini", "groq", "llama"],
        default=None,
        help="LLM backend to use (defaults to DEFAULT_PROVIDER from settings/.env).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Free-text description of your activities. If omitted, you will be prompted.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI.

    Args:
        argv: Optional list of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        int: Process exit code (0 on success, 1 on failure).
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    settings = get_settings()
    provider_name = args.provider or settings.default_provider

    user_text = args.text or input(
        "Describe your lifestyle / recent activities (transport, energy, diet, waste): "
    )

    print(f"\nUsing provider: {provider_name}\n")

    try:
        assistant = CarbonAssistant(provider=provider_name)
        response = assistant.analyze(user_text)
    except LLMProviderError as exc:
        print(f"Error talking to the LLM provider: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Could not interpret your input: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print(f"TOTAL FOOTPRINT: {response.result.total_kg_co2e:,.2f} kgCO2e")
    print(f"~{response.result.equivalent_trees_to_offset:.1f} mature trees/year to offset")
    print("-" * 60)
    for item in response.result.breakdown:
        pct = response.result.as_percentage_map().get(item.category, 0.0)
        print(f"  {item.category:<12} {item.kg_co2e:>10,.2f} kgCO2e  ({pct}%)")
    print("=" * 60)
    print("\n" + response.explanation + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
