# 🌍 Carbon Footprint Assistant

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![tests](https://img.shields.io/badge/tests-44%20passing-brightgreen) ![coverage](https://img.shields.io/badge/coverage-~80%25-green) ![license](https://img.shields.io/badge/license-MIT-lightgrey) ![llm](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Gemini%20%7C%20Groq%20%7C%20Llama-orange)

An AI assistant that **calculates and explains carbon footprints** from free-text
descriptions of a person's lifestyle (transport, energy use, diet, waste). It
combines a deterministic, auditable emissions engine with a pluggable LLM layer
that supports **OpenAI, Google Gemini, Groq, and local/self-hosted Llama models**
— swap providers with a single config value, no code changes required.

```
"I drive about 12,000 km a year in a petrol car, mostly alone, eat a
 pretty average diet, and my apartment uses about 3,500 kWh of grid
 electricity a year for 2 people."
                        │
                        ▼
        ┌─────────────────────────────┐
        │  1. EXTRACT (LLM)           │  free text -> structured JSON
        ├─────────────────────────────┤
        │  2. VALIDATE (Pydantic)     │  schema + range checks
        ├─────────────────────────────┤
        │  3. CALCULATE (pure Python) │  deterministic kgCO2e math
        ├─────────────────────────────┤
        │  4. EXPLAIN (LLM)           │  numbers -> plain-language report
        └─────────────────────────────┘
                        │
                        ▼
      Total footprint, category breakdown, and actionable advice
```

---

## Table of Contents

- [Dashboard](#dashboard)
- [Why this architecture](#why-this-architecture)
- [Features](#features)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Python library](#python-library)
  - [Command line](#command-line)
  - [REST API](#rest-api)
- [Supported LLM providers](#supported-llm-providers)
- [Emission methodology](#emission-methodology)
- [Testing](#testing)
- [Production deployment notes](#production-deployment-notes)
- [Extending the project](#extending-the-project)
- [License](#license)

---

## Dashboard

Start the API and open <http://localhost:8000/>. The dashboard is a single
self-contained HTML page (no CDN, works offline) with three tabs: a **form
calculator** (no LLM), an **AI assistant** (free text), and the full table of
**emission factors**.

![dashboard](docs/figures/dashboard.png)

Example output of the engine for three scenarios (`python docs/make_figures.py`):

![scenarios](docs/figures/scenarios.png)

| Scenario | Total (kgCO₂e/yr) | vs. global average (4,700) |
|---|---:|---:|
| Typical commuter | 4,561 | 97% |
| Frequent flyer | 10,297 | 219% |
| Low-carbon | 1,717 | 37% |

## Why this architecture

A common (and risky) pattern is asking an LLM to "calculate the carbon footprint"
directly — which means trusting a language model to do arithmetic and to know
emission factors from memory. This project deliberately **never lets the LLM
compute or invent a number**:

- The LLM's only jobs are (a) turning free text into structured data, and
  (b) turning structured results into a friendly explanation.
- All arithmetic lives in `CarbonCalculator`, a small, pure, 100%-unit-tested
  module with explicit, documented emission factors.
- Every number in the final report is traceable back to a specific factor and
  input value in `emissions/factors.py`.

This keeps results **reproducible, auditable, and cheap to verify**, while still
giving users a natural-language interface.

## Features

- 🔌 **Multi-provider LLM support** — OpenAI, Google Gemini, Groq, and local
  Llama (via an Ollama-compatible server), selectable per-request or via config.
- 🧮 **Deterministic emissions engine** — transport, energy, diet, and waste,
  with per-passenger / per-household allocation.
- ✅ **Typed & validated** — Pydantic models throughout; invalid input fails
  fast with clear errors.
- 🌐 **Production-ready REST API** — FastAPI app with health checks, CORS,
  and structured error responses.
- 💻 **CLI** — quick interactive or scripted use from the terminal.
- 🔁 **Resilience** — automatic retries with exponential backoff on transient
  LLM failures, per-provider timeouts.
- 🧪 **Fully tested** — calculator logic, provider factory, and API endpoints
  all have unit tests; no real network calls required to run the suite.
- 📚 **Fully documented** — docstrings on every public function/class.

## Project structure

```
carbon_footprint_assistant/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── pytest.ini
├── Dockerfile / docker-compose.yml / Makefile
├── .github/workflows/ci.yml
├── docs/                      # figure generator, technical report, user guide, blog post
├── src/carbon_assistant/
│   ├── __init__.py            # public package API
│   ├── config.py              # Settings (env-driven configuration)
│   ├── assistant.py           # CarbonAssistant orchestrator (extract→calc→explain)
│   ├── api.py                 # FastAPI app (+ dashboard route, DI for tests)
│   ├── web/dashboard.html     # self-contained dashboard
│   ├── cli.py                 # command-line interface
│   ├── emissions/
│   │   ├── models.py          # ActivityInput / FootprintResult Pydantic models
│   │   ├── factors.py         # emission factor reference data
│   │   └── calculator.py      # deterministic CarbonCalculator
│   └── llm/
│       ├── base.py            # BaseLLMProvider abstract interface
│       ├── retry.py           # shared retry/backoff decorator
│       ├── factory.py         # get_llm_provider() — provider selection
│       ├── openai_provider.py
│       ├── gemini_provider.py
│       ├── groq_provider.py
│       └── llama_provider.py  # local/self-hosted via Ollama-compatible API
├── tests/
│   ├── test_calculator.py
│   ├── test_llm_factory.py
│   ├── test_llama_provider.py
│   ├── test_assistant.py      # full pipeline with a scripted fake LLM
│   ├── test_retry_cli.py
│   └── test_api.py
└── examples/
    └── example_usage.py
```

## Installation

Requires **Python 3.10+**.

```bash
git clone <your-repo-url> carbon-assistant
cd carbon-assistant

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
# or, using pyproject extras for just the provider(s) you need:
pip install -e ".[groq]"         # e.g. only Groq
pip install -e ".[all,dev]"      # everything, plus test tooling
```

## Configuration

Copy the example environment file and fill in the credentials for whichever
provider(s) you plan to use — you only need **one**:

```bash
cp .env.example .env
```

```dotenv
DEFAULT_PROVIDER=groq            # openai | gemini | groq | llama

OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

GEMINI_API_KEY=...
GEMINI_MODEL=gemini-1.5-flash

GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile

LLAMA_API_BASE=http://localhost:11434   # Ollama-compatible server, no key needed
LLAMA_MODEL=llama3.1

REQUEST_TIMEOUT_SECONDS=30
MAX_RETRIES=2
LOG_LEVEL=INFO

CORS_ORIGINS=*                  # comma-separated; set explicit origins in production
MAX_INPUT_CHARS=4000            # cap on free text sent to the LLM
```

All settings are read via `pydantic-settings` (see `config.py`), so they can
equally be supplied as real environment variables in production (e.g. in a
container orchestrator's secret manager) instead of a `.env` file.

## Usage

### Python library

```python
from carbon_assistant import CarbonAssistant

assistant = CarbonAssistant(provider="groq")  # or "openai" / "gemini" / "llama"

response = assistant.analyze(
    "I drive 12000 km/year in a petrol car, fly long-haul once a year, "
    "and eat an average diet."
)

print(response.result.total_kg_co2e)     # e.g. 3841.2
print(response.result.as_percentage_map())  # {'transport': 71.2, 'diet': 28.8}
print(response.explanation)              # plain-language narrative + tips
```

You can also skip the LLM entirely and drive the calculator directly with
structured input (useful for form-based UIs):

```python
from carbon_assistant import CarbonCalculator, ActivityInput
from carbon_assistant.emissions.models import TransportActivity, DietActivity

calc = CarbonCalculator()
result = calc.calculate(
    ActivityInput(
        transport=[TransportActivity(mode="car_petrol", distance_km=12000)],
        diet=DietActivity(diet_type="average"),
    )
)
print(result.total_kg_co2e)
```

### Command line

```bash
python -m carbon_assistant.cli --provider groq \
  --text "I take the train to work daily (~20km) and eat mostly vegetarian."
```

Or run it interactively (omit `--text` to be prompted):

```bash
python -m carbon_assistant.cli --provider openai
```

### REST API

Start the server:

```bash
uvicorn carbon_assistant.api:app --host 0.0.0.0 --port 8000 --reload
```

Interactive docs are then available at `http://localhost:8000/docs`.

**Full pipeline from free text:**

```bash
curl -X POST http://localhost:8000/assistant/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I drive 15000km a year in a diesel car and eat meat daily.", "provider": "groq"}'
```

**Deterministic calculation only (no LLM, structured input):**

```bash
curl -X POST http://localhost:8000/calculate \
  -H "Content-Type: application/json" \
  -d '{
        "transport": [{"mode": "car_petrol", "distance_km": 12000, "passengers": 1}],
        "diet": {"diet_type": "average", "days": 365}
      }'
```

**Explain a previously computed result:**

```bash
curl -X POST http://localhost:8000/assistant/explain \
  -H "Content-Type: application/json" \
  -d '{"result": {"total_kg_co2e": 2760.0, "breakdown": [...], "equivalent_trees_to_offset": 131.4}}'
```

| Endpoint                 | Method | Uses LLM? | Purpose                                   |
|---------------------------|--------|-----------|--------------------------------------------|
| `/`                       | GET    | No        | Interactive dashboard                      |
| `/factors`                | GET    | No        | All emission factors and benchmarks        |
| `/health`                 | GET    | No        | Liveness/readiness probe                   |
| `/providers`               | GET    | No        | List supported providers + current default |
| `/calculate`               | POST   | No        | Structured input → footprint (pure math)   |
| `/assistant/analyze`       | POST   | Yes       | Free text → footprint + explanation        |
| `/assistant/explain`       | POST   | Yes       | Computed result → plain-language narrative |

## Supported LLM providers

| Provider | Package               | Auth               | Notes                                              |
|----------|------------------------|--------------------|-----------------------------------------------------|
| OpenAI   | `openai`               | `OPENAI_API_KEY`   | Uses Chat Completions, JSON mode for extraction.    |
| Gemini   | `google-generativeai`  | `GEMINI_API_KEY`   | Uses `GenerativeModel`, native JSON MIME type.      |
| Groq     | `groq`                 | `GROQ_API_KEY`     | OpenAI-compatible; typically serves Llama/Mixtral at very low latency. |
| Llama    | `requests`             | none (local)       | Talks to an Ollama-compatible `/api/chat` endpoint — run models fully offline / on-prem. |

Switching providers is a one-line change:

```python
CarbonAssistant(provider="openai")
CarbonAssistant(provider="gemini")
CarbonAssistant(provider="groq")
CarbonAssistant(provider="llama")   # e.g. local `ollama serve` + `ollama pull llama3.1`
```

Adding a new provider means implementing `BaseLLMProvider.generate()` in a new
file under `llm/`, and registering it in `llm/factory.py` — nothing else in the
codebase needs to change.

## Emission methodology

Emission factors live in a single file, `emissions/factors.py`, each with units
documented inline:

- **Transport** — kgCO2e per passenger-km, by mode (car by fuel type, bus,
  train, motorcycle, short/long-haul flight). Car/motorcycle trips are divided
  by `passengers` to allocate per-person.
- **Energy** — kgCO2e per kWh, by source (grid electricity, natural gas,
  heating oil, LPG). Divided by `household_size` to allocate per-person.
- **Diet** — kgCO2e per day, by broad dietary pattern (meat-heavy, average,
  vegetarian, vegan), reflecting typical lifecycle food-emission differences.
- **Waste** — kgCO2e per kg of landfill waste.

> **Note:** These are illustrative, widely-cited average factors intended for
> educational estimates — not audit-grade carbon accounting. For regulatory,
> financial, or ESG-reporting use cases, replace the constants in
> `factors.py` with figures sourced directly from your jurisdiction's official
> GHG conversion factor tables (e.g. DEFRA/BEIS, EPA), and cite the source and
> publication year next to each constant.

## Testing

```bash
pip install -e ".[dev]"
pytest -v --cov=carbon_assistant
```

The suite (44 tests, ≈80% line coverage) requires **no network access and no API keys**:

- `test_calculator.py` exercises the deterministic math directly.
- `test_llm_factory.py` verifies provider selection/credential-error behavior
  without making real API calls.
- `test_api.py` exercises the FastAPI layer, replacing the `get_assistant`
  dependency with a fake so HTTP contracts and error handling are verified in
  isolation.
- `test_assistant.py` runs the extract → validate → calculate → explain pipeline
  against a scripted fake LLM (fenced JSON, bad JSON, schema violations,
  hallucinated absurd quantities).
- `test_retry_cli.py`, `test_llama_provider.py` cover retry/backoff, the CLI and
  the HTTP provider with a mocked transport.

## Production deployment notes

- **Secrets:** never commit `.env`; inject provider API keys via your platform's
  secret manager in production.
- **CORS:** `api.py` allows all origins by default for convenience — restrict
  `allow_origins` before deploying publicly.
- **Timeouts & retries:** configurable via `REQUEST_TIMEOUT_SECONDS` /
  `MAX_RETRIES`; all providers wrap calls in exponential-backoff retries.
- **Observability:** the codebase uses the standard `logging` module
  throughout (`logger.info` / `logger.warning` / `logger.exception`) — wire
  this to your log aggregator of choice.
- **Horizontal scaling:** the app is stateless (settings are cached per
  process, providers are constructed per request) so it scales horizontally
  behind a standard load balancer / container orchestrator.
- **Containerization:** a hardened `Dockerfile` (non-root user, healthcheck) and
  `docker-compose.yml` are included:

  ```bash
  cp .env.example .env            # add a key for your provider
  docker compose up --build       # API + dashboard on http://localhost:8000
  docker compose --profile local up   # also start an Ollama container for offline LLM use
  ```

- **Input safety:** free text is length-capped (`MAX_INPUT_CHARS`) and every
  quantity extracted by the LLM is range-checked by Pydantic, so a hallucinated
  `9e12 km` is rejected with a 422 instead of producing a nonsense footprint.
- **CI:** `.github/workflows/ci.yml` runs the suite on Python 3.10–3.12.

## Documentation

- `docs/Technical_Report.docx` — aims, architecture, methodology, deployment, security, testing.
- `docs/User_Guide.docx` — how to use the dashboard, CLI and API.

## Extending the project

- **New activity category** (e.g. water usage): add a Pydantic model in
  `emissions/models.py`, a factor in `emissions/factors.py`, a
  `_calculate_*` method in `CarbonCalculator`, and update the extraction
  system prompt's JSON schema in `assistant.py`.
- **New LLM provider**: implement `BaseLLMProvider` in `llm/`, register it in
  `llm/factory.py` and `config.ProviderName`.
- **Persistence / history**: the pipeline is stateless by design; add a
  storage layer (e.g. a database-backed repository) at the API layer to save
  `FootprintResult`s per user without touching the calculation engine.

## License

MIT — see [`LICENSE`](LICENSE).
