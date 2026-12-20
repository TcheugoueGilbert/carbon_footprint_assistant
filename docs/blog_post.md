# Never Let an LLM Do the Math: Building a Carbon Footprint Assistant You Can Actually Trust

*Subtitle: How a strict split between "language" and "arithmetic" gives you a friendly AI interface with auditable numbers — and four swappable LLM back-ends.*

**Tags:** AI, LLM, Python, FastAPI, Sustainability, Software Architecture

---

Ask a chatbot, "What's my carbon footprint if I drive 12,000 km a year in a petrol car, eat an average diet and use 3,500 kWh of electricity?" and you'll get a confident, well-formatted answer.

Ask it again and you may get a different one.

That is the problem with using a language model as a calculator. It doesn't compute; it *predicts plausible text*. It may recall an emission factor from some blog post, round it creatively, and quietly add 20% to the total. For a casual curiosity, fine. For anything people might act on — or cite — it is a liability.

So I built a **Carbon Footprint Assistant** around one rule:

> **The LLM never produces a number.**

This post walks through the architecture, the code, and what I learned making it production-ready.

## The idea: language in, language out, math in the middle

Users want to talk naturally. Calculations need to be deterministic. The pipeline respects both:

![Pipeline](figures/architecture.png)

1. **Extract (LLM).** Free text becomes structured JSON.
2. **Validate (Pydantic).** Types and ranges are enforced.
3. **Calculate (pure Python).** Deterministic kgCO₂e arithmetic.
4. **Explain (LLM).** The computed numbers become plain-language advice.

Only steps 1 and 4 touch the network. Steps 2 and 3 are fast, pure and testable offline. If you swap GPT for Gemini, or a hosted model for a local one, **the numbers don't change** — only the quality of the reading and the wording of the advice do.

## Step 1: Turning a sentence into data

The extraction prompt gives the model an exact schema and a few rules: output JSON only, convert vague quantities to plausible numbers, never invent categories the user didn't mention. We call it at low temperature (0.1) in each provider's native JSON mode.

Input:

> "I drive about 12,000 km a year in a petrol car, mostly alone, eat a pretty average diet, and my apartment uses about 3,500 kWh of grid electricity a year for 2 people."

Output:

```json
{
  "transport": [{"mode": "car_petrol", "distance_km": 12000, "passengers": 1}],
  "energy":    [{"source": "grid_electricity", "amount_kwh": 3500, "household_size": 2}],
  "diet":      {"diet_type": "average", "days": 365}
}
```

## Step 2: Don't trust the output — validate it

LLMs sometimes wrap JSON in markdown fences, return strings where you wanted numbers, or invent values. The extracted payload goes straight into Pydantic models:

```python
class TransportActivity(BaseModel):
    mode: TransportMode                       # a Literal of known modes
    distance_km: float = Field(gt=0, le=1_000_000)
    passengers: int = Field(default=1, ge=1, le=100)
```

Two things matter here. The `Literal` type means a hallucinated mode like `"teleport"` is rejected. And the **upper bounds** mean a hallucinated `9e12` km never becomes a footprint the size of a small star. Failures surface as a clear HTTP 422 instead of a silently wrong answer. This one change — range limits on LLM-extracted data — is the cheapest reliability win in the project.

## Step 3: The boring calculator (that's the point)

```python
kg = (factor * a.distance_km) / a.passengers
```

That's the heart of the transport calculation. All factors live in one file, `factors.py`, with units documented inline. Every line of a result is traceable:

```
car_petrol: 12000.0 km / 1 passenger(s) -> 2304.00 kgCO2e
```

For the example above:

| Category | Calculation | kgCO₂e |
|---|---|---:|
| Transport | 0.192 × 12,000 | 2,304.00 |
| Diet | 4.67 × 365 | 1,704.55 |
| Energy | 0.233 × 3,500 / 2 | 407.75 |
| **Total** | | **4,416.30** |

Run it a million times, you get the same answer a million times. That is a property you cannot get from a prompt.

## Step 4: Let the LLM do what it's good at

Now the model gets the *finished* result and a different job: explain it. The system prompt forbids recomputing or altering numbers, asks it to put the total in context (global average: 4,700 kg; Paris-aligned 2030 level: 2,300 kg), name the biggest contributor, and give three or four realistic suggestions. This is where language models shine: tone, prioritisation, and plain-language framing.

## Four back-ends, one interface

I wanted to avoid vendor lock-in, and to support teams who can't send data to a third party. The whole LLM layer hides behind one method:

```python
class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt, system=None, temperature=0.3,
                 max_tokens=800, json_mode=False) -> str: ...
```

OpenAI, Gemini, Groq and a local Llama (through an Ollama-compatible server) each implement it. Switching is a config value:

```python
CarbonAssistant(provider="groq")    # or "openai", "gemini", "llama"
```

Each adapter imports its SDK lazily — you only install what you use — and wraps calls in exponential-backoff retries. The local Llama option means the whole thing can run **fully offline**.

## What different lifestyles look like

Because the engine is deterministic, I could generate honest comparisons straight from the code:

![Scenarios](figures/scenarios.png)

| Scenario | kgCO₂e / year | vs. global average |
|---|---:|---:|
| Typical commuter | 4,561 | 97% |
| Frequent flyer | 10,297 | 219% |
| Low-carbon | 1,717 | 37% |

Long-haul flights alone push the frequent flyer to more than double the global average; a vegan, train-first lifestyle lands well under the Paris-aligned level.

## Testing an AI app without an AI

A rule I now apply to every LLM project: **the test suite must pass with no API key and no network.** Mine runs 44 tests in about a second at 82% coverage. The tricks:

- A **scripted fake LLM** returns canned extraction output, so the full pipeline is tested, including fenced JSON, invalid JSON, schema violations and absurd quantities.
- FastAPI **dependency injection** lets tests swap in a fake assistant.
- The HTTP-based Llama provider is tested with a mocked transport.

Building this, I actually found that three of the project's API tests failed without a key. They patched a method, but the constructor still demanded credentials. Making the assistant an injectable dependency fixed it — and made the design cleaner. Moral: if your tests need a secret, your architecture has a seam in the wrong place.

## A dashboard in one file

Users shouldn't need `curl`. The service serves a single self-contained HTML page at `/` — no CDN, no build step — with a form calculator, an AI tab and a reference table. Charts are inline SVG, and the factor table is loaded from a `/factors` endpoint, so the UI can never drift from the engine.

![Dashboard](figures/dashboard.png)

## Deploying it

```bash
cp .env.example .env              # add a key for one provider
docker compose up --build         # API + dashboard on :8000
docker compose --profile local up # optionally add an Ollama container for offline use
```

The image runs as a non-root user with a health check. For production I'd add: explicit CORS origins, TLS and authentication at a gateway, and rate limiting on the two LLM endpoints (they cost money per call).

## Honest limitations

- The emission factors are **illustrative global averages**, fine for education and awareness, not for regulatory or ESG reporting. They live in one file precisely so you can swap in DEFRA or EPA tables with sources.
- One global grid intensity is a blunt instrument; region-specific factors are the obvious next feature.
- I verified the OpenAI, Gemini and Groq adapters through construction and mocked tests, but not against live APIs. Run a smoke test with your own key before relying on them.

## Takeaways

1. **Use the LLM for language, not arithmetic.** Extraction and explanation are its strengths; calculation is not.
2. **Validate everything a model gives you.** Literal types and numeric bounds cost nothing and catch hallucinations early.
3. **Put vendors behind one small interface.** Four providers, zero changes to business logic.
4. **Make AI apps testable offline.** Fakes and dependency injection beat mocking SDKs.
5. **Keep the audit trail.** Showing *how* a number was computed builds more trust than any confident paragraph.

The full project — code, tests, Docker setup, technical report and user guide — is in the repository. If you build on it, I'd love to hear which region-specific emission factors you plug in first.

*If you found this useful, follow for more on building reliable AI systems.*
