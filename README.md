# carerouter

**Program, don't prompt — a clinical message router optimized [DSPy](https://github.com/stanfordnlp/dspy)-style. Define a task signature and a metric, then let a bootstrap few-shot optimizer choose the demonstrations that measurably improve routing accuracy on a held-out set.**

Hand-tuning prompts doesn't scale and can't be measured. DSPy's idea is to treat an LLM program as something you *compile*: declare the task, give it a metric and training data, and let an optimizer search for the demonstrations (or weights) that maximise the metric. `carerouter` reproduces that loop on a real task — routing an inbound patient message to the right queue (appointment, prescription, results, billing, urgent) — and reports **baseline vs optimized accuracy** so the improvement is a number, not a vibe.

> Reproduces the compile-not-prompt pattern from [stanfordnlp/dspy](https://github.com/stanfordnlp/dspy) (MIT). DSPy is the reference framework; this repo is a minimal, self-contained implementation of the Signature → Module → Optimizer → metric loop that runs fully offline with a deterministic predictor. Swap in `dspy` + an LLM for production.

## The optimization loop

```mermaid
flowchart LR
  S[Signature<br/>message → category] --> M[Predict module]
  T[Trainset] --> O[BootstrapFewShot<br/>optimizer]
  O -->|selects demos<br/>that raise val accuracy| M
  M --> E[Metric:<br/>exact-match accuracy]
  E -->|baseline vs optimized| R[Report]
```

An unoptimized module (no demonstrations) falls back to a prior and scores low. The optimizer greedily adds the training examples that most improve validation accuracy; the compiled module then scores markedly higher on the untouched test set.

## Quickstart

**Prerequisites:** Python 3.11+. Runs fully offline — no API key, deterministic predictor.

```bash
git clone https://github.com/skalaliya/carerouter && cd carerouter
pip install -e ".[dev]"          # or: uv sync

# Compile the router and print baseline vs optimized accuracy
python -m carerouter.run
```

Example output:

```
baseline (0 demos)   test accuracy: 0.25
optimized (k demos)  test accuracy: 1.00
selected demonstrations: 5
improvement: +75 points
```

Serve the compiled router:

```bash
uvicorn carerouter.api:app --reload   # http://localhost:8000/docs

curl -X POST localhost:8000/route -H "Content-Type: application/json" \
  -d '{"message": "I need to reschedule my appointment for next week"}'
# → {"category": "appointment", "confidence": 0.8}
```

## What it demonstrates

- **A declared signature** (`message -> category`) and a `Predict` module — the DSPy abstraction, not free-form prompt strings.
- **A metric** (exact-match accuracy) that drives optimization, measured on a held-out test set the optimizer never sees.
- **A bootstrap few-shot optimizer** that selects demonstrations to maximise validation accuracy — the same shape as DSPy's `BootstrapFewShot`.
- **Reproducible improvement** — baseline vs optimized is printed every run and asserted in CI, so the optimization is verifiable, not anecdotal.

## Stack

Python 3.12 · FastAPI · DSPy (optional real backend) · Pydantic · pytest · ruff · GitHub Actions

## Design notes

- **Deterministic predictor** — the offline engine is a few-shot nearest-neighbour classifier over the selected demonstrations, so adding good demos genuinely changes predictions and the optimizer's choices matter. This makes the DSPy loop observable without an LLM or API cost.
- **Held-out evaluation** — train / validation / test are separate; the optimizer tunes on validation, the report scores on test. No leakage.
- **Swap-in seam** — `predictor.py` documents where a real `dspy.Predict` + LM replaces the local engine.

## Roadmap

- [ ] Real `dspy` backend with an LLM and `MIPROv2` optimizer
- [ ] Confusion matrix + per-category precision/recall in the report
- [ ] Multi-label routing and abstention for low-confidence messages
- [ ] Persist the compiled program to disk

## License

MIT
