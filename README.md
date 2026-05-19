# MedAgent-Bench

Head-to-head evaluation framework comparing **static** (0-shot, no tools) vs. **agentic** (multi-step, literature-grounded) LLM systems on clinical questions.

## Research Question

Does real-time access to medical literature meaningfully improve clinical accuracy — especially on questions that depend on guideline updates a model's training data would have missed?

## Datasets

| Source | Type | Cases |
|--------|------|-------|
| NEJM-Bench | MCQ (5-opt) w/ dates | 1,063 |
| HealthBench Professional | Open-ended, physician-graded | varies |
| MedQA (USMLE) | MCQ (4-opt) | varies |
| MedBullets Op4/Op5 | MCQ (4/5-opt) | varies |

## Setup

```bash
# Install uv if not already present
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Copy and fill in secrets
cp .env.example .env
```

## Usage

### 1. Build dataset

```bash
python -m data.dataset_builder build --output data/eval_cases.jsonl
```

### 2. Run evaluation

```bash
# Static agent (dry run, first 20 cases)
python -m eval.runner --agent static --dataset data/eval_cases.jsonl --dry-run 20

# Agentic agent
python -m eval.runner --agent agentic --dataset data/eval_cases.jsonl --dry-run 20

# Filter to guideline-sensitive, post-2024 cases only
python -m eval.runner --agent agentic \
    --dataset data/eval_cases.jsonl \
    --guideline-sensitive-only \
    --after-date 2024-01-01
```

### 3. Score and compare runs

```bash
python -m eval.score \
    --static-run results/claude-sonnet-4-6_static_<timestamp> \
    --agentic-run results/claude-sonnet-4-6_agentic_<timestamp>
```

## Architecture

```
Static Agent:  question → Claude (no tools) → answer
Agentic Agent: question → [Search → Filter → Extract → Reconcile → Synthesize] × ≤3 → answer
```

The agentic loop reruns (up to 3×) if confidence < 0.75, broadening the search each iteration.

## Key Metrics

- **Accuracy** — letter match (MCQ) or rubric score (open-ended)
- **DOI Validity Rate** — % of cited DOIs that resolve via CrossRef
- **Hallucination Rate** — `1 - DOI validity rate`
- **Calibration** — uncertainty flagged on genuinely contested cases
- **Tool Calls to Stability** — loop iterations before convergence

## Environment Variables

See `.env.example`.
