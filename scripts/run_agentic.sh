#!/usr/bin/env bash
# Run the agentic (multi-step, literature-grounded) agent.
set -euo pipefail

DATASET="${DATASET:-data/eval_cases.jsonl}"
MODEL="${MODEL:-claude-sonnet-4-6}"
CONCURRENCY="${CONCURRENCY:-2}"   # lower default — each case makes many API calls
DRY_RUN="${DRY_RUN:-}"
AFTER_DATE="${AFTER_DATE:-}"
GUIDELINE_ONLY="${GUIDELINE_ONLY:-false}"

EXTRA_FLAGS=""
if [[ -n "${DRY_RUN}" ]]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --dry-run ${DRY_RUN}"
fi
if [[ -n "${AFTER_DATE}" ]]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --after-date ${AFTER_DATE}"
fi
if [[ "${GUIDELINE_ONLY}" == "true" ]]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --guideline-sensitive-only"
fi

python -m eval.runner \
    --agent agentic \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --concurrency "${CONCURRENCY}" \
    ${EXTRA_FLAGS}
