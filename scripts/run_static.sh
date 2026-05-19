#!/usr/bin/env bash
# Run the static (0-shot) agent on the full eval dataset.
set -euo pipefail

DATASET="${DATASET:-data/eval_cases.jsonl}"
MODEL="${MODEL:-claude-sonnet-4-6}"
CONCURRENCY="${CONCURRENCY:-4}"
DRY_RUN="${DRY_RUN:-}"

EXTRA_FLAGS=""
if [[ -n "${DRY_RUN}" ]]; then
    EXTRA_FLAGS="--dry-run ${DRY_RUN}"
fi

python -m eval.runner \
    --agent static \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --concurrency "${CONCURRENCY}" \
    ${EXTRA_FLAGS}
