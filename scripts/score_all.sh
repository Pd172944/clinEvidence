#!/usr/bin/env bash
# Score and compare the two most-recent runs (one static, one agentic).
set -euo pipefail

RESULTS_DIR="${RESULTS_DIR:-results}"

STATIC_RUN=$(ls -dt "${RESULTS_DIR}"/*_static_* 2>/dev/null | head -1)
AGENTIC_RUN=$(ls -dt "${RESULTS_DIR}"/*_agentic_* 2>/dev/null | head -1)

if [[ -z "${STATIC_RUN}" || -z "${AGENTIC_RUN}" ]]; then
    echo "ERROR: Could not find both a static and an agentic run under ${RESULTS_DIR}/"
    echo "Found static:  ${STATIC_RUN:-<none>}"
    echo "Found agentic: ${AGENTIC_RUN:-<none>}"
    exit 1
fi

echo "Scoring:"
echo "  Static:  ${STATIC_RUN}"
echo "  Agentic: ${AGENTIC_RUN}"

python -m eval.score \
    --static-run "${STATIC_RUN}" \
    --agentic-run "${AGENTIC_RUN}"
