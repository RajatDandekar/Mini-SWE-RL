#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# The OFFLINE end-to-end run.
#
# Sources the repo venv and runs `ipr run-all`: ingest -> magic-moment demo ->
# GRPO++ curves -> reward-hacking gap -> dashboard data -> HTML report. Needs no
# GPU, no Docker, no Modal token; the ingest step pulls real HF tasks over plain
# HTTP and falls back to localgym if offline.
#
# Usage:
#     scripts/run_all.sh                 # full offline pipeline
#     scripts/run_all.sh demo            # any ipr subcommand + its args
#     scripts/run_all.sh train --rounds 40
# ---------------------------------------------------------------------------
set -euo pipefail

# Resolve the repo root from this script's location (robust to the cwd).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"

VENV="${ROOT}/.venv"
PY="${VENV}/bin/python"

# Prefer the repo venv; fall back to the ambient python3 (core is stdlib-only).
if [ -f "${VENV}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
    echo "[run_all] using venv: ${VENV}"
elif [ -x "${PY}" ]; then
    echo "[run_all] using venv python: ${PY}"
else
    PY="$(command -v python3)"
    echo "[run_all] no venv found; using system python: ${PY}"
fi

# Make the package importable without requiring an install, and drive it via the
# module entry point so this works whether or not `ipr` is on PATH.
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Pass through any subcommand + args; default to the full end-to-end run.
if [ "$#" -eq 0 ]; then
    set -- run-all
fi

echo "[run_all] ipr $*"
exec "${PY:-python3}" -m ipr.cli "$@"
