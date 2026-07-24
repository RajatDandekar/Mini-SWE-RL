#!/usr/bin/env bash
# Bootstrap a local dev environment for swe-rl-ipr: create the venv, install the
# package (editable, with dev extras), and run the test suite. No GPU, Docker, or
# network is needed — the reward core + localgym are stdlib-only.
#
# Usage:  scripts/dev.sh          # venv + install + tests
#         PYTHON=python3.12 scripts/dev.sh
set -euo pipefail

# Run from the repo root regardless of where the script is invoked from.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"

echo "==> creating virtualenv at $VENV (using $PYTHON)"
if [ ! -d "$VENV" ]; then
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "==> upgrading pip"
python -m pip install --upgrade pip

echo "==> installing swe-rl-ipr (editable, dev extras)"
pip install -e '.[dev]'

echo "==> running tests"
pytest -q

echo
echo "Done. Try:  ipr demo   |   ipr run-all   |   make help"
