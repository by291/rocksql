#!/usr/bin/env bash
# =============================================================================
# scripts/setup-e2e-venv.sh — Provision Project-Local Python E2E Environment
# =============================================================================
#
# Creates `<repo>/.venv` and installs pytest + psycopg[binary] + ruff from
# `tests/e2e/requirements.txt`. Isolating E2E test dependencies inside `.venv/`
# keeps system Python untouched and gives CTest / pytest a deterministic path.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
REQ_FILE="${REPO_ROOT}/tests/e2e/requirements.txt"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: Python interpreter '${PYTHON_BIN}' not found in PATH." >&2
  exit 1
fi

if [[ ! -f "${REQ_FILE}" ]]; then
  echo "Error: Requirements file not found at ${REQ_FILE}." >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating virtual environment at ${VENV_DIR} using $("${PYTHON_BIN}" --version)..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
  echo "Reusing existing virtual environment at ${VENV_DIR}..."
fi

echo "Installing E2E Python dependencies from ${REQ_FILE}..."
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REQ_FILE}"

echo "Verifying installed packages..."
"${VENV_DIR}/bin/pytest" --version
"${VENV_DIR}/bin/ruff" --version
"${VENV_DIR}/bin/python" -c "import psycopg; print('psycopg', psycopg.__version__)"

echo "E2E environment ready at ${VENV_DIR}"
