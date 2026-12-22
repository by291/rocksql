#!/usr/bin/env bash
# =============================================================================
# scripts/setup-e2e-venv.sh — Provision Project-Local Python Tooling Environment
# =============================================================================
#
# Creates or reuses `<repo>/.venv` and installs packages from
# `tests/e2e/requirements.txt` (pytest, psycopg[binary], ruff). The shared
# `.venv` serves:
#   - E2E tests (`tests/e2e/`)
#   - Benchmark harness tests (`benchmarks/tests/`)
#   - Layer 3 wire streaming bench (`benchmarks/wire/streaming_bench.py`)
#   - Python linting/formatting (`ruff`)
#
# Pass `--upgrade` to also upgrade `pip` when reusing an existing `.venv`.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
REQ_FILE="${REPO_ROOT}/tests/e2e/requirements.txt"
PYTHON_BIN="${PYTHON_BIN:-python3}"
UPGRADE_PIP=0

for arg in "$@"; do
  case "${arg}" in
    --upgrade)
      UPGRADE_PIP=1
      ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--upgrade]"
      exit 0
      ;;
    *)
      echo "Error: Unknown option '${arg}'. Usage: $(basename "$0") [--upgrade]" >&2
      exit 1
      ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: Python interpreter '${PYTHON_BIN}' not found in PATH." >&2
  exit 1
fi

if [[ ! -f "${REQ_FILE}" ]]; then
  echo "Error: Requirements file not found at ${REQ_FILE}." >&2
  exit 1
fi

FRESH_VENV=0
if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating virtual environment at ${VENV_DIR} using $("${PYTHON_BIN}" --version)..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  FRESH_VENV=1
else
  echo "Reusing existing virtual environment at ${VENV_DIR}..."
fi

echo "Installing Python tooling dependencies from ${REQ_FILE}..."
if [[ "${FRESH_VENV}" -eq 1 || "${UPGRADE_PIP}" -eq 1 ]]; then
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip
fi
"${VENV_DIR}/bin/pip" install -r "${REQ_FILE}"

echo "Verifying installed packages..."
"${VENV_DIR}/bin/pytest" --version
"${VENV_DIR}/bin/ruff" --version
"${VENV_DIR}/bin/python" -c "import psycopg; print('psycopg', psycopg.__version__)"

echo "Python tooling environment ready at ${VENV_DIR}"
