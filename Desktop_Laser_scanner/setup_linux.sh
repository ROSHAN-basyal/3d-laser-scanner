#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 -m venv .venv
./.venv/bin/python -m ensurepip --upgrade
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

printf '\nLinux setup complete.\n'
printf 'Activate with: source %s/.venv/bin/activate\n' "$SCRIPT_DIR"
printf 'Run with: %s/.venv/bin/python -m app.main\n' "$SCRIPT_DIR"
