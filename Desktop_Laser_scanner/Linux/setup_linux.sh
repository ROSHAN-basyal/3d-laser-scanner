#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$APP_DIR"

python3 -m venv .venv
./.venv/bin/python -m ensurepip --upgrade
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

printf '\nLinux setup complete.\n'
printf 'Activate with: source %s/.venv/bin/activate\n' "$APP_DIR"
printf 'Run with: %s/.venv/bin/python -m app.main\n' "$APP_DIR"
