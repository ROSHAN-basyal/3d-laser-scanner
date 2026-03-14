#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"$SCRIPT_DIR/LaserScannerControl/setup_linux.sh"

(
    cd "$SCRIPT_DIR/flutter_cam"
    "$SCRIPT_DIR/flutterw" pub get
)

printf '\nWorkspace setup complete.\n'
printf 'Desktop app: %s/LaserScannerControl/.venv/bin/python -m app.main\n' "$SCRIPT_DIR"
printf 'Flutter SDK: %s/.tooling/flutter/bin/flutter\n' "$SCRIPT_DIR"
printf 'Flutter commands: %s/flutterw <command>\n' "$SCRIPT_DIR"
printf '\nRemaining host prerequisites for Android builds:\n'
printf '  - Android SDK (set with `flutter config --android-sdk <path>` after install)\n'
printf '  - Java/JDK for Android tooling\n'
printf '\nRemaining host prerequisites for Linux desktop Flutter builds:\n'
printf '  - clang++\n'
printf '  - cmake\n'
printf '  - ninja\n'
