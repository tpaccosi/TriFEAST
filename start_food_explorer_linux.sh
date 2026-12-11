#!/bin/bash
# Double-click to start the Food Explorer (Linux). Run: bash start_food_explorer_linux.sh.
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3.12 python3.13 python3.11 python3.14 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo ""
  echo "*** Python 3.11 or newer was not found."
  echo "    Install Python 3.12 from https://www.python.org/downloads/ and double-click this file again."
  read -r -p "Press Enter to close this window."
  exit 1
fi
"$PY" launcher.py
