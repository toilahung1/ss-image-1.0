#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8791}"
if [[ ! -d ".venv" ]]; then
  echo ".venv not found — running ./install.sh first..."
  bash ./install.sh
fi

source .venv/bin/activate
echo "Starting SS-Image 1.0 Web Studio on http://127.0.0.1:${PORT} ..."
(sleep 2 && open "http://127.0.0.1:${PORT}" 2>/dev/null || true) &
exec python cli.py --serve --port "$PORT"
