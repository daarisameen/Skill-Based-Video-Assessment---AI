#!/usr/bin/env bash
# One process: builds the web app, then the AI service serves it together with the API on http://127.0.0.1:8180.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -d ai/.venv ] || [ ! -d web/node_modules ]; then
  echo "Run scripts/setup.sh first."
  exit 1
fi

(cd web && npm run build)
echo "Open http://127.0.0.1:8180"
cd ai && exec uv run skillvideo serve --port 8180
