#!/usr/bin/env bash
# Development: the AI service on http://127.0.0.1:8180 (reloads on code changes) and the web app on
# http://localhost:5180 (hot reload). Ctrl+C stops both. Works with the bash 3.2 that ships with macOS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -d ai/.venv ] || [ ! -d web/node_modules ]; then
  echo "Run scripts/setup.sh first."
  exit 1
fi

AI_PID=""
WEB_PID=""
cleanup() {
  trap - INT TERM EXIT
  [ -n "$AI_PID" ] && kill "$AI_PID" 2>/dev/null || true
  [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

(cd ai && exec uv run skillvideo serve --port 8180 --reload) &
AI_PID=$!

(cd web && exec npm run dev) &
WEB_PID=$!

echo "AI service: http://127.0.0.1:8180/health"
echo "Web app:    http://localhost:5180"
echo "Ctrl+C stops both."

# Stop both as soon as either one exits.
while kill -0 "$AI_PID" 2>/dev/null && kill -0 "$WEB_PID" 2>/dev/null; do
  sleep 1
done
