#!/usr/bin/env bash
# One-time setup: checks the tools, installs the AI service and the web app, and creates .env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

missing=0
need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing: $1 ($2)"
    missing=1
  fi
}
need uv "Python package manager: https://docs.astral.sh/uv/ (macOS: brew install uv)"
need node "Node.js 20 or newer: https://nodejs.org (macOS: brew install node)"
need npm "comes with Node.js"
need ffmpeg "video tools: https://ffmpeg.org (macOS: brew install ffmpeg)"
need ffprobe "comes with ffmpeg"
if [ "$missing" -ne 0 ]; then
  echo "Install the tools above, then run scripts/setup.sh again."
  exit 1
fi

node_major="$(node -p 'process.versions.node.split(".")[0]')"
if [ "$node_major" -lt 20 ]; then
  echo "Node.js $node_major is too old; install Node.js 20 or newer."
  exit 1
fi

echo "==> AI service (ai/): Python 3.12 environment and packages"
(cd ai && uv sync --python 3.12)

echo "==> Web app (web/): npm packages"
(cd web && npm ci)

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example"
fi
mkdir -p data

if grep -Eq '^GOOGLE_API_KEY=.+' .env; then
  echo "==> GOOGLE_API_KEY is set in .env"
else
  echo
  echo "Next: put your Gemini API key in .env (GOOGLE_API_KEY=...)."
  echo "      Get one at https://aistudio.google.com/apikey"
fi
echo
echo "Then start everything with:  scripts/dev.sh"
echo "and open http://localhost:5180"
