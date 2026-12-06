#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "Starting ARAV FastAPI backend on http://localhost:8000 ..."
.venv/bin/uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

echo "Starting ARAV Next.js Research Workstation on http://localhost:3000 ..."
npm run start --prefix "$ROOT_DIR/apps/web" &
WEB_PID=$!

trap 'echo "Stopping ARAV services..."; kill $API_PID $WEB_PID 2>/dev/null || true' EXIT INT TERM
wait
