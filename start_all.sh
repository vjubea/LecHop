#!/usr/bin/env bash
# Starts all three services needed for the full app.
# Run once from the project root inside a tmux session.
#
# Usage:
#   tmux new -s carleton
#   ./start_all.sh
#
# Then visit http://localhost:8000 in your browser.
# Remote browser: forward ONLY port 8000 (run.py proxies /api/* to 5001/5002):
#   ssh -N -L 8000:localhost:8000 student@your-server

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv/bin/python"

echo "===  Carleton Campus App  ==="
echo "Root: $ROOT"
echo ""

# ---- 1. Classification API (port 5002) — uses project venv + GPU ----
echo "[1/3] Starting Building Classify API (port 5002)..."
tmux split-window -v \
  "cd '$ROOT' && $VENV src/classify_api.py; read"

# ---- 2. NLP API (port 5001) — uses its own pip env ----
echo "[2/3] Starting NLP API (port 5001)..."
NLP_PYTHON="python3"
# Use project venv if spaCy is installed there, else fall back to system python3
if $VENV -c "import spacy" 2>/dev/null; then
    NLP_PYTHON="$VENV"
fi
tmux split-window -v \
  "cd '$ROOT/Pathfinding_App' && $NLP_PYTHON nlp_api.py; read"

# ---- 3. Map + API proxy (port 8000, needs Flask from project venv) ----
echo "[3/3] Starting map server + /api proxy (port 8000)..."
tmux split-window -v \
  "cd '$ROOT/Pathfinding_App/campus_map_app' && $VENV run.py; read"

tmux select-layout tiled
echo ""
echo "All three panes started."
echo "  http://localhost:8000  –  Campus Map (frontend)"
echo "  http://localhost:5002/health  –  Classify API"
echo "  http://localhost:5001/health  –  NLP API"
