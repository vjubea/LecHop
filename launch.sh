#!/usr/bin/env bash
# ============================================================
#  Carleton Campus App - one-shot launcher
#  Usage:  ./launch.sh          (from any directory)
#  Stops any stale processes, starts all 3 services in a
#  tmux session, waits until ready, then prints the exact
#  SSH port-forward command to run on your laptop.
# ============================================================

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv/bin/python"
SESSION="carleton"
LOG_DIR="/tmp"

# --- helpers -----------------------------------------------------------------
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
ok()   { echo -e "${GREEN}  [OK]  $*${NC}"; }
info() { echo -e "${CYAN}  [..] $*${NC}"; }
warn() { echo -e "${YELLOW}  [!!] $*${NC}"; }

echo ""
echo "================================================"
echo "   Carleton Campus App - Startup"
echo "================================================"
echo ""

# --- 1. Kill stale processes --------------------------------------------------
info "Clearing ports 5001, 5002, 8000..."
for PORT in 5001 5002 8000; do
    if fuser -k "${PORT}/tcp" 2>/dev/null; then
        warn "Killed stale process on port ${PORT}"
    fi
done
sleep 1

# --- 2. Kill any old tmux session by the same name ---------------------------
tmux kill-session -t "$SESSION" 2>/dev/null && warn "Killed old tmux session '$SESSION'" || true

# --- 3. Start services -------------------------------------------------------
info "Starting NLP API       (port 5001) ..."
tmux new-session -d -s "$SESSION" -x 220 -y 50
tmux rename-window -t "$SESSION:0" "nlp"
tmux send-keys -t "$SESSION:0" \
    "cd '$ROOT' && $VENV src/webapp/nlp_api.py 2>&1 | tee $LOG_DIR/carleton_nlp.log" Enter

info "Starting Classify API  (port 5002) ..."
tmux new-window -t "$SESSION" -n "classify"
tmux send-keys -t "$SESSION:1" \
    "cd '$ROOT' && $VENV src/webapp/classify_api.py 2>&1 | tee $LOG_DIR/carleton_classify.log" Enter

info "Starting Map Server    (port 8000) ..."
tmux new-window -t "$SESSION" -n "map"
tmux send-keys -t "$SESSION:2" \
    "cd '$ROOT/src/webapp/campus_map_app' && $VENV run.py 2>&1 | tee $LOG_DIR/carleton_map.log" Enter

# --- 4. Wait for NLP API (slowest - loads spaCy + SentenceTransformer + CSVs) -
echo ""
info "Waiting for NLP API to be ready (may take ~25 s)..."
MAX_WAIT=90
WAITED=0
while ! curl -sf http://localhost:5001/health > /dev/null 2>&1; do
    if [ "$WAITED" -ge "$MAX_WAIT" ]; then
        warn "NLP API did not respond within ${MAX_WAIT}s - check logs:"
        warn "  tail -30 $LOG_DIR/carleton_nlp.log"
        break
    fi
    sleep 2
    WAITED=$((WAITED + 2))
    printf "."
done
echo ""

# --- 5. Quick sanity checks --------------------------------------------------
curl -sf http://localhost:5001/health > /dev/null && ok "NLP API      -> http://localhost:5001" || warn "NLP API not responding"
curl -sf http://localhost:5002/health > /dev/null && ok "Classify API -> http://localhost:5002" || warn "Classify API not responding (GPU models may still be loading)"
curl -sf http://localhost:8000/       > /dev/null && ok "Map Server   -> http://localhost:8000" || warn "Map server not responding"

# --- 6. Detect server IP -----------------------------------------------------
SERVER_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
SERVER_IP=${SERVER_IP:-"<server-ip>"}

echo ""
echo "================================================"
echo -e "${GREEN}  All services started!${NC}"
echo ""
echo "  Run this on YOUR laptop:"
echo ""
echo -e "  ${CYAN}ssh -N -L 8000:localhost:8000 student@${SERVER_IP}${NC}"
echo ""
echo "  Then open: http://localhost:8000"
echo ""
echo "  To watch live logs:"
echo "    tmux attach -t $SESSION"
echo "    (Ctrl-B then 0/1/2 to switch nlp/classify/map)"
echo ""
echo "  Individual log files:"
echo "    NLP:      tail -f $LOG_DIR/carleton_nlp.log"
echo "    Classify: tail -f $LOG_DIR/carleton_classify.log"
echo "    Map:      tail -f $LOG_DIR/carleton_map.log"
echo "================================================"
echo ""
