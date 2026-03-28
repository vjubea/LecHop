#!/usr/bin/env bash
# Start full hyperparameter sweep in a detached tmux session.
# Attach tomorrow:  tmux attach -t hparam_sweep
# Logs: experiments/results/sweep_latest.log

set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
mkdir -p experiments/results
LOG="$REPO/experiments/results/sweep_latest.log"
PY="$REPO/.venv/bin/python"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux not installed; running in foreground (Ctrl+C to stop)..."
  exec "$PY" src/run_hparam_sweep.py 2>&1 | tee "$LOG"
fi

if tmux has-session -t hparam_sweep 2>/dev/null; then
  echo "Session 'hparam_sweep' already exists. Attach with: tmux attach -t hparam_sweep"
  echo "Or kill it first: tmux kill-session -t hparam_sweep"
  exit 1
fi

tmux new-session -d -s hparam_sweep \
  "cd '$REPO' && exec '$PY' src/run_hparam_sweep.py 2>&1 | tee '$LOG'"

echo "Started tmux session 'hparam_sweep'. Log: $LOG"
echo "Attach: tmux attach -t hparam_sweep"
