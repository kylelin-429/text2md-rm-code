#!/usr/bin/env bash
set -euo pipefail
export MDRM_ROOT=${MDRM_ROOT:-/home/coder/md-rm-v3}
export MDRM_WORK=${MDRM_WORK:-/mnt/ephemeral/kylelin-md-rm-v3-20261125}
export PYTHONPATH="$MDRM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MDRM_FA2_ONLY=1
if [ -e "$MDRM_ROOT/runs/formal-v3" ] && [ -z "${MDRM_RESUME:-}" ]; then
  echo 'Formal run already exists; refuse to restart from initial weights.' >&2
  exit 2
fi
bash "$MDRM_ROOT/launch.sh" train >> "$MDRM_ROOT/formal-v3.log" 2>&1
"$MDRM_ROOT/venv/bin/python" "$MDRM_ROOT/finalize.py" > "$MDRM_ROOT/finalize.log" 2>&1
