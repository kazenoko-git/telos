#!/usr/bin/env bash
# Launch Telos Alpha 1 training on a single 20 GB NVIDIA A100 MIG (e.g. 22h AIKosh slot).
# Runs a 2-step VRAM smoke pilot first, then launches the 21h 30m relay session cleanly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${CONFIG:-configs/ar/bitmoe_2.25b_a377m_a100_20gb.yaml}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/shards}"
LOCAL_HUB="${LOCAL_HUB:-$REPO_ROOT/local_hub}"
RUN_ID="${RUN_ID:-alpha1-2.25b}"
STAGE_DIR="${STAGE_DIR:-/tmp/telos_relay}"
WALL_MINUTES="${WALL_MINUTES:-1290}"   # 21h 30m (leaves 30m buffer before 22h cutoff)
SAVE_MINUTES="${SAVE_MINUTES:-90}"
EXTRA_ARGS=("$@")

echo "============================================================================"
echo "  Telos Alpha 1 — Single 20 GB A100 Launcher"
echo "============================================================================"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
free -h || true
df -h "$REPO_ROOT" /tmp || true
echo "Config: $CONFIG | Data: $DATA_DIR | Hub: $LOCAL_HUB"
echo "============================================================================"

python3 -u -c "import telos" >/dev/null 2>&1 || python3 -m pip install -q --no-deps -e .

# 1. Quick 2-step CUDA VRAM + resume smoke pilot (skips checkpoint/hub overwrite)
echo "[Step 1/2] Running 2-step pilot check..."
python3 -u scripts/run_bitmoe_v5e8_relay.py \
  --config "$CONFIG" \
  --data-dir "$DATA_DIR" \
  --tokenizer "$REPO_ROOT/configs/tokenizer_alpha1_32k.json" \
  --local-hub-dir "$LOCAL_HUB" \
  --run-id "$RUN_ID" \
  --device cuda \
  --no-spmd \
  --stage-dir "$STAGE_DIR" \
  --continue \
  --cross-backend-resume \
  --pilot \
  --pilot-steps 2 \
  "${EXTRA_ARGS[@]}"

# 2. Full 21.5h run saving rolling checkpoints to LOCAL_HUB (keep latest 1 to bound disk use)
echo "[Step 2/2] Pilot passed! Starting ${WALL_MINUTES}m training run..."
python3 -u scripts/run_bitmoe_v5e8_relay.py \
  --config "$CONFIG" \
  --data-dir "$DATA_DIR" \
  --tokenizer "$REPO_ROOT/configs/tokenizer_alpha1_32k.json" \
  --local-hub-dir "$LOCAL_HUB" \
  --run-id "$RUN_ID" \
  --device cuda \
  --no-spmd \
  --stage-dir "$STAGE_DIR" \
  --save-every-minutes "$SAVE_MINUTES" \
  --max-wall-minutes "$WALL_MINUTES" \
  --keep-remote-checkpoints 1 \
  --continue \
  --cross-backend-resume \
  "${EXTRA_ARGS[@]}"
