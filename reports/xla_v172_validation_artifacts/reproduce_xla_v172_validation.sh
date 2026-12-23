#!/usr/bin/env bash
# Reproduction script for Télos v1.7.2 Colab TPU / XLA Hardware Validation
# Commit: 1d22c138a239a5f2755d16545f0833b08aa367d1
set -euo pipefail

echo "=== Télos v1.7.2 TPU / XLA Hardware Validation Reproduction ==="

# 1. Colab TPU Session Allocation (v5e-1 single chip)
echo "[1/6] Allocating Colab TPU v5e-1 session..."
colab new -s colab-v172-tpu --tpu v5e1

# 2. Pre-PJRT Initial Hardware & Environment Inspection (executed in a SEPARATE process)
# NOTE: Output is saved outside /content/telos-v172-xla to prevent FileExistsError collision in telos.validation.hardware
echo "[2/6] Executing pre-PJRT environment inspection..."
colab cp inspect_initial_tpu.py colab-v172-tpu:/content/inspect_initial_tpu.py
colab exec -s colab-v172-tpu -- python3 /content/inspect_initial_tpu.py /content/initial_provenance.json

# 3. Stack Dependencies & Environment Setup
echo "[3/6] Configuring PyTorch 2.9.0, torch_xla 2.9.0, libtpu 0.0.21.1..."
colab exec -s colab-v172-tpu -- bash -c "
    pip uninstall -y torch_tpu
    pip install torch==2.9.0 torch_xla==2.9.0
    pip install libtpu==0.0.21.1 -f https://storage.googleapis.com/libtpu-releases/index.html
"

# 4. Install Télos v1.7.2 Source
echo "[4/6] Installing tagged Télos v1.7.2 source..."
tar --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='reports' -czf /tmp/telos_v172.tar.gz -C . .
colab cp /tmp/telos_v172.tar.gz colab-v172-tpu:/content/telos_v172.tar.gz
colab exec -s colab-v172-tpu -- bash -c "
    mkdir -p /content/telos_repo
    tar -xzf /content/telos_v172.tar.gz -C /content/telos_repo
    pip install --no-deps -e /content/telos_repo
"

# 5. Execute Packaged Hardware Validation Harness
# IMPORTANT: Only supply TPU_ACCELERATOR_TYPE=v5e-1 and PJRT_DEVICE=TPU.
# Do NOT force TPU_CHIPS_PER_HOST_BOUNDS or TPU_CHIPS_PER_PROCESS_BOUNDS externally;
# this validates Télos v1.7.2's built-in normalize_single_chip_tpu_environment().
echo "[5/6] Running packaged validation harness..."
colab exec -s colab-v172-tpu -- bash -c "
    export TPU_ACCELERATOR_TYPE=v5e-1
    export PJRT_DEVICE=TPU
    python -m telos.validation.hardware --hardware xla --steps 20 --output /content/telos-v172-xla
    cp /content/initial_provenance.json /content/telos-v172-xla/initial_provenance.json
"

# 6. Execute Separate Diagnostics
# Diagnostic 1: QLoRA backward pass through torch_xla.utils.checkpoint.checkpoint
# Diagnostic 2: Complete frozen parameter and quantization buffer state audit
# Diagnostic 3: Adapter vs merged-export forward logit parity on TPU for LoRA & QLoRA
echo "[6/6] Running separate TPU diagnostics..."
colab cp diagnose_xla_v172.py colab-v172-tpu:/content/diagnose_xla_v172.py
colab exec -s colab-v172-tpu -- bash -c "
    export TPU_ACCELERATOR_TYPE=v5e-1
    export PJRT_DEVICE=TPU
    python /content/diagnose_xla_v172.py --output /content/telos-v172-xla
"

echo "=== Validation Run Complete. Download artifacts: ==="
colab cp colab-v172-tpu:/content/telos-v172-xla ./reports/xla_v172_validation_artifacts/
