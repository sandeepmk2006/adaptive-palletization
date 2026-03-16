#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# install_lerobot.sh
# Installs LeRobot into Isaac Sim 4.2.0's bundled Python.
# Run ONCE inside the container before executing the brain script.
#
# Usage (inside container):
#   bash /root/project/scripts/install_lerobot.sh
# ─────────────────────────────────────────────────────────────────
set -e

ISAAC_PY="/isaac-sim/python.sh"

echo "[install_lerobot] Using Isaac Sim Python: $ISAAC_PY"
$ISAAC_PY -c "import sys; print(sys.version)"

echo "[install_lerobot] Upgrading pip..."
$ISAAC_PY -m pip install --upgrade pip --quiet

echo "[install_lerobot] Installing LeRobot + dependencies..."
$ISAAC_PY -m pip install \
    "lerobot[aloha] @ git+https://github.com/huggingface/lerobot.git" \
    huggingface_hub \
    einops \
    av \
    --quiet

echo "[install_lerobot] Verifying import..."
$ISAAC_PY -c "
try:
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    print('[OK] ACTPolicy + DiffusionPolicy imported (new path)')
except ImportError:
    from lerobot.common.policies.act.modeling_act import ACTPolicy
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    print('[OK] ACTPolicy + DiffusionPolicy imported (legacy path)')
import lerobot; print(f'[OK] LeRobot version: {lerobot.__version__}')
"

echo "[install_lerobot] ✔ LeRobot installed successfully."
