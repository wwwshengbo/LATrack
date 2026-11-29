#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
export CUDA_VISIBLE_DEVICES=0

# LATrack-B
python profile_model.py LATrack dinov2 --device cuda

# LATrack-L
#python profile_model.py LATrack dinov2 --mixin_config large --device cuda

