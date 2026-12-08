#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/slime-work
source /opt/slime-image/env.sh
export CUDA_HOME=/opt/slime-image/cuda130-toolkit.g2iaz9/nvidia/cu13
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH=/root/autodl-tmp/slime-work/cuda-extra-headers
export LIBRARY_PATH=/opt/slime-image/runtime-links
export EAGLE3_TYPICAL_ACCEPTANCE=0
exec python "$(dirname "$(readlink -f "$0")")/eval_full.py"
