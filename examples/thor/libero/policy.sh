#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
common=(--rm -i --runtime=nvidia --gpus all --shm-size=8g
        -v "$PWD/models/pi05-openpi:/models/pi05:ro" -v "$here:/runner:ro" -v "$PWD/input.npz:/bench/input.npz:ro")
if [[ $1 == flashrt ]]; then
  exec docker run "${common[@]}" --entrypoint python "$FLASHRT_IMAGE" -u /runner/pi05_policy.py flashrt
fi
exec docker run "${common[@]}" -v "$PWD/openpi:/workspace:ro" -w /workspace \
  -v "$PWD/cache:/root/.cache" -e PS1= -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor \
  -e TRITON_CACHE_DIR=/root/.cache/triton -e PYTHONPATH=/workspace/packages/openpi-client/src:/workspace/src:/workspace \
  --entrypoint bash openpi-pi0.5:l4t-jp7.2 -euc '
    dest=$(python -c "import importlib.util; print(importlib.util.find_spec(\"transformers\").submodule_search_locations[0])")
    cp -r src/openpi/models_pytorch/transformers_replace/. "$dest/"
    exec python -u /runner/pi05_policy.py "$1"
  ' bash "$1"
