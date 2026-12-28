#!/usr/bin/env bash
set -euo pipefail

ROOT="${WAN_RUNTIME_ROOT:-/opt/wan2.2}"
MODEL="${WAN_MODEL_DIR:-/models/Wan2.2-TI2V-5B}"

if ! command -v git >/dev/null 2>&1; then
  echo "git is required" >&2; exit 1
fi
if ! command -v ffprobe >/dev/null 2>&1; then
  echo "ffprobe is required; install ffmpeg first" >&2; exit 1
fi
python - <<'PY'
import shutil
import torch
from packaging.version import Version
if Version(torch.__version__.split("+")[0]) < Version("2.4"):
    raise SystemExit(f"PyTorch >=2.4 required; found {torch.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required for Wan2.2 inference")
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"Detected {torch.cuda.get_device_name(0)} with {vram:.2f} GiB VRAM")
if vram < 24:
    raise SystemExit("Official TI2V-5B 720p profile requires at least 24 GiB VRAM.")
free_gb = shutil.disk_usage(".").free / (1024**3)
print(f"Available disk space: {free_gb:.1f} GiB")
if free_gb < 45:
    raise SystemExit("At least 45 GiB free disk space is recommended for model files and runtime.")
PY

mkdir -p "$(dirname "$ROOT")" "$(dirname "$MODEL")"
if [ ! -d "$ROOT/.git" ]; then
  git clone --depth 1 https://github.com/Wan-Video/Wan2.2.git "$ROOT"
else
  git -C "$ROOT" pull --ff-only
fi
python -m pip install -r "$ROOT/requirements.txt"
python -m pip install "huggingface_hub[cli]"
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir "$MODEL"
echo "Wan2.2 code and TI2V-5B weights installed. Run /v1/capabilities to verify readiness."
