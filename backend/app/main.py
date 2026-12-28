"""API foundation. Model inference is intentionally not faked here."""
from importlib.util import find_spec
import os
from pathlib import Path

from fastapi import FastAPI

app = FastAPI(
    title="WAN-VIDEO-GENERATOR API",
    version="0.1.0",
    description="API foundation for real Wan 2.2 text/image-to-video generation.",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "wan-video-generator-api"}


@app.get("/v1/capabilities", tags=["system"])
def capabilities() -> dict:
    """Report detected runtime facts; never claim that generation is ready."""
    torch_available = find_spec("torch") is not None
    cuda_available = False
    gpu_name = None
    if torch_available:
        try:
            import torch
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            # A broken or incompatible torch installation is not GPU support.
            cuda_available = False
    model_dir = Path(os.getenv("WAN_MODEL_DIR", "./models"))
    model_present = model_dir.exists() and any(model_dir.iterdir())
    return {
        "torch_installed": torch_available,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "model_directory": str(model_dir),
        "model_files_present": model_present,
        "generation_ready": False,
        "generation_note": "Wan 2.2 inference is not integrated yet; no generation is claimed.",
    }
