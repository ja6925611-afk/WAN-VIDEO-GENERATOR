"""API foundation. Model inference is intentionally not faked here."""
from importlib.util import find_spec
import os
from pathlib import Path

from fastapi import FastAPI

app = FastAPI(
    title="WAN-VIDEO-GENERATOR API",
    version="0.2.0",
    description="API foundation for real Wan 2.2 generation and guarded Page publishing.",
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
            cuda_available = False

    model_dir = Path(os.getenv("WAN_MODEL_DIR", "./models"))
    model_present = model_dir.exists() and any(model_dir.iterdir())
    graph_version = os.getenv("META_GRAPH_API_VERSION", "")
    facebook_configured = bool(
        os.getenv("META_AUTO_PUBLISH_ENABLED", "false").lower() == "true"
        and os.getenv("META_PAGE_ID")
        and os.getenv("META_PAGE_ACCESS_TOKEN")
        and graph_version.startswith("v")
        and "X" not in graph_version
    )
    return {
        "torch_installed": torch_available,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "model_directory": str(model_dir),
        "model_files_present": model_present,
        "generation_ready": False,
        "generation_note": "Wan 2.2 inference is not integrated yet; no generation is claimed.",
        "facebook_publishing_configured": facebook_configured,
        "facebook_live_upload_verified": False,
    }
