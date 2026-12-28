"""Subprocess adapter for the official Wan2.2 TI2V-5B inference repository."""
from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Awaitable, Callable

from fastapi import HTTPException

ProgressCallback = Callable[[str], Awaitable[None]]


class WanRuntimeError(RuntimeError):
    pass


def runtime_paths() -> tuple[Path, Path, Path]:
    root = Path(os.getenv("WAN_RUNTIME_ROOT", "/opt/wan2.2")).resolve()
    model = Path(os.getenv("WAN_MODEL_DIR", "/models/Wan2.2-TI2V-5B")).resolve()
    output = Path(os.getenv("WAN_OUTPUT_DIR", "/data/outputs")).resolve()
    return root, model, output


def check_runtime() -> dict:
    root, model, output = runtime_paths()
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        gpu = torch.cuda.get_device_name(0) if cuda else None
        vram = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda else 0
        )
    except Exception:
        cuda, gpu, vram = False, None, 0

    required = (
        root / "generate.py",
        model / "diffusion_pytorch_model.safetensors.index.json",
        model / "models_t5_umt5-xxl-enc-bf16.pth",
        model / "Wan2.2_VAE.pth",
    )
    missing = [str(p) for p in required if not p.exists()]
    shards = sorted(model.glob("diffusion_pytorch_model-*.safetensors"))
    if len(shards) < 3:
        missing.append(f"{model}/diffusion_pytorch_model-*.safetensors (expected 3 shards)")
    ffprobe = shutil.which("ffprobe")
    ready = cuda and vram >= 24 and not missing and ffprobe is not None
    return {
        "runtime_repo_present": (root / "generate.py").is_file(),
        "model_dir_present": model.is_dir(),
        "missing_model_files": missing,
        "cuda_available": cuda,
        "gpu_name": gpu,
        "vram_gb": vram,
        "minimum_vram_gb": 24,
        "ffprobe_available": ffprobe is not None,
        "ready": ready,
        "note": (
            "Wan2.2 TI2V-5B is ready for inference."
            if ready else
            "Runtime is not ready. Install official code and model weights, "
            "install ffmpeg/ffprobe, and use a CUDA GPU with at least 24 GB VRAM."
        ),
    }


async def run_wan_generation(
    *,
    job_id: str,
    prompt: str,
    image_path: Path | None,
    size: str,
    frame_num: int,
    seed: int,
    on_log: ProgressCallback,
) -> Path:
    root, model, output_dir = runtime_paths()
    status = check_runtime()
    if not status["ready"]:
        raise WanRuntimeError(status["note"])

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{job_id}.mp4"
    command = [
        "python", "generate.py",
        "--task", "ti2v-5B",
        "--size", size,
        "--ckpt_dir", str(model),
        "--offload_model", "True",
        "--convert_model_dtype",
        "--t5_cpu",
        "--frame_num", str(frame_num),
        "--base_seed", str(seed),
        "--save_file", str(output_file),
        "--prompt", prompt,
    ]
    if image_path is not None:
        command.extend(["--image", str(image_path)])

    await on_log("Starting official Wan2.2 TI2V-5B inference.")
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=str(root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert process.stdout is not None
    try:
        while True:
            line = await process.stdout.readline()
            if not line:
                break
            message = line.decode("utf-8", errors="replace").strip()
            if message:
                await on_log(message[-1000:])
        return_code = await process.wait()
    except BaseException:
        process.kill()
        await process.wait()
        raise

    if return_code != 0:
        raise WanRuntimeError(f"Wan2.2 inference process exited with code {return_code}.")
    if not output_file.is_file() or output_file.stat().st_size < 1024:
        raise WanRuntimeError("Wan2.2 exited without producing a valid-sized MP4.")
    return output_file


async def validate_mp4(path: Path) -> dict:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise WanRuntimeError("ffprobe is required to validate generated MP4 files.")
    process = await asyncio.create_subprocess_exec(
        ffprobe, "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,width,height",
        "-of", "json", str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        raise WanRuntimeError(
            "ffprobe rejected generated media: " + stderr.decode("utf-8", "replace")[-500:]
        )
    import json
    payload = json.loads(stdout.decode("utf-8"))
    streams = payload.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    duration = float(payload.get("format", {}).get("duration", 0))
    if not video or duration <= 0:
        raise WanRuntimeError("Generated file has no valid video stream or duration.")
    return {
        "duration_seconds": duration,
        "width": video.get("width"),
        "height": video.get("height"),
        "size_bytes": path.stat().st_size,
    }
