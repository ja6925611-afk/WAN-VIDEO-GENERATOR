"""FastAPI service for real Wan2.2 TI2V-5B video generation."""
from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.job_store import get_job, list_jobs, save_job
from app.wan_engine import (
    WanRuntimeError,
    check_runtime as check_official_runtime,
    run_wan_generation as run_official_wan_generation,
    validate_mp4,
)
from app.comfyui_engine import (
    check_comfyui_runtime,
    run_comfyui_generation,
)

def check_runtime() -> dict:
    """Select the configured inference backend without changing the default."""
    if os.getenv("WAN_ENGINE", "official").lower() == "comfyui":
        return check_comfyui_runtime()
    return check_official_runtime()

async def run_wan_generation(**kwargs) -> Path:
    """Dispatch generation to the selected real inference backend."""
    if os.getenv("WAN_ENGINE", "official").lower() == "comfyui":
        return await run_comfyui_generation(**kwargs)
    return await run_official_wan_generation(**kwargs)

app = FastAPI(
    title="WAN-VIDEO-GENERATOR API",
    version="0.3.0",
    description="Real Wan2.2 TI2V-5B text/image-to-video generation API.",
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


def _authorized(api_key: str | None) -> None:
    expected = os.getenv("API_ACCESS_TOKEN", "")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Generation API is locked until API_ACCESS_TOKEN is configured.",
        )
    if not api_key or not secrets.compare_digest(api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid API key.")


async def _append_log(job: dict, message: str) -> None:
    job.setdefault("logs", []).append(
        {"at": datetime.now(timezone.utc).isoformat(), "message": message}
    )
    job["logs"] = job["logs"][-200:]
    save_job(job)


async def _run_job(job: dict, prompt: str, image_path: Path | None) -> None:
    job["status"] = "running"
    job["progress"] = 5
    save_job(job)

    async def log(message: str) -> None:
        await _append_log(job, message)
        if "Generating video" in message:
            job["progress"] = 15
            save_job(job)

    try:
        video_path = await run_wan_generation(
            job_id=job["id"],
            prompt=prompt,
            image_path=image_path,
            size=job["size"],
            frame_num=job["frame_num"],
            seed=job["seed"],
            on_log=log,
        )
        job["progress"] = 90
        job["status"] = "validating"
        save_job(job)
        media = await validate_mp4(video_path)
        job["status"] = "completed"
        job["progress"] = 100
        job["video_path"] = str(video_path)
        job["media"] = media
        await _append_log(job, "MP4 validated successfully with ffprobe.")
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)[:1500]
        await _append_log(job, f"Generation failed: {job['error']}")
    finally:
        if image_path and image_path.exists():
            image_path.unlink(missing_ok=True)
        save_job(job)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "wan-video-generator-api"}


@app.get("/v1/capabilities", tags=["system"])
def capabilities() -> dict:
    runtime = check_runtime()
    return {
        "generation_ready": runtime["ready"],
        "wan_model": "Wan-AI/Wan2.2-TI2V-5B",
        "supported_modes": ["text-to-video", "image-to-video"],
        "runtime": runtime,
        "facebook_auto_publish": "not connected to generation pipeline yet",
    }


@app.post("/v1/generate", status_code=202, tags=["generation"])
async def create_generation(
    background_tasks: BackgroundTasks,
    prompt: str = Form(..., min_length=5, max_length=2000),
    size: str = Form("1280*704"),
    frame_num: int = Form(49),
    seed: int = Form(-1),
    image: UploadFile | None = File(None),
    x_api_key: str | None = Header(None, alias="X-API-Key"),
) -> dict:
    _authorized(x_api_key)
    runtime = check_runtime()
    if not runtime["ready"]:
        raise HTTPException(status_code=503, detail=runtime["note"])
    if size not in {"1280*704", "704*1280"}:
        raise HTTPException(status_code=422, detail="Unsupported size for TI2V-5B.")
    if frame_num < 5 or frame_num > 241 or (frame_num - 1) % 4 != 0:
        raise HTTPException(status_code=422, detail="frame_num must be 4n+1, between 5 and 241.")
    if seed < -1:
        raise HTTPException(status_code=422, detail="seed must be -1 or a non-negative integer.")

    image_path = None
    if image is not None:
        if image.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image.")
        upload_dir = Path(os.getenv("WAN_UPLOAD_DIR", "/data/uploads"))
        upload_dir.mkdir(parents=True, exist_ok=True)
        image_path = upload_dir / f"{uuid.uuid4().hex}{Path(image.filename or 'input').suffix[:10]}"
        total = 0
        with image_path.open("wb") as target:
            while chunk := await image.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    image_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="Image exceeds 20 MB.")
                target.write(chunk)
        if total == 0:
            image_path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail="Uploaded image is empty.")

    job_id = uuid.uuid4().hex
    job = {
        "id": job_id,
        "status": "queued",
        "progress": 0,
        "prompt": prompt,
        "mode": "image-to-video" if image_path else "text-to-video",
        "size": size,
        "frame_num": frame_num,
        "seed": seed,
        "logs": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    save_job(job)
    background_tasks.add_task(_run_job, job, prompt, image_path)
    return {"job_id": job_id, "status": "queued", "status_url": f"/v1/jobs/{job_id}"}


@app.get("/v1/jobs", tags=["generation"])
def get_recent_jobs(
    x_api_key: str | None = Header(None, alias="X-API-Key"),
) -> list[dict]:
    _authorized(x_api_key)
    return list_jobs()


@app.get("/v1/jobs/{job_id}", tags=["generation"])
def get_generation_job(
    job_id: str,
    x_api_key: str | None = Header(None, alias="X-API-Key"),
) -> dict:
    _authorized(x_api_key)
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Generation job not found.")
    return job


@app.get("/v1/jobs/{job_id}/video", tags=["generation"])
def download_generated_video(
    job_id: str,
    x_api_key: str | None = Header(None, alias="X-API-Key"),
) -> FileResponse:
    _authorized(x_api_key)
    job = get_job(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="No validated video is available.")
    path = Path(job.get("video_path", ""))
    if not path.is_file():
        raise HTTPException(status_code=410, detail="Generated video file is no longer available.")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}.mp4")


@app.get("/", include_in_schema=False)
def web_app() -> FileResponse:
    """Serve the mobile-friendly Arabic generation page."""
    page = Path(__file__).parent / "static" / "index.html"
    return FileResponse(page, media_type="text/html")
