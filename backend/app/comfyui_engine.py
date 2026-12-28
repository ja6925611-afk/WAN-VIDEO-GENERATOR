"""ComfyUI API backend for Wan 2.2 TI2V-5B with native model offloading.

Requires a separately running ComfyUI instance with the official Wan 2.2 5B
template's three model files installed. No weights are downloaded by this module.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Awaitable, Callable

from app.wan_engine import WanRuntimeError

ProgressCallback = Callable[[str], Awaitable[None]]
DEFAULT_NEGATIVE = (
    "low quality, blurry, static image, distorted anatomy, extra fingers, "
    "text, watermark, oversaturated, malformed hands"
)

def _base_url() -> str:
    return os.getenv("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")

def _request(url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise WanRuntimeError(f"ComfyUI request failed: {exc}") from exc

def _json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    return json.loads(_request(url, data, headers).decode())

def check_comfyui_runtime() -> dict:
    url = _base_url()
    try:
        queue = _json(url + "/queue")
        info = _json(url + "/system_stats")
        obj = _json(url + "/object_info")
        required = ["UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode",
                    "ModelSamplingSD3", "Wan22ImageToVideoLatent", "KSampler",
                    "VAEDecode", "CreateVideo", "SaveVideo"]
        missing = [name for name in required if name not in obj]
        devices = info.get("devices", [])
        gpu = devices[0].get("name") if devices else None
        vram = round(devices[0].get("vram_total", 0) / (1024**3), 2) if devices else 0
        return {
            "backend": "comfyui", "ready": not missing,
            "comfyui_url": url, "comfyui_reachable": True,
            "gpu_name": gpu, "vram_gb": vram,
            "missing_nodes": missing, "queue_running": len(queue.get("queue_running", [])),
            "queue_pending": len(queue.get("queue_pending", [])),
            "model_files_required": [
                "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
                "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "vae/wan2.2_vae.safetensors",
            ],
            "note": "ComfyUI is reachable and required nodes are available." if not missing
                   else "ComfyUI is missing required Wan 2.2 workflow nodes: " + ", ".join(missing),
        }
    except Exception as exc:
        return {
            "backend": "comfyui", "ready": False, "comfyui_url": url,
            "comfyui_reachable": False, "gpu_name": None, "vram_gb": 0,
            "missing_nodes": [], "note": f"ComfyUI is not reachable or not ready: {exc}",
        }

def _upload_image(image_path: Path, client_id: str) -> str:
    boundary = "----WanUpload" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{image_path.name}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + image_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    result = json.loads(_request(_base_url() + "/upload/image", body, {
        "Content-Type": f"multipart/form-data; boundary={boundary}"
    }).decode())
    return result["name"]

def build_api_workflow(prompt: str, size: str, frame_num: int, seed: int,
                       uploaded_image: str | None, job_id: str) -> dict:
    width, height = (1280, 704) if size == "1280*704" else (704, 1280)
    latent = {
        "width": width, "height": height, "length": frame_num, "batch_size": 1,
        "vae": ["39", 0],
    }
    if uploaded_image:
        latent["start_image"] = ["56", 0]
    graph = {
        "37": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "38": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["38", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": DEFAULT_NEGATIVE, "clip": ["38", 0]}},
        "48": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["37", 0], "shift": 8}},
        "55": {"class_type": "Wan22ImageToVideoLatent", "inputs": latent},
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed if seed >= 0 else int.from_bytes(os.urandom(8), "big"),
            "steps": int(os.getenv("COMFYUI_STEPS", "20")), "cfg": 5,
            "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1,
            "model": ["48", 0], "positive": ["6", 0], "negative": ["7", 0],
            "latent_image": ["55", 0],
        }},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["39", 0]}},
        "57": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": 24}},
        "58": {"class_type": "SaveVideo", "inputs": {
            "video": ["57", 0], "filename_prefix": f"wan_jobs/{job_id}",
            "format": "auto", "codec": "auto",
        }},
    }
    if uploaded_image:
        graph["56"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image}}
    return graph

async def run_comfyui_generation(*, job_id: str, prompt: str, image_path: Path | None,
                                 size: str, frame_num: int, seed: int,
                                 on_log: ProgressCallback) -> Path:
    status = check_comfyui_runtime()
    if not status["ready"]:
        raise WanRuntimeError(status["note"])
    uploaded = await asyncio.to_thread(_upload_image, image_path, job_id) if image_path else None
    workflow = build_api_workflow(prompt, size, frame_num, seed, uploaded, job_id)
    client_id = uuid.uuid4().hex
    queued = await asyncio.to_thread(_json, _base_url() + "/prompt",
                                     {"prompt": workflow, "client_id": client_id})
    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        raise WanRuntimeError("ComfyUI did not return a prompt_id: " + str(queued)[:1000])
    await on_log(f"ComfyUI accepted Wan 2.2 job {prompt_id}.")
    deadline = time.monotonic() + int(os.getenv("COMFYUI_TIMEOUT_SECONDS", "21600"))
    while time.monotonic() < deadline:
        await asyncio.sleep(5)
        history = await asyncio.to_thread(_json, _base_url() + "/history/" + prompt_id)
        entry = history.get(prompt_id)
        if not entry:
            continue
        outputs = entry.get("outputs", {}).get("58", {})
        media = outputs.get("videos", []) or outputs.get("gifs", [])
        if media:
            item = media[0]
            query = urllib.parse.urlencode({
                "filename": item["filename"], "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            })
            raw = await asyncio.to_thread(_request, _base_url() + "/view?" + query)
            out_dir = Path(os.getenv("WAN_OUTPUT_DIR", "/data/outputs"))
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / f"{job_id}.mp4"
            target.write_bytes(raw)
            if target.stat().st_size < 1024:
                raise WanRuntimeError("ComfyUI returned an unexpectedly small video file.")
            await on_log("ComfyUI completed rendering and returned the video file.")
            return target
        if entry.get("status", {}).get("status_str") == "error":
            raise WanRuntimeError("ComfyUI reported a workflow execution error: " +
                                  json.dumps(entry.get("status"), ensure_ascii=False)[:1500])
    raise WanRuntimeError("ComfyUI generation timed out; inspect its queue and server logs.")
