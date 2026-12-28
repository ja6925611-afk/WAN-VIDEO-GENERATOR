# WAN-VIDEO-GENERATOR

Standalone Arabic/English studio for real Wan 2.2 text-to-video (T2V) and image-to-video (I2V) generation, producing validated MP4 files.

> No mock generation. A job is marked complete only after the selected real inference backend writes a video file and ffprobe validates its video stream and duration.

## Implemented in this repository
- Mobile-friendly Arabic RTL generation page served at the API root (/).\n- FastAPI health and runtime-capability endpoints.
- Authenticated generation endpoint (X-API-Key).
- T2V and I2V requests using either the official Wan2.2 TI2V-5B runner or the optional ComfyUI backend.
- Asynchronous inference subprocess and JSON-backed job status/logs.
- MP4 validation with ffprobe and authenticated download endpoint.
- Setup script that clones official Wan2.2 source and downloads weights outside Git.
- Guarded Facebook Page video-upload adapter (not yet connected to the generation job pipeline).

## Model and hardware
Primary model: Wan-AI/Wan2.2-TI2V-5B. Official upstream documentation lists both T2V and I2V, 24 FPS, and a 720p single-GPU inference profile requiring at least 24 GB VRAM. The official Python profile still enforces a 24 GB minimum. A Tesla T4 with 14.56 GB VRAM does not meet that profile. An optional ComfyUI backend uses native model offloading; ComfyUI documentation describes the 5B workflow as able to fit around 8 GB VRAM in suitable environments, but system RAM, disk, drivers, and runtime compatibility still matter. This is not a guarantee of success on every T4 host.

- Official code: https://github.com/Wan-Video/Wan2.2
- Model weights: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B
- Official runner setup: docs/REAL-GENERATION.md
- Lower-VRAM ComfyUI setup: docs/COMFYUI-LOW-VRAM.md

Weights are approximately 34 GB and are never stored in Git.

## Setup on a compatible CUDA GPU host (official runner)
1. Install CUDA-compatible PyTorch 2.4 or newer.
2. Install Git and FFmpeg (including ffprobe).
3. Set paths and a long random API_ACCESS_TOKEN using deployment secrets.
4. Run bash scripts/bootstrap_wan.sh to install the official Wan runtime and download model weights.
5. Start the API from the backend directory:

    cd backend
    pip install -r requirements.txt
    PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

6. Check GET /v1/capabilities. Submit generation only when generation_ready is true.

## API
- POST /v1/generate — multipart fields: prompt, size (1280*704 or 704*1280), frame_num (4n+1), seed; optional image file for I2V.
- GET /v1/jobs/{job_id} — status, logs, and output metadata.
- GET /v1/jobs/{job_id}/video — download validated MP4.
- GET /v1/jobs — recent jobs.

Send X-API-Key: <API_ACCESS_TOKEN>. Generation is locked if the key is not configured. T2V omits the image field; I2V uploads a JPEG, PNG, or WebP image (maximum 20 MB).

## Optional ComfyUI backend
Set `WAN_ENGINE=comfyui` and `COMFYUI_URL=http://127.0.0.1:8188` to select the optional backend. Install the official ComfyUI Wan 2.2 5B template's diffusion model, FP8 text encoder, and VAE outside Git. The backend checks ComfyUI connectivity and required node types before accepting jobs. See `docs/COMFYUI-LOW-VRAM.md`.

## Current verification status
Both inference adapters and API wiring are committed, but this repository has not yet run either backend with the full model on a live GPU host and has not produced a verified MP4 in CI. CI tests only the API and guard behavior; they do not download 34 GB of weights or claim GPU inference success.

## Facebook publishing
A guarded Meta Page upload adapter exists, but it is not yet wired to completed generation jobs. Automatic publishing is not active and no live Page upload has been verified.

## Storage limitation
The current JSON job store is intended for one backend worker with persistent storage mounted at /data. Multi-worker deployment requires a database/queue and shared asset storage.

## License
No project license has been selected. Until one is added, do not assume reuse or redistribution rights for this repository.