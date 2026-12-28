# Real Wan 2.2 generation setup

The API calls the official Wan-Video/Wan2.2 inference script. It does not substitute a mock clip.

## Hardware

The official TI2V-5B README documents 720p T2V and I2V, 24 FPS, and a single-GPU command requiring at least 24 GB VRAM. The starter runtime enforces this threshold. It will not claim that a 14-16 GB GPU is supported by the official 720p profile.

## Install on a CUDA host

1. Install a CUDA-compatible PyTorch build (PyTorch 2.4 or newer).
2. Install FFmpeg/ffprobe and Git.
3. Set WAN_RUNTIME_ROOT, WAN_MODEL_DIR, WAN_OUTPUT_DIR, WAN_JOB_STORE.
4. Run scripts/bootstrap_wan.sh. It clones the official repository and downloads model weights outside Git.
5. Configure API_ACCESS_TOKEN as a long random server-side secret.
6. Start the backend and call GET /v1/capabilities. It must report generation_ready=true before submitting jobs.

The model download is several large files and needs substantial disk space and network bandwidth.

## API

- POST /v1/generate (multipart): prompt, size, frame_num, seed, optional image file.
- GET /v1/jobs/{job_id}: inspect status and logs.
- GET /v1/jobs/{job_id}/video: download a completed validated MP4.

Send X-API-Key with the API_ACCESS_TOKEN value. The generation endpoint is disabled if no API key is configured.

For T2V, omit image. For I2V, upload an image. Both use the official ti2v-5B task. The worker validates output with ffprobe before marking the job completed.

## Operational limitations

The JSON job store is suitable only for a single backend worker instance with persistent storage mounted at /data. For multiple replicas, replace it with PostgreSQL/Redis-backed queueing and shared object storage. Do not expose the unauthenticated API to the public internet.
