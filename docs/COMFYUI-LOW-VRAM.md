# ComfyUI low-VRAM backend (Wan 2.2 TI2V-5B)

This is an optional backend. The default remains the official Wan2.2 Python runner.
It uses ComfyUI's native model offloading and the official Comfy-Org 5B template
architecture. ComfyUI's documentation says the 5B workflow can fit around 8 GB
VRAM with native offloading; this is a capability note, not a guarantee for every
GPU, system-RAM size, driver, or runtime.

## Install

1. Install a current ComfyUI build on the same host as the API, or expose it on a
   private network. Do not expose an unauthenticated ComfyUI port to the public internet.
2. Put these files in the ComfyUI model folders:
   - `models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`
   - `models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`
   - `models/vae/wan2.2_vae.safetensors`
3. Load the built-in **Wan2.2 5B video generation** template once and verify that
   the listed nodes are available.
4. Set environment variables:
   - `WAN_ENGINE=comfyui`
   - `COMFYUI_URL=http://127.0.0.1:8188`
   - `WAN_OUTPUT_DIR=/data/outputs`
   - `COMFYUI_TIMEOUT_SECONDS=21600` (optional)
   - `COMFYUI_STEPS=20` (optional)
5. Restart the FastAPI service. `GET /v1/capabilities` checks connectivity and
   required node availability before accepting generation jobs.

The API uses ComfyUI's prompt/history/view endpoints and uploads I2V input images
through `/upload/image`. Generated files are copied into the API's persistent
output directory and then validated by the existing ffprobe stage.

## Model downloads and resource notes

The three model assets total roughly 17 GB. Keep them outside Git. Ensure adequate
disk space and system RAM; GPU offloading does not remove the RAM requirement.
The official template uses 1280x704 or portrait 704x1280, 24 fps. Start with a
short clip. Long clips can take a long time and require substantial host memory.

## Important limitation

No inference is performed by CI. This repository's CI cannot prove that a GPU,
ComfyUI server, model files, and ffmpeg are present. A successful API test is not
a successful video-generation test. A real MP4 must be generated and validated
on the target GPU host before claiming generation is operational.
