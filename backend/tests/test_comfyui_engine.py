from app import comfyui_engine
from app.comfyui_engine import build_api_workflow


def test_comfyui_t2v_workflow_uses_real_wan22_nodes_and_requested_settings() -> None:
    graph = build_api_workflow(
        prompt="A cinematic sunrise over the desert.",
        size="1280*704",
        frame_num=49,
        seed=123,
        uploaded_image=None,
        job_id="test-job",
    )
    assert graph["37"]["class_type"] == "UNETLoader"
    assert graph["37"]["inputs"]["unet_name"] == "wan2.2_ti2v_5B_fp16.safetensors"
    assert graph["6"]["inputs"]["text"] == "A cinematic sunrise over the desert."
    assert graph["55"]["inputs"]["width"] == 1280
    assert graph["55"]["inputs"]["height"] == 704
    assert graph["55"]["inputs"]["length"] == 49
    assert "start_image" not in graph["55"]["inputs"]
    assert graph["58"]["class_type"] == "SaveVideo"
    assert graph["58"]["inputs"]["format"] == "mp4"


def test_comfyui_i2v_workflow_connects_uploaded_image() -> None:
    graph = build_api_workflow(
        prompt="A cinematic sunrise over the desert.",
        size="704*1280",
        frame_num=81,
        seed=-1,
        uploaded_image="uploaded-frame.png",
        job_id="test-image-job",
    )
    assert graph["56"]["class_type"] == "LoadImage"
    assert graph["56"]["inputs"]["image"] == "uploaded-frame.png"
    assert graph["55"]["inputs"]["start_image"] == ["56", 0]
    assert graph["55"]["inputs"]["width"] == 704
    assert graph["55"]["inputs"]["height"] == 1280


def _valid_comfy_object_info() -> dict:
    return {
        "UNETLoader": {"input": {"required": {"unet_name": [[
            "wan2.2_ti2v_5B_fp16.safetensors"
        ], {}]}}},
        "CLIPLoader": {"input": {"required": {"clip_name": [[
            "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
        ], {}]}}},
        "VAELoader": {"input": {"required": {"vae_name": [[
            "wan2.2_vae.safetensors"
        ], {}]}}},
        **{
            name: {}
            for name in (
                "CLIPTextEncode", "ModelSamplingSD3", "Wan22ImageToVideoLatent",
                "KSampler", "VAEDecode", "CreateVideo", "SaveVideo",
            )
        },
    }


def test_comfyui_readiness_requires_gpu_nodes_and_all_wan_models(monkeypatch) -> None:
    object_info = _valid_comfy_object_info()

    def fake_json(url: str, payload=None) -> dict:
        if url.endswith("/queue"):
            return {"queue_running": [], "queue_pending": []}
        if url.endswith("/system_stats"):
            return {"devices": [{"name": "Test GPU", "vram_total": 16 * 1024**3}]}
        if url.endswith("/object_info"):
            return object_info
        raise AssertionError(f"Unexpected ComfyUI endpoint: {url}")

    monkeypatch.setenv("COMFYUI_URL", "http://comfy.test")
    monkeypatch.setattr(comfyui_engine, "_json", fake_json)

    ready = comfyui_engine.check_comfyui_runtime()
    assert ready["ready"] is True
    assert ready["gpu_available"] is True
    assert ready["gpu_name"] == "Test GPU"
    assert ready["missing_model_files"] == []

    del object_info["VAELoader"]["input"]["required"]["vae_name"]
    not_ready = comfyui_engine.check_comfyui_runtime()
    assert not_ready["ready"] is False
    assert "wan2.2_vae.safetensors" in not_ready["missing_model_files"]
