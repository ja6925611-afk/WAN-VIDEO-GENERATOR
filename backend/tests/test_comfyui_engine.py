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
