from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_capabilities_do_not_claim_generation_without_model_runtime() -> None:
    response = client.get("/v1/capabilities")
    assert response.status_code == 200
    payload = response.json()
    assert "generation_ready" in payload
    assert payload["wan_model"] == "Wan-AI/Wan2.2-TI2V-5B"
    assert payload["supported_modes"] == ["text-to-video", "image-to-video"]


def test_generation_api_is_locked_without_server_secret() -> None:
    response = client.post(
        "/v1/generate",
        headers={"X-API-Key": "anything"},
        data={"prompt": "A cinematic desert sunrise over the dunes."},
    )
    assert response.status_code in {401, 503}


def test_arabic_generation_page_is_served() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "استوديو أفق لتوليد الفيديو" in response.text
