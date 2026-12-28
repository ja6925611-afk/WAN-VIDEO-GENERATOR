from pathlib import Path

import asyncio

from app.facebook_publisher import FacebookPagePublisher, FacebookPublishingError


def test_publisher_refuses_when_disabled(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not-a-real-mp4")
    publisher = FacebookPagePublisher(
        graph_api_version="vXX.X",
        page_id="",
        page_access_token="",
        enabled=False,
    )
    try:
        asyncio.run(publisher.publish_video(video, title="test", description="test"))
    except FacebookPublishingError as exc:
        assert "disabled" in str(exc)
    else:
        raise AssertionError("Expected publisher to reject disabled publishing")


@pytest.mark.asyncio
async def test_publisher_refuses_missing_file():
    publisher = FacebookPagePublisher(
        graph_api_version="vXX.X",
        page_id="page",
        page_access_token="secret",
        enabled=True,
    )
    try:
        asyncio.run(publisher.publish_video(
            Path("/definitely/missing/video.mp4"), title="test", description="test"
        ))
    except FacebookPublishingError as exc:
        assert "MP4 file is required" in str(exc)
    else:
        raise AssertionError("Expected publisher to reject missing media")


@pytest.mark.asyncio
async def test_publisher_refuses_unconfigured_credentials(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"placeholder")
    publisher = FacebookPagePublisher(
        graph_api_version="vXX.X",
        page_id="",
        page_access_token="",
        enabled=True,
    )
    try:
        asyncio.run(publisher.publish_video(video, title="test", description="test"))
    except FacebookPublishingError as exc:
        assert "not configured" in str(exc)
    else:
        raise AssertionError("Expected publisher to reject missing credentials")
