from pathlib import Path

import pytest

from app.facebook_publisher import FacebookPagePublisher, FacebookPublishingError


@pytest.mark.asyncio
async def test_publisher_refuses_when_disabled(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not-a-real-mp4")
    publisher = FacebookPagePublisher(
        graph_api_version="vXX.X",
        page_id="",
        page_access_token="",
        enabled=False,
    )
    with pytest.raises(FacebookPublishingError, match="disabled"):
        await publisher.publish_video(video, title="test", description="test")


@pytest.mark.asyncio
async def test_publisher_refuses_missing_file():
    publisher = FacebookPagePublisher(
        graph_api_version="vXX.X",
        page_id="page",
        page_access_token="secret",
        enabled=True,
    )
    with pytest.raises(FacebookPublishingError, match="MP4 file is required"):
        await publisher.publish_video(
            Path("/definitely/missing/video.mp4"),
            title="test",
            description="test",
        )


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
    with pytest.raises(FacebookPublishingError, match="not configured"):
        await publisher.publish_video(video, title="test", description="test")
