"""Server-side Facebook Page video publishing adapter.

This module only uploads an already-generated, validated MP4. It does not
generate media and it never stores credentials in source control.
"""
from pathlib import Path
from typing import Any

import httpx


class FacebookPublishingError(RuntimeError):
    """Raised when a Page upload cannot be safely completed."""


class FacebookPagePublisher:
    def __init__(
        self,
        *,
        graph_api_version: str,
        page_id: str,
        page_access_token: str,
        enabled: bool = False,
        timeout_seconds: float = 300.0,
    ) -> None:
        self.graph_api_version = graph_api_version.strip()
        self.page_id = page_id.strip()
        self.page_access_token = page_access_token.strip()
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds

    async def publish_video(
        self, video_path: Path, *, title: str, description: str
    ) -> str:
        """Upload an MP4 and return Meta's video ID, or raise on any failure."""
        if not self.enabled:
            raise FacebookPublishingError("Automatic Page publishing is disabled.")
        if not self.page_id or not self.page_access_token:
            raise FacebookPublishingError("Page ID or Page access token is not configured.")
        if not self.graph_api_version.startswith("v") or "X" in self.graph_api_version:
            raise FacebookPublishingError("A supported Meta Graph API version is required.")
        if not video_path.is_file() or video_path.suffix.lower() != ".mp4":
            raise FacebookPublishingError("A generated MP4 file is required.")
        if video_path.stat().st_size <= 0:
            raise FacebookPublishingError("The MP4 file is empty.")

        endpoint = (
            f"https://graph.facebook.com/{self.graph_api_version}/"
            f"{self.page_id}/videos"
        )
        form: dict[str, str] = {
            "access_token": self.page_access_token,
            "title": title,
            "description": description,
            "published": "true",
        }
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds)
            ) as client:
                with video_path.open("rb") as media:
                    response = await client.post(
                        endpoint,
                        data=form,
                        files={"source": (video_path.name, media, "video/mp4")},
                    )
                response.raise_for_status()
                result: Any = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise FacebookPublishingError("Meta rejected or failed the video upload.") from exc

        video_id = result.get("id") if isinstance(result, dict) else None
        if not isinstance(video_id, (str, int)) or not str(video_id).strip():
            raise FacebookPublishingError("Meta response did not contain a video ID.")
        return str(video_id)
