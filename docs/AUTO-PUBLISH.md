# Facebook Page automatic publishing

The target workflow is to publish a video automatically after Wan 2.2 has generated a real MP4 and the media-validation stage has approved it.

## Current state

- A server-side upload adapter exists in backend/app/facebook_publisher.py.
- It refuses to run unless the feature flag is enabled and server-side credentials are configured.
- It requires an MP4 file and returns only when Meta responds with a video ID.
- It is not yet connected to a durable generation-job pipeline.
- No Page credentials are present in this repository, and no live upload has been performed.

## Required server-side secrets

- META_GRAPH_API_VERSION: supported Graph API version selected for the deployment.
- META_PAGE_ID: numeric or supported Page identifier for the Ofoq Page.
- META_PAGE_ACCESS_TOKEN: Page access token with the required video publishing permission.
- META_AUTO_PUBLISH_ENABLED: set to true only after the integration is configured and tested.

Set these values in the hosting provider's secret manager. Never paste tokens into chat, commit them to Git, expose them in browser code, or print them in logs.

## Required completion work

1. Integrate the real Wan 2.2 T2V/I2V generation engine.
2. Validate output with ffprobe/FFmpeg before publication.
3. Persist job state and ensure retries cannot publish duplicates.
4. Call the publisher only after the job reaches a validated-output state.
5. Persist Meta's returned video ID and publication timestamp.
6. Verify the resulting Page video through a follow-up read before marking the job published.

A configured adapter is not proof of a live publication. End-to-end acceptance requires a real Wan-generated MP4 visible on the target Page.
