# ModelPop AI Image & Video Plugin for Dify

Generate and edit frontier AI images and audio-synchronized videos directly inside Dify workflows, chatflows, and agents using a single [ModelPop AI](https://modelpop.dev/) API key.

- **Source repository**: https://github.com/modelpop-ai/dify-plugin-modelpop
- **Live models & pricing**: https://modelpop.dev/pricing
- **API documentation**: https://modelpop.dev/docs/

## Included Tools

| Tool | Description |
| :--- | :--- |
| **List Models (`list_models`)** | Reads live enabled models and model endpoints from `GET https://modelpop.dev/api/pricing` (no API key required). |
| **Generate Image (`generate_image`)** | Generates or edits images across live image models (`nano-banana-3`, `gpt-image-2.6-flare`, `gpt-image-2.6-sunburst`, `Seedream5.5`, `midjourney-imagine-v9`, `midjourney-imagine-v8.2`, `midjourney-imagine-v7`, `midjourney-imagine`, and newly added models). Supports multi-image editing and automatic `Idempotency-Key` headers. |
| **Generate Video (`generate_video`)** | Submits asynchronous video generation via `POST /v1/videos` across live video models (`muse-video-2`, `seedance-2.6`, `seedance-2.6-flash`, `kling-4.5-preview`, `magi-2`, `happywan`, `MiniMax-H3`, `MiniMax-H3-Max`, `seedance-2.5`, `wan3.0-video`, `grok-imagine-video-1.5`, and newly added models). Supports first/last frame, multi-image/video/audio references, native audio toggle, `Idempotency-Key` retry safety, and optional synchronous wait with clean `task_id` handoff. |
| **Get Generation Task (`get_task`)** | Checks status or polls a running async video (`/v1/videos/{task_id}`) or Midjourney (`/generations/{task_id}`) job and returns final media URLs. |

## Connection Requirements

- **Outbound network endpoint**: HTTPS access to `https://modelpop.dev` (`GET /api/pricing`, `GET /v1/models`, `POST /v1/images/generations`, `POST /v1/images/edits`, `POST /v1/videos`, `GET /v1/videos/{task_id}`, `POST /generations`, `GET /generations/{task_id}`).
- **Authentication**: A ModelPop AI Bearer API key (`sk-...`) stored in Dify provider credentials. Credentials are validated via `GET https://modelpop.dev/v1/models`.
- **Optional media hosts**: When reference image URLs are provided for multipart image edits, or when downloading output images as Dify file blobs, the plugin performs an SSRF-checked HTTPS GET against the public media host without sending your ModelPop AI authorization header.

## Setup

1. Create an account and API key at [modelpop.dev](https://modelpop.dev/) (see current model rates and billing policies at https://modelpop.dev/pricing).
2. Install **ModelPop AI Image & Video** from the Dify Marketplace.
3. Open the plugin provider settings and paste your ModelPop AI API key (`sk-...`).
4. Add `Generate Image`, `Generate Video`, `Get Generation Task`, or `List Models` to any Dify Workflow, Chatflow, or Agent.

## Notes for Async Video Models

- Cost-optimized async video models (`muse-video-2` ~2-6 min typical; `seedance-2.6`, `seedance-2.6-flash`, `kling-4.5-preview` ~5-15 min at 4K or long takes) may outlast a single workflow node timeout.
- When `wait_for_result` is enabled, `generate_video` waits up to `540s` and returns the `task_id` cleanly if the render is still running so you can continue polling with `get_task` without creating duplicate jobs.
- Download and store finished media in your own object storage promptly, as gateway output URLs are temporary.

## License

MIT License. See [LICENSE](https://github.com/modelpop-ai/dify-plugin-modelpop/blob/main/LICENSE).
