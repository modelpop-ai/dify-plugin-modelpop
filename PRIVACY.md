# Privacy Policy

This plugin connects Dify workflows and agents to the **ModelPop AI** API (`https://modelpop.dev`). The plugin itself does not collect, persist, or log user data.

## Data Transmitted

When you invoke a tool in this plugin, the following data is transmitted over HTTPS to `https://modelpop.dev`:

- Your ModelPop AI Bearer API key (stored encrypted by Dify as a provider credential) to authenticate requests.
- Prompts, model IDs, and generation parameters (such as aspect ratio, resolution, duration, and audio options).
- Public HTTPS media URLs you explicitly provide as reference images, start/end frames, reference videos, or reference audio. For image editing requests that require multipart uploads, the plugin fetches the public HTTPS reference image URL you supplied (without forwarding your API credentials to third-party hosts) and uploads the image bytes directly to `https://modelpop.dev/v1/images/edits`.

The `list_models` tool and model dropdown also read the public unauthenticated pricing catalog at `https://modelpop.dev/api/pricing`. That request sends no API credentials and no user data.

## Third-Party Processing & Retention

- **Plugin storage & logging**: None. The plugin keeps no local copies of prompts, reference media, generated outputs, or credentials, and writes no user payload logs.
- **ModelPop AI gateway**: ModelPop AI routes requests to underlying model inference providers to fulfill generation tasks. ModelPop AI does not archive generated media permanently or use customer API payloads for model training; generated media URLs are temporary and should be saved to your own storage if needed. Optional Enterprise Zero Data Retention (ZDR) routing and formal DPAs are available via `hi@modelpop.dev`.
- Full platform privacy policy: https://modelpop.dev/privacy

## Contact

For privacy or security questions, contact `support@modelpop.dev`.
