from __future__ import annotations

import re
from collections.abc import Generator
from typing import Any

from dify_plugin.entities import I18nObject, ParameterOption

from tools._client import MediaResult, ModelPopClient, ModelPopError


def build_client(tool: Any) -> ModelPopClient:
    creds = getattr(getattr(tool, "runtime", None), "credentials", None) or {}
    return ModelPopClient(str(creds.get("api_key") or ""))


def model_options(modality: str) -> list[ParameterOption]:
    return [ParameterOption(value=m, label=I18nObject(en_US=m)) for m in ModelPopClient.list_model_ids(modality)]


def _safe_filename(prefix: str, idx: int, mime: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", prefix).strip("-") or "output"
    ext = "png"
    if "jpeg" in mime or "jpg" in mime:
        ext = "jpg"
    elif "webp" in mime:
        ext = "webp"
    elif "gif" in mime:
        ext = "gif"
    elif "mp4" in mime:
        ext = "mp4"
    return f"{slug}-{idx}.{ext}"


def deliver_media_result(
    tool: Any,
    result: MediaResult,
    *,
    kind: str,
    attach_blobs: bool = False,
) -> Generator[Any, None, None]:
    if result.state == "failed":
        raise ModelPopError(
            f"{kind.capitalize()} generation failed upstream (unbilled). Reason: {result.message}"
        )

    if result.state == "running":
        yield tool.create_json_message(
            {
                "status": "running",
                "task_id": result.task_id,
                "model": result.model,
                "kind": kind,
                "hint": "Call get_task with this task_id to retrieve the final media URL.",
            }
        )
        yield tool.create_text_message(
            f"Your {kind} task is still processing.\n"
            f"- Task ID: `{result.task_id}`\n"
            f"- Next step: Call **Get Generation Task** (`get_task`) with `task_id: {result.task_id}`."
        )
        return

    summary = {
        "status": "completed",
        "model": result.model,
        "task_id": result.task_id,
        "urls": result.urls,
        "inline_image_count": len(result.inline_images),
    }
    yield tool.create_json_message(summary)

    if attach_blobs and result.inline_images:
        for idx, (data, mime) in enumerate(result.inline_images[:4], start=1):
            yield tool.create_blob_message(
                blob=data,
                meta={"mime_type": mime, "filename": _safe_filename(result.model or kind, idx, mime)},
            )

    if attach_blobs and result.urls:
        for idx, url in enumerate(result.urls[:4], start=1):
            try:
                data, mime = ModelPopClient.download_public_media(url)
                if mime.startswith("image/"):
                    yield tool.create_blob_message(
                        blob=data,
                        meta={"mime_type": mime, "filename": _safe_filename(result.model or kind, idx, mime)},
                    )
            except ModelPopError:
                # Always preserve the returned HTTPS URL even if optional blob download fails.
                continue

    if result.urls:
        lines = [f"Generated {kind} ({result.model or 'ModelPop AI'}):"]
        for idx, url in enumerate(result.urls, start=1):
            lines.append(f"{idx}. {url}")
        lines.append("Note: Gateway media URLs are temporary; save assets to your own storage promptly.")
        yield tool.create_text_message("\n".join(lines))
    elif result.inline_images:
        yield tool.create_text_message(
            f"Generated {len(result.inline_images)} {kind} file(s) ({result.model or 'ModelPop AI'})."
        )
    else:
        yield tool.create_text_message(f"Task `{result.task_id}` completed with no media URL returned.")
