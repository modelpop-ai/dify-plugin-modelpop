from __future__ import annotations

from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities import ParameterOption
from dify_plugin.entities.tool import ToolInvokeMessage

from tools._client import ModelPopError, parse_url_list
from tools._common import build_client, deliver_media_result, model_options

WAIT_SECONDS = 540


class GenerateVideoTool(Tool):
    def _fetch_parameter_options(self, parameter: str) -> list[ParameterOption]:
        return model_options("video") if parameter == "model" else []

    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        prompt = str(tool_parameters.get("prompt") or "").strip()
        model_id = str(tool_parameters.get("model") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required.")
        if not model_id:
            raise ValueError("Model is required.")

        raw_dur = tool_parameters.get("duration")
        duration: int | None = None
        if raw_dur not in (None, ""):
            try:
                duration = int(raw_dur)
            except (TypeError, ValueError) as exc:
                raise ValueError("Parameter 'duration' must be an integer.") from exc

        audio_raw = str(tool_parameters.get("generate_audio") or "auto").strip().lower()
        generate_audio: bool | None = None
        if audio_raw == "true":
            generate_audio = True
        elif audio_raw == "false":
            generate_audio = False

        wait_flag = tool_parameters.get("wait_for_result")
        should_wait = True if wait_flag is None else (
            wait_flag if isinstance(wait_flag, bool) else str(wait_flag).strip().lower() not in {"false", "0", "no"}
        )
        wait_seconds = WAIT_SECONDS if should_wait else 0

        client = build_client(self)
        try:
            result = client.submit_video(
                model_id=model_id,
                prompt=prompt,
                duration=duration,
                resolution=str(tool_parameters.get("resolution") or ""),
                aspect_ratio=str(tool_parameters.get("aspect_ratio") or ""),
                generate_audio=generate_audio,
                first_frame_url=str(tool_parameters.get("first_frame_url") or ""),
                last_frame_url=str(tool_parameters.get("last_frame_url") or ""),
                reference_image_urls=parse_url_list(tool_parameters.get("reference_image_urls")),
                reference_video_urls=parse_url_list(tool_parameters.get("reference_video_urls")),
                reference_audio_urls=parse_url_list(tool_parameters.get("reference_audio_urls")),
                wait_seconds=wait_seconds,
            )
            yield from deliver_media_result(self, result, kind="video", attach_blobs=False)
        except ModelPopError as exc:
            raise ValueError(str(exc)) from None
