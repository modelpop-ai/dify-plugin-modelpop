from __future__ import annotations

from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities import ParameterOption
from dify_plugin.entities.tool import ToolInvokeMessage

from tools._client import ModelPopError, parse_url_list
from tools._common import build_client, deliver_media_result, model_options


class GenerateImageTool(Tool):
    def _fetch_parameter_options(self, parameter: str) -> list[ParameterOption]:
        return model_options("image") if parameter == "model" else []

    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        prompt = str(tool_parameters.get("prompt") or "").strip()
        model_id = str(tool_parameters.get("model") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required.")
        if not model_id:
            raise ValueError("Model is required.")

        raw_n = tool_parameters.get("n")
        try:
            count = int(raw_n) if raw_n not in (None, "") else 1
        except (TypeError, ValueError) as exc:
            raise ValueError("Parameter 'n' must be an integer between 1 and 4.") from exc

        refs = parse_url_list(tool_parameters.get("reference_image_urls"))
        client = build_client(self)
        try:
            result = client.generate_image(
                model_id=model_id,
                prompt=prompt,
                resolution=str(tool_parameters.get("resolution") or ""),
                aspect_ratio=str(tool_parameters.get("aspect_ratio") or ""),
                size=str(tool_parameters.get("size") or ""),
                n=count,
                reference_image_urls=refs,
                wait_seconds=300,
            )
            yield from deliver_media_result(self, result, kind="image", attach_blobs=True)
        except ModelPopError as exc:
            raise ValueError(str(exc)) from None
