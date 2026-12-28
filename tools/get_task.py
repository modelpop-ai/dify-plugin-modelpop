from __future__ import annotations

from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

from tools._client import ModelPopError
from tools._common import build_client, deliver_media_result


class GetTaskTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        task_id = str(tool_parameters.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("Parameter 'task_id' is required.")

        task_type = str(tool_parameters.get("task_type") or "auto").strip().lower()
        if task_type not in {"auto", "video", "image"}:
            task_type = "auto"

        raw_wait = tool_parameters.get("wait_seconds")
        try:
            wait_seconds = max(0, min(300, int(raw_wait))) if raw_wait not in (None, "") else 0
        except (TypeError, ValueError) as exc:
            raise ValueError("Parameter 'wait_seconds' must be an integer between 0 and 300.") from exc

        client = build_client(self)
        try:
            if wait_seconds > 0:
                result = client.poll_task(task_id=task_id, task_type=task_type, wait_seconds=wait_seconds)
            else:
                result = client.get_task_once(task_id=task_id, task_type=task_type)
            kind = "image" if task_type == "image" else "video"
            yield from deliver_media_result(self, result, kind=kind, attach_blobs=(kind == "image"))
        except ModelPopError as exc:
            raise ValueError(str(exc)) from None
