from __future__ import annotations

from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

from tools._client import ModelPopClient, extract_english_description, format_billing_expr_usd


class ListModelsTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        modality = str(tool_parameters.get("modality") or "all").strip().lower()
        if modality not in {"all", "image", "video", "text"}:
            modality = "all"
        query = str(tool_parameters.get("search") or "").strip().lower()

        allowed_ids = set(ModelPopClient.list_model_ids(modality))
        catalog = ModelPopClient.fetch_public_catalog()

        rows: list[dict[str, Any]] = []
        for entry in catalog:
            name = str(entry.get("model_name") or "").strip()
            if not name or name not in allowed_ids:
                continue
            desc = extract_english_description(entry.get("description"))
            if query and query not in name.lower() and query not in desc.lower():
                continue
            billing_expr = str(entry.get("billing_expr") or "").strip()
            schema_cfg = entry.get("billing_usage_schema_config")
            disabled_combos = (
                schema_cfg.get("disabled_combinations")
                if isinstance(schema_cfg, dict)
                else None
            )
            usage_schema = entry.get("billing_usage_schema")
            pricing_usd = format_billing_expr_usd(
                billing_expr,
                disabled_combinations=disabled_combos if isinstance(disabled_combos, list) else None,
                usage_schema=usage_schema if isinstance(usage_schema, dict) else None,
                model_name=name,
            )
            row: dict[str, Any] = {
                "model": name,
                "pricing_usd": pricing_usd,
                "billing_expr": billing_expr,
                "description": desc[:220],
                "endpoints": entry.get("supported_endpoint_types") or [],
                "pricing_url": f"https://modelpop.dev/pricing/{name}",
            }
            if isinstance(disabled_combos, list) and disabled_combos:
                row["disabled_combinations"] = disabled_combos
            rows.append(row)

        if not rows and not catalog:
            for name in sorted(allowed_ids):
                if query and query not in name.lower():
                    continue
                rows.append(
                    {
                        "model": name,
                        "pricing_usd": "See https://modelpop.dev/pricing",
                        "pricing_url": f"https://modelpop.dev/pricing/{name}",
                    }
                )

        yield self.create_json_message(
            {
                "gateway": "ModelPop AI",
                "pricing_endpoint": "https://modelpop.dev/api/pricing",
                "modality": modality,
                "count": len(rows),
                "models": rows,
            }
        )
        lines = [f"Found {len(rows)} live {modality} model(s) on ModelPop AI:"]
        for row in rows[:20]:
            lines.append(f"- `{row['model']}` — {row['pricing_usd']}")
        if len(rows) > 20:
            lines.append(f"...and {len(rows) - 20} more at https://modelpop.dev/pricing")
        else:
            lines.append("Full live USD pricing: https://modelpop.dev/pricing")
        yield self.create_text_message("\n".join(lines))
