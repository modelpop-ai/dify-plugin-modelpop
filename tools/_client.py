from __future__ import annotations

import base64
import ipaddress
import json
import math
import re
import socket
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urljoin, urlparse

import requests

BASE_URL = "https://modelpop.dev"
USER_AGENT = "dify-plugin-modelpop/0.1.3"
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024  # 15 MiB safe cap for Dify blob / edit uploads
MAX_REF_IMAGES = 10
RETRYABLE_STATUSES = {429, 502, 503, 504}
TERMINAL_OK = {"completed", "succeeded", "success", "done", "finished"}
TERMINAL_FAIL = {"failed", "error", "canceled", "cancelled", "rejected"}

TASK_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,180}$")
MJ_AR_FLAG_RE = re.compile(r"(?i)(?:^|[\s,;])--(?:ar|aspect)(?:=[^\s,;]+)?(?:$|[\s,;])")
MJ_HD_FLAG_RE = re.compile(r"(?i)(?:^|[\s,;])--hd(?:=[^\s,;]+)?(?:$|[\s,;])")
MJ_4K_FLAG_RE = re.compile(r"(?i)(?:^|[\s,;])--(?:4k|uhd)(?:=[^\s,;]+)?(?:$|[\s,;])")
MJ_SIZE_DIMS_RE = re.compile(r"^\s*(\d{3,5})\s*[xX*×]\s*(\d{3,5})\s*$")
MJ_V7_FORBIDDEN = (
    ("--hd", re.compile(r"(?i)(?:^|\s)--hd(?:\s|$)")),
    ("--cref", re.compile(r"(?i)(?:^|\s)--cref(?:\s|$)")),
    ("--stop", re.compile(r"(?i)(?:^|\s)--stop(?:\s|$)")),
)

SEEDREAM_SIZES: dict[str, dict[str, str]] = {
    "1K": {
        "1:1": "1024x1024",
        "16:9": "1344x768",
        "9:16": "768x1344",
        "4:3": "1152x896",
        "3:4": "896x1152",
        "3:2": "1248x832",
        "2:3": "832x1248",
    },
    "1.5K": {
        "1:1": "1536x1536",
        "16:9": "2048x1152",
        "9:16": "1152x2048",
        "4:3": "1792x1344",
        "3:4": "1344x1792",
        "3:2": "1872x1248",
        "2:3": "1248x1872",
    },
    "2K": {
        "1:1": "2048x2048",
        "16:9": "2560x1440",
        "9:16": "1440x2560",
        "4:3": "2304x1728",
        "3:4": "1728x2304",
        "3:2": "2496x1664",
        "2:3": "1664x2496",
    },
}

FALLBACK_IMAGE_MODELS = [
    "nano-banana-3",
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
    "Seedream5.5",
    "nano-banana-pro",
    "midjourney-imagine-v9",
    "midjourney-imagine-v8.2",
    "midjourney-imagine-v7",
    "midjourney-imagine",
]

FALLBACK_VIDEO_MODELS = [
    "muse-video-2",
    "seedance-2.6",
    "seedance-2.6-flash",
    "kling-4.5-preview",
    "magi-2",
    "happywan",
    "MiniMax-H3",
    "MiniMax-H3-Max",
    "seedance-2.5",
    "wan3.0-video",
    "grok-imagine-video-1.5",
]

_CATALOG_CACHE: tuple[float, list[dict[str, Any]]] = (0.0, [])
_CATALOG_TTL_SECONDS = 300.0


class ModelPopError(Exception):
    """Sanitized user-facing error from ModelPop AI."""


@dataclass
class MediaResult:
    state: str  # "completed" | "running" | "failed"
    model: str = ""
    task_id: str = ""
    urls: list[str] = field(default_factory=list)
    inline_images: list[tuple[bytes, str]] = field(default_factory=list)
    message: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def format_usd(amount: float) -> str:
    text = f"{amount:.6f}".rstrip("0").rstrip(".")
    if "." not in text:
        return f"${text}.00"
    decimals = text.split(".", 1)[1]
    if len(decimals) == 1:
        text += "0"
    return f"${text}"


def extract_english_description(raw_desc: Any) -> str:
    if isinstance(raw_desc, dict):
        return str(raw_desc.get("en") or raw_desc.get("zh-CN") or next(iter(raw_desc.values()), "")).strip()
    text = str(raw_desc or "").strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return str(parsed.get("en") or parsed.get("zh-CN") or next(iter(parsed.values()), "")).strip()
        except ValueError:
            pass
    return text


def parse_strict_int(raw: Any, name: str) -> int:
    """Safely parse integer parameters from Dify (including float strings like '5.0')."""
    if isinstance(raw, bool):
        raise ValueError(f"Parameter '{name}' must be an integer.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ValueError(f"Parameter '{name}' must be a whole integer.")
        return int(raw)
    text = str(raw).strip()
    if not text:
        raise ValueError(f"Parameter '{name}' must be an integer.")
    try:
        num = float(text)
    except ValueError as exc:
        raise ValueError(f"Parameter '{name}' must be an integer.") from exc
    if not math.isfinite(num) or not num.is_integer():
        raise ValueError(f"Parameter '{name}' must be a whole integer.")
    return int(num)


def _extract_tiers(raw: str) -> list[tuple[str, str]]:
    tiers: list[tuple[str, str]] = []
    idx = 0
    for match in re.finditer(r'tier\(\s*"([^"]+)"\s*,', raw):
        if match.start() < idx:
            continue
        label = match.group(1)
        pos = match.end()
        depth = 1
        while pos < len(raw) and depth > 0:
            ch = raw[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            pos += 1
        if depth == 0:
            tiers.append((label, raw[match.end() : pos - 1].strip()))
            idx = pos
    return tiers


def _is_tier_label_disabled(
    label: str, disabled_combinations: list[dict[str, Any]] | None
) -> bool:
    if not disabled_combinations:
        return False
    tokens = {part.strip().lower() for part in label.split("·") if part.strip()}
    if not tokens:
        return False
    for combo in disabled_combinations:
        if not isinstance(combo, dict) or not combo:
            continue
        vals = [str(v).strip().lower() for v in combo.values() if str(v).strip()]
        if vals and all(v in tokens for v in vals):
            return True
    return False


def _resolve_image_unit_suffix(
    usage_schema: dict[str, Any] | None, model_name: str | None = None
) -> str:
    if isinstance(usage_schema, dict):
        images_field = usage_schema.get("images")
        if isinstance(images_field, dict):
            unit_label = images_field.get("unitLabel")
            en_unit = ""
            if isinstance(unit_label, dict):
                en_unit = str(unit_label.get("en") or "").strip()
            elif isinstance(unit_label, str):
                en_unit = unit_label.strip()
            if en_unit and "grid" in en_unit.lower():
                return f"/{en_unit}"
    if (model_name or "").strip().lower() == "midjourney-imagine":
        return "/four-image grid"
    return "/img"


def format_billing_expr_usd(
    expr: str,
    *,
    disabled_combinations: list[dict[str, Any]] | None = None,
    usage_schema: dict[str, Any] | None = None,
    model_name: str | None = None,
) -> str:
    raw = (expr or "").strip()
    if not raw:
        return "See https://modelpop.dev/pricing"
    tiers = _extract_tiers(raw)
    if not tiers:
        return raw

    ctx_threshold_k: str | None = None
    ctx_m = re.search(r"\blen\s*<=\s*(\d+)", raw)
    if ctx_m:
        thresh = int(ctx_m.group(1))
        ctx_threshold_k = f"{thresh // 1000}K" if thresh >= 1000 and thresh % 1000 == 0 else str(thresh)

    image_unit_suffix = _resolve_image_unit_suffix(usage_schema, model_name)
    parts: list[str] = []
    for label, body in tiers:
        if _is_tier_label_disabled(label, disabled_combinations):
            continue
        seg_items: list[str] = []
        # Token rates (per 1M tokens)
        token_specs = (
            ("Input", r"\bp\s*\*\s*([0-9.]+)"),
            ("Output", r"\bc\s*\*\s*([0-9.]+)"),
            ("Cache Read", r"\bcr\s*\*\s*([0-9.]+)"),
            ("Cache Write 5m", r"\bcc\s*\*\s*([0-9.]+)"),
            ("Cache Write 1h", r"\bcc1h\s*\*\s*([0-9.]+)"),
        )
        for name, pat in token_specs:
            m = re.search(pat, body)
            if m and float(m.group(1)) > 0:
                seg_items.append(f"{name} {format_usd(float(m.group(1)))}/1M")

        # Video token rates (Seedance 2.5 / 2.0)
        vt_m = re.search(r'u\("tokens"\)\s*\*\s*([0-9.]+)\s*/\s*1000000', body)
        if vt_m and float(vt_m.group(1)) > 0:
            seg_items.append(f"{format_usd(float(vt_m.group(1)))}/1M video tokens")

        # Per-second video rates (+ input_video_seconds when positive, e.g. HappyWan)
        sec_m = re.search(r'u\("seconds"\)\s*\*\s*([0-9.]+)', body)
        in_vid_m = re.search(r'u\("input_video_seconds"\)\s*\*\s*([0-9.]+)', body)
        sec_val = float(sec_m.group(1)) if sec_m else 0.0
        in_vid_val = float(in_vid_m.group(1)) if in_vid_m else 0.0
        if sec_val > 0 and in_vid_val > 0:
            if abs(sec_val - in_vid_val) < 1e-9:
                seg_items.append(f"{format_usd(sec_val)}/s (out + ref video)")
            else:
                seg_items.append(f"{format_usd(sec_val)}/s + {format_usd(in_vid_val)}/s ref video")
        elif sec_val > 0:
            seg_items.append(f"{format_usd(sec_val)}/s")
        elif in_vid_val > 0:
            seg_items.append(f"{format_usd(in_vid_val)}/s ref video")

        # Per-image / grid / extra-ref rates (skip zero-cost $0 terms)
        for key, suffix in (
            ("image_count", "/img"),
            ("images", image_unit_suffix),
            ("images_up_to_1_5k", "/img (<=1.5K)"),
            ("images_above_1_5k", "/img (>1.5K)"),
            ("input_images", "/ref img"),
            ("extra_input_images", "/extra ref img"),
            ("count", "/req"),
        ):
            im = re.search(rf'u\("{key}"\)\s*\*\s*([0-9.]+)', body)
            if im and float(im.group(1)) > 0:
                prefix = "+" if key == "extra_input_images" else ""
                seg_items.append(f"{prefix}{format_usd(float(im.group(1)))}{suffix}")

        # Fixed per-image / per-request tier (e.g. gpt-image-2.6, nano-banana-2.1, midjourney)
        fixed_m = re.search(r"fixed\(\s*([0-9.]+)\s*\)", body)
        if fixed_m and float(fixed_m.group(1)) > 0 and not seg_items:
            seg_items.append(f"{format_usd(float(fixed_m.group(1)))}{image_unit_suffix}")

        if seg_items:
            joined = ", ".join(seg_items)
            disp_label = label
            if ctx_threshold_k:
                if label.lower() == "standard":
                    disp_label = f"standard (<={ctx_threshold_k})"
                elif label.lower() == "long_context":
                    disp_label = f"long_context (>{ctx_threshold_k})"
            if disp_label.lower() == "base":
                parts.append(joined)
            else:
                parts.append(f"{disp_label}: {joined}")
    if parts:
        return "; ".join(parts)
    if disabled_combinations:
        return "See https://modelpop.dev/pricing"
    return raw


def _collect_b64_images(payload: Any) -> list[tuple[bytes, str]]:
    out: list[tuple[bytes, str]] = []
    if not isinstance(payload, dict):
        return out
    items = payload.get("data")
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        b64_val = item.get("b64_json")
        if isinstance(b64_val, str) and b64_val.strip():
            try:
                raw_bytes = base64.b64decode(b64_val.strip(), validate=True)
            except (ValueError, TypeError):
                continue
            if raw_bytes:
                mime = "image/jpeg" if raw_bytes.startswith(b"\xff\xd8\xff") else (
                    "image/webp" if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP" else "image/png"
                )
                out.append((raw_bytes, mime))
    return out


def parse_url_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw]
    else:
        items = [part.strip() for part in re.split(r"[\n,]+", str(raw))]
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _is_public_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return False
    if isinstance(addr, ipaddress.IPv4Address):
        # Block CGNAT 100.64.0.0/10
        if addr in ipaddress.ip_network("100.64.0.0/10"):
            return False
    return True


def validate_public_https_url(url: str, *, resolve_dns: bool = True) -> str:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ModelPopError("Media URLs must use public https:// addresses.")
    if parsed.username or parsed.password:
        raise ModelPopError("Media URLs must not contain embedded user info.")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(".local") or host.endswith(".internal"):
        raise ModelPopError("Media URLs must target a public host.")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if not _is_public_ip(ip_obj):
            raise ModelPopError("Media URLs cannot target private or non-routable IP addresses.")
        return cleaned
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ModelPopError(f"Unable to resolve media host {host}.") from exc
        if not infos:
            raise ModelPopError(f"Unable to resolve media host {host}.")
        for info in infos:
            ip_str = info[4][0]
            try:
                resolved = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            if not _is_public_ip(resolved):
                raise ModelPopError("Media URL host resolved to a non-public IP address.")
    return cleaned


def validate_task_id(task_id: str) -> str:
    cleaned = (task_id or "").strip()
    if not cleaned or ".." in cleaned or not TASK_ID_RE.match(cleaned):
        raise ModelPopError("Invalid task_id format.")
    return cleaned


def is_async_midjourney(model_id: str) -> bool:
    low = model_id.lower()
    return low in {
        "midjourney-imagine",
        "midjourney-imagine-fast",
        "midjourney-imagine-economy",
    }


def resolve_seedream_size(size_raw: str, resolution_raw: str, aspect_ratio_raw: str) -> str:
    clean_size = (size_raw or "").strip()
    if clean_size:
        return clean_size
    norm_res = (resolution_raw or "").strip().upper()
    if not norm_res or norm_res in {"AUTO", "4K"}:
        norm_res = "2K"
    by_ratio = SEEDREAM_SIZES.get(norm_res)
    if not by_ratio:
        norm_res = "2K"
        by_ratio = SEEDREAM_SIZES["2K"]
    ar = (aspect_ratio_raw or "").strip()
    if not ar or ar.lower() == "auto":
        return norm_res
    return by_ratio.get(ar, norm_res)


def _extract_error_message(resp: requests.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        text = (resp.text or "").strip()
        return f"HTTP {resp.status_code}: {text[:240]}" if text else f"HTTP {resp.status_code}"
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return f"HTTP {resp.status_code}: {err['message']}"
        if isinstance(err, str) and err.strip():
            return f"HTTP {resp.status_code}: {err.strip()}"
        if data.get("message"):
            return f"HTTP {resp.status_code}: {data['message']}"
    return f"HTTP {resp.status_code}"


def _collect_media_urls(payload: Any) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s.startswith("https://") and s not in seen:
                seen.add(s)
                urls.append(s)

    if not isinstance(payload, dict):
        return urls

    for key in ("url", "video_url", "image_url", "output_url", "file_url"):
        add(payload.get(key))

    for list_key in ("urls", "images", "videos", "output", "outputs", "data"):
        val = payload.get(list_key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    add(item)
                elif isinstance(item, dict):
                    for sub in ("url", "video_url", "image_url", "output_url"):
                        add(item.get(sub))
        elif isinstance(val, dict):
            for sub in ("url", "video_url", "image_url", "output_url"):
                add(val.get(sub))
            nested = val.get("output") or val.get("outputs") or val.get("urls") or val.get("data")
            if isinstance(nested, list):
                for item in nested:
                    if isinstance(item, str):
                        add(item)
                    elif isinstance(item, dict):
                        for sub in ("url", "video_url", "image_url"):
                            add(item.get(sub))

    result_obj = payload.get("result")
    if isinstance(result_obj, dict):
        for u in _collect_media_urls(result_obj):
            add(u)
    return urls


def _extract_task_id(payload: dict[str, Any]) -> str:
    for key in ("id", "task_id", "job_id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    data_obj = payload.get("data")
    if isinstance(data_obj, dict):
        for key in ("id", "task_id", "job_id"):
            val = data_obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _extract_status(payload: dict[str, Any]) -> str:
    for container in (payload, payload.get("data") if isinstance(payload.get("data"), dict) else {}):
        if not isinstance(container, dict):
            continue
        for key in ("status", "state"):
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return ""


def _extract_failure_reason(payload: dict[str, Any]) -> str:
    for container in (payload, payload.get("data") if isinstance(payload.get("data"), dict) else {}):
        if not isinstance(container, dict):
            continue
        for key in ("fail_reason", "error_message", "message"):
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        err = container.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"].strip()
        if isinstance(err, str) and err.strip():
            return err.strip()
    return "Generation failed upstream."


DEFAULT_VIDEO_DISABLED_COMBINATIONS: dict[str, list[dict[str, str]]] = {
    "minimax-h3": [{"resolution": "4k"}],
    "seedance-2.0": [
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.0-cn": [
        {"resolution": "2k", "video_input": "none"},
        {"resolution": "2k", "video_input": "video"},
    ],
    "seedance-2.0-fast": [
        {"resolution": "1080p", "video_input": "none"},
        {"resolution": "1080p", "video_input": "video"},
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.0-fast-cn": [
        {"resolution": "1080p", "video_input": "none"},
        {"resolution": "1080p", "video_input": "video"},
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.0-mini": [
        {"resolution": "1080p", "video_input": "none"},
        {"resolution": "1080p", "video_input": "video"},
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.0-mini-cn": [
        {"resolution": "1080p", "video_input": "none"},
        {"resolution": "1080p", "video_input": "video"},
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.5": [
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.5-cn": [
        {"resolution": "2k", "video_input": "none"},
        {"resolution": "2k", "video_input": "video"},
    ],
    "seedance-2.5-flash": [
        {"resolution": "480p", "video_input": "video"},
        {"resolution": "1080p", "video_input": "none"},
        {"resolution": "1080p", "video_input": "video"},
        {"resolution": "2k", "video_input": "none"},
        {"resolution": "2k", "video_input": "video"},
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
    "seedance-2.5-flash-cn": [
        {"resolution": "1080p", "video_input": "none"},
        {"resolution": "1080p", "video_input": "video"},
        {"resolution": "2k", "video_input": "none"},
        {"resolution": "2k", "video_input": "video"},
        {"resolution": "4k", "video_input": "none"},
        {"resolution": "4k", "video_input": "video"},
    ],
}


def _check_disabled_video_combination(
    model_id: str,
    resolution: str,
    has_ref_video: bool,
    disabled_combinations: list[dict[str, Any]] | None = None,
) -> None:
    res_low = (resolution or "").strip().lower()
    if not res_low:
        return
    combos = (
        disabled_combinations
        if disabled_combinations is not None
        else DEFAULT_VIDEO_DISABLED_COMBINATIONS.get(model_id.strip().lower(), [])
    )
    if not combos:
        return
    actual = {
        "resolution": res_low,
        "video_input": "video" if has_ref_video else "none",
    }
    for combo in combos:
        if not isinstance(combo, dict) or not combo:
            continue
        matched = True
        for k, v in combo.items():
            key_low = str(k).strip().lower()
            val_low = str(v).strip().lower()
            if not key_low or not val_low or actual.get(key_low) != val_low:
                matched = False
                break
        if matched:
            desc = ", ".join(f"{k}={v}" for k, v in combo.items())
            raise ModelPopError(
                f"{model_id} does not support the disabled tier combination ({desc}). "
                "Please choose an enabled resolution/reference-video tier (see https://modelpop.dev/pricing)."
            )


def build_video_payload(
    *,
    model_id: str,
    prompt: str,
    duration: int | None = None,
    resolution: str = "",
    aspect_ratio: str = "",
    generate_audio: bool | None = None,
    first_frame_url: str = "",
    last_frame_url: str = "",
    reference_image_urls: list[str] | None = None,
    reference_video_urls: list[str] | None = None,
    reference_audio_urls: list[str] | None = None,
    disabled_combinations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    clean_model = (model_id or "").strip()
    clean_prompt = (prompt or "").strip()
    if not clean_model or not clean_prompt:
        raise ModelPopError("Both 'model' and 'prompt' are required.")

    low = clean_model.lower()
    res = (resolution or "").strip()
    ratio = (aspect_ratio or "").strip()
    if ratio.lower() == "auto":
        ratio = ""
    img_url = (first_frame_url or "").strip()
    last_url = (last_frame_url or "").strip()
    refs = list(reference_image_urls or [])
    vids = list(reference_video_urls or [])
    audios = list(reference_audio_urls or [])

    for candidate in [img_url, last_url, *refs, *vids, *audios]:
        if candidate and not candidate.lower().startswith("https://"):
            raise ModelPopError("All media reference inputs must be public https:// URLs.")

    body: dict[str, Any] = {"model": clean_model, "prompt": clean_prompt}
    _check_disabled_video_combination(clean_model, res, bool(vids), disabled_combinations)

    if low in {"seedance-2.6", "seedance-2.6-flash"}:
        is_flash = low == "seedance-2.6-flash"
        max_imgs, max_vids, max_auds = (10, 5, 5) if is_flash else (30, 10, 10)
        if duration is not None:
            if duration < 4 or duration > 30:
                raise ModelPopError(f"{clean_model} requires an integer duration between 4 and 30 seconds.")
            body["duration"] = duration
            body["seconds"] = str(duration)
        if generate_audio is False:
            raise ModelPopError(f"{clean_model} always generates native audio (generate_audio=false is unsupported).")
        norm_res = (res or "720p").lower()
        allowed = {"720p", "1080p"} if is_flash else {"720p", "1080p", "4k"}
        if norm_res not in allowed:
            raise ModelPopError(f"{clean_model} supports {', '.join(sorted(allowed))} only (got {res!r}).")
        body["resolution"] = norm_res
        if ratio:
            body["aspect_ratio"] = ratio
        if last_url and not img_url:
            raise ModelPopError(f"{clean_model} requires first_frame_url whenever last_frame_url is set.")
        if last_url and refs:
            raise ModelPopError(f"{clean_model} does not allow mixing first/last frame with reference images.")
        if last_url and vids:
            raise ModelPopError(f"{clean_model} does not allow mixing first/last frame with reference videos.")
        if len(vids) > max_vids:
            raise ModelPopError(f"{clean_model} supports at most {max_vids} reference videos.")
        if len(audios) > max_auds:
            raise ModelPopError(f"{clean_model} supports at most {max_auds} reference audios.")
        if last_url:
            body["first_frame"] = img_url
            body["last_frame"] = last_url
        elif img_url or refs:
            all_imgs = parse_url_list([img_url, *refs])
            if len(all_imgs) > max_imgs:
                raise ModelPopError(f"{clean_model} supports at most {max_imgs} reference images.")
            if all_imgs:
                body["images"] = all_imgs
        if vids:
            body["videos"] = vids
        if audios:
            body["audios"] = audios
        return body

    if "kling-4.5" in low or "kling4.5" in low:
        if len(clean_prompt) > 2500:
            raise ModelPopError("kling-4.5-preview prompt must be at most 2500 characters.")
        if duration is not None:
            if duration < 4 or duration > 45:
                raise ModelPopError("kling-4.5-preview requires an integer duration between 4 and 45 seconds.")
            body["duration"] = duration
            body["seconds"] = str(duration)
        if generate_audio is False:
            raise ModelPopError("kling-4.5-preview always generates native stereo audio.")
        if vids or audios:
            raise ModelPopError("kling-4.5-preview does not support reference video or audio inputs.")
        if res and res.lower() != "1080p":
            raise ModelPopError(f"kling-4.5-preview supports 1080P resolution only (got {res!r}).")
        body["resolution"] = "1080P"
        if ratio:
            body["aspect_ratio"] = ratio
        if last_url and not img_url:
            raise ModelPopError("kling-4.5-preview requires first_frame_url when last_frame_url is set.")
        start_img, end_img = img_url, last_url
        for u in refs:
            if u in {start_img, end_img}:
                continue
            if not start_img:
                start_img = u
            elif not end_img:
                end_img = u
            else:
                raise ModelPopError("kling-4.5-preview supports at most 2 images (start frame + end frame).")
        if start_img:
            body["start_image_url"] = start_img
        if end_img:
            body["end_image_url"] = end_img
        return body

    if "muse-video-2" in low:
        if duration is not None:
            if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 30:
                raise ModelPopError("muse-video-2 requires an integer duration between 4 and 30 seconds.")
            body["duration"] = duration
            body["seconds"] = str(duration)
        if res and res.upper() != "720P":
            raise ModelPopError("muse-video-2 supports 720P resolution only.")
        if ratio and ratio.lower() != "adaptive":
            if ratio not in {"16:9", "9:16", "1:1", "4:3", "3:4", "21:9"}:
                raise ModelPopError(
                    f"muse-video-2 supports aspect ratios 16:9, 9:16, 1:1, 4:3, 3:4, or 21:9 (got {ratio!r}; 9:21 is not supported)."
                )
        body["resolution"] = "720P"
        if ratio and ratio.lower() != "adaptive":
            body["aspect_ratio"] = ratio
        if last_url and not img_url:
            raise ModelPopError("muse-video-2 requires first_frame_url when last_frame_url is set.")
        if last_url and generate_audio is False:
            raise ModelPopError(
                "muse-video-2 requires generate_audio=true when last_frame_url is set (silent first+last frame is not supported)."
            )
        if generate_audio is not None:
            body["generate_audio"] = generate_audio
        elif last_url:
            body["generate_audio"] = True
        if len(refs) > 20:
            raise ModelPopError("muse-video-2 supports at most 20 reference images.")
        if len(vids) > 5:
            raise ModelPopError("muse-video-2 supports at most 5 reference videos.")
        if len(audios) > 5:
            raise ModelPopError("muse-video-2 supports at most 5 reference audios.")
        if img_url:
            body["first_frame"] = img_url
        if last_url:
            body["last_frame"] = last_url
        if refs:
            body["images"] = refs
        if vids:
            body["videos"] = vids
        if audios:
            body["audios"] = audios
        return body

    if "magi-2" in low:
        if duration is not None:
            if duration < 4 or duration > 30:
                raise ModelPopError("magi-2 requires an integer duration between 4 and 30 seconds.")
            body["duration"] = duration
            body["seconds"] = str(duration)
        if len(vids) > 5:
            raise ModelPopError("magi-2 supports at most 5 reference videos.")
        if len(audios) > 5:
            raise ModelPopError("magi-2 supports at most 5 reference audios.")
        body["resolution"] = res.upper() if res else "1080P"
        if ratio:
            body["ratio"] = ratio
        if generate_audio is not None:
            body["generate_audio"] = generate_audio
        if img_url or last_url:
            imgs: list[dict[str, str]] = []
            if img_url:
                imgs.append({"url": img_url, "role": "first_frame"})
            if last_url:
                imgs.append({"url": last_url, "role": "last_frame"})
            for u in refs:
                if len(imgs) >= 10:
                    break
                imgs.append({"url": u, "role": "reference_image"})
            body["images"] = imgs
        elif refs:
            body["images"] = refs[:10]
        if vids:
            body["videos"] = vids
        if audios:
            body["audios"] = audios
        return body

    if "happywan" in low:
        if duration is not None:
            if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 45:
                raise ModelPopError("happywan requires an integer duration between 4 and 45 seconds.")
            body["duration"] = duration
            body["seconds"] = str(duration)
        if res:
            norm_res = res.upper()
            if norm_res not in {"480P", "720P", "1080P"}:
                raise ModelPopError(f"happywan supports 480P, 720P, or 1080P resolution only (got {res!r}).")
            body["resolution"] = norm_res
        if last_url and not img_url:
            raise ModelPopError("happywan requires first_frame_url whenever last_frame_url is set.")
        unique_refs = parse_url_list(refs)
        frame_urls = {u for u in (img_url, last_url) if u}
        if frame_urls:
            if vids or audios:
                raise ModelPopError("happywan cannot mix first/last frame with reference videos or audios.")
            extra_refs = [u for u in unique_refs if u not in frame_urls]
            if extra_refs:
                raise ModelPopError(
                    "happywan cannot mix first/last frame with different reference image URLs. "
                    "Use either first/last frames OR reference_image_urls."
                )
        elif len(unique_refs) > 50:
            raise ModelPopError("happywan supports at most 50 reference images.")
        if ratio:
            body["ratio"] = ratio
        if generate_audio is not None:
            body["audio"] = generate_audio
        if img_url:
            body["first_frame"] = img_url
        if last_url:
            body["last_frame"] = last_url
        if not frame_urls:
            if unique_refs:
                body["reference_images"] = unique_refs
            if vids:
                body["videos"] = vids
            if audios:
                body["audios"] = audios
        return body

    if "seedance" in low:
        max_dur = 12 if ("1.5" in low or "1.0" in low) else (15 if "2.0" in low else 30)
        if duration is not None:
            if isinstance(duration, bool) or not isinstance(duration, int) or (duration != -1 and (duration < 4 or duration > max_dur)):
                raise ModelPopError(
                    f"{clean_model} requires an integer duration between 4 and {max_dur} seconds (or -1 for auto)."
                )
            body["duration"] = duration
            body["seconds"] = str(duration)
        if last_url and not img_url:
            raise ModelPopError(f"{clean_model} requires first_frame_url whenever last_frame_url is set.")
        if last_url and (vids or audios):
            raise ModelPopError(f"{clean_model} does not allow mixing first/last frame with reference videos/audios.")
        if len(vids) > 3:
            raise ModelPopError(f"{clean_model} supports at most 3 reference videos.")
        if len(audios) > 3:
            raise ModelPopError(f"{clean_model} supports at most 3 reference audios.")
        meta: dict[str, Any] = {}
        if res:
            body["resolution"] = res.lower()
            meta["resolution"] = res.lower()
        if ratio:
            body["aspect_ratio"] = ratio
            meta["ratio"] = ratio
        if generate_audio is not None:
            body["generate_audio"] = generate_audio
            meta["generate_audio"] = generate_audio
        # Never send input_reference alongside metadata.content or multi-image arrays.
        if last_url:
            content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": img_url}, "role": "first_frame"},
                {"type": "image_url", "image_url": {"url": last_url}, "role": "last_frame"},
            ]
            frame_urls = {img_url, last_url}
            for u in parse_url_list(refs):
                if u not in frame_urls:
                    content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})
            meta["content"] = content
        elif img_url or refs:
            all_imgs = parse_url_list([img_url, *refs])
            if len(all_imgs) == 1:
                body["input_reference"] = all_imgs[0]
                body["images"] = all_imgs
            elif len(all_imgs) > 1:
                body["images"] = all_imgs
        if vids:
            body["videos"] = vids
        if audios:
            body["audio_urls"] = audios
            aud_items = [{"type": "audio_url", "audio_url": {"url": u}, "role": "reference_audio"} for u in audios]
            meta["content"] = [*meta.get("content", []), *aud_items]
        if meta:
            body["metadata"] = meta
        return body

    if "minimax-h3" in low:
        is_h3_max = "h3-max" in low or "h3_max" in low
        max_dur = 30 if is_h3_max else 15
        if not is_h3_max and vids:
            raise ModelPopError("MiniMax-H3 does not support reference video_urls (use MiniMax-H3-Max).")
        if duration is not None:
            if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > max_dur:
                raise ModelPopError(f"{clean_model} requires an integer duration between 4 and {max_dur} seconds.")
            body["duration"] = duration
            body["seconds"] = str(duration)
        meta = {}
        if res:
            norm_res = res.upper()
            allowed_h3_res = {"768P", "1080P", "2K", "4K"} if is_h3_max else {"768P", "1080P", "2K"}
            if norm_res not in allowed_h3_res:
                hint = " (use MiniMax-H3-Max for 4K)" if not is_h3_max and norm_res == "4K" else ""
                raise ModelPopError(f"{clean_model} supports {', '.join(sorted(allowed_h3_res))} only{hint} (got {res!r}).")
            body["resolution"] = norm_res
        if ratio:
            body["ratio"] = ratio
            meta["ratio"] = ratio
        if img_url and not last_url and not refs and not vids and not audios:
            body["input_reference"] = img_url
        elif img_url or last_url or refs or vids or audios:
            content = []
            img_count = 0
            if img_url:
                content.append({"type": "image_url", "image_url": {"url": img_url}, "role": "first_frame"})
                img_count += 1
            if last_url and img_count < 9:
                content.append({"type": "image_url", "image_url": {"url": last_url}, "role": "last_frame"})
                img_count += 1
            for u in refs:
                if img_count >= 9:
                    break
                content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})
                img_count += 1
            for u in vids:
                content.append({"type": "video_url", "video_url": {"url": u}})
            for u in audios:
                content.append({"type": "audio_url", "audio_url": {"url": u}, "role": "reference_audio"})
            meta["content"] = content
        if meta:
            body["metadata"] = meta
        return body

    if "wan3" in low or "wan-3" in low:
        if (img_url or last_url) and (refs or vids or audios):
            raise ModelPopError("wan3.0-video does not allow mixing first/last frames with reference media.")
        if last_url and not img_url:
            raise ModelPopError("wan3.0-video requires first_frame_url when last_frame_url is set.")
        if len(vids) > 5 or len(audios) > 5:
            raise ModelPopError("wan3.0-video supports at most 5 reference videos and 5 reference audios.")
        if duration is not None and duration != 0:
            body["duration"] = duration
            body["seconds"] = str(duration)
        if res:
            body["resolution"] = res.upper()
        if ratio:
            body["ratio"] = ratio
        if generate_audio is not None:
            body["audio"] = generate_audio
        if img_url and not last_url and not refs and not vids and not audios:
            body["input_reference"] = img_url
        elif img_url or last_url or refs or vids or audios:
            all_imgs: list[str] = []
            media: list[dict[str, str]] = []
            if img_url:
                all_imgs.append(img_url)
                media.append({"type": "first_frame", "url": img_url})
            if last_url:
                all_imgs.append(last_url)
                media.append({"type": "last_frame", "url": last_url})
            for u in refs:
                all_imgs.append(u)
                media.append({"type": "reference_image", "url": u})
            for u in vids:
                media.append({"type": "reference_video", "url": u})
            for u in audios:
                media.append({"type": "reference_audio", "url": u})
            if all_imgs:
                body["images"] = all_imgs
            if vids:
                body["video_urls"] = vids
            if audios:
                body["audio_urls"] = audios
            body["metadata"] = {"input": {"media": media}}
        return body

    if "grok" in low and (vids or audios):
        raise ModelPopError("Grok Imagine Video does not support reference video or audio inputs.")
    if duration is not None and duration > 0:
        body["duration"] = duration
        body["seconds"] = str(duration)
    if res:
        body["resolution"] = res
    if ratio:
        body["aspect_ratio"] = ratio
    if generate_audio is not None:
        body["generate_audio"] = generate_audio
    all_imgs = parse_url_list([img_url, last_url, *refs])
    if img_url and last_url and not refs:
        body["image"] = img_url
        body["last_frame"] = last_url
    elif len(all_imgs) == 1:
        body["input_reference"] = all_imgs[0]
        body["image"] = all_imgs[0]
    elif len(all_imgs) > 1:
        body["images"] = all_imgs
    if vids:
        body["videos"] = vids
    if audios:
        body["audios"] = audios
    return body


class ModelPopClient:
    """Thin, retry-safe, SSRF-hardened client for ModelPop AI (https://modelpop.dev)."""

    def __init__(self, bearer_value: str = "", *, base_url: str = BASE_URL) -> None:
        self._base_url = base_url.rstrip("/")
        headers = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        cleaned = (bearer_value or "").strip()
        if cleaned:
            headers["Authorization"] = f"Bearer {cleaned}"
        self._headers = headers

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 60.0,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        headers = dict(self._headers)
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        if extra_headers:
            headers.update(extra_headers)

        last_err: str = "Request failed."
        for attempt in range(1, max_attempts + 1):
            try:
                resp = requests.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=timeout,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                last_err = f"Network error calling ModelPop AI: {exc.__class__.__name__}"
                if attempt < max_attempts:
                    time.sleep(min(1.5 * attempt, 4.0))
                    continue
                raise ModelPopError(last_err) from None

            if 200 <= resp.status_code < 300:
                try:
                    data = resp.json()
                except ValueError as exc:
                    last_err = "Invalid JSON response from ModelPop AI."
                    if attempt < max_attempts:
                        time.sleep(min(1.5 * attempt, 4.0))
                        continue
                    raise ModelPopError(last_err) from exc
                return data if isinstance(data, dict) else {"data": data}

            msg = _extract_error_message(resp)
            if resp.status_code in RETRYABLE_STATUSES and attempt < max_attempts:
                time.sleep(min(2.0 * attempt, 5.0))
                continue
            raise ModelPopError(msg)

        raise ModelPopError(last_err)

    def verify_access(self) -> None:
        self._request_json("GET", "/v1/models", timeout=20.0, max_attempts=2)

    @classmethod
    def fetch_public_catalog(cls, *, force: bool = False) -> list[dict[str, Any]]:
        global _CATALOG_CACHE
        cached_at, cached_items = _CATALOG_CACHE
        if not force and cached_items and (time.monotonic() - cached_at) < _CATALOG_TTL_SECONDS:
            return cached_items
        try:
            resp = requests.get(
                f"{BASE_URL}/api/pricing",
                headers={"Accept": "application/json", "User-Agent": USER_AGENT},
                timeout=15.0,
            )
            if resp.status_code != 200:
                return cached_items
            payload = resp.json()
            raw_models = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(raw_models, list):
                return cached_items
            items = [m for m in raw_models if isinstance(m, dict) and m.get("model_name")]
            _CATALOG_CACHE = (time.monotonic(), items)
            return items
        except (requests.RequestException, ValueError):
            return cached_items

    @classmethod
    def list_model_ids(cls, modality: str) -> list[str]:
        want = modality.strip().lower()
        catalog = cls.fetch_public_catalog()
        matched: list[str] = []
        for entry in catalog:
            name = str(entry.get("model_name") or "").strip()
            if not name:
                continue
            endpoints = [str(e).lower() for e in (entry.get("supported_endpoint_types") or [])]
            tags = str(entry.get("tags") or "").lower()
            desc = str(entry.get("description") or "").lower()
            is_video = any(k in endpoints for k in ("video", "videos")) or "video" in tags or any(
                prefix in name.lower()
                for prefix in ("muse-video", "seedance", "kling", "magi-2", "happywan", "minimax-h3", "wan3", "grok-imagine-video")
            )
            is_image = (
                not is_video
                and (
                    any(k in endpoints for k in ("image", "images", "midjourney"))
                    or "image" in tags
                    or any(prefix in name.lower() for prefix in ("nano-banana", "gpt-image", "seedream", "midjourney"))
                )
            )
            if want == "video" and is_video:
                matched.append(name)
            elif want == "image" and is_image:
                matched.append(name)
            elif want == "text" and not is_video and not is_image:
                matched.append(name)
            elif want == "all":
                matched.append(name)
        if matched:
            return matched
        if want == "image":
            return list(FALLBACK_IMAGE_MODELS)
        if want == "video":
            return list(FALLBACK_VIDEO_MODELS)
        return list(FALLBACK_IMAGE_MODELS) + list(FALLBACK_VIDEO_MODELS)

    @staticmethod
    def download_public_media(
        url: str,
        *,
        resolve_dns: bool = True,
        max_redirects: int = 3,
    ) -> tuple[bytes, str]:
        """Download a public HTTPS media asset WITHOUT forwarding ModelPop Authorization headers.

        Follows up to `max_redirects` (default 3) HTTP 3xx hops, re-validating every target URL
        against SSRF public-HTTPS rules before issuing the next request.
        """
        current_url = validate_public_https_url(url, resolve_dns=resolve_dns)
        resp: requests.Response | None = None
        for hop in range(max_redirects + 1):
            try:
                resp = requests.get(
                    current_url,
                    headers={"User-Agent": USER_AGENT, "Accept": "image/*,video/*,*/*;q=0.8"},
                    timeout=30.0,
                    stream=True,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                raise ModelPopError(f"Failed downloading media URL: {exc.__class__.__name__}") from None

            if resp.status_code in {301, 302, 303, 307, 308}:
                location = (resp.headers.get("Location") or "").strip()
                resp.close()
                if not location:
                    raise ModelPopError(f"Media URL returned HTTP {resp.status_code} without Location header.")
                if hop >= max_redirects:
                    raise ModelPopError("Media URL exceeded maximum redirect limit (3).")
                current_url = validate_public_https_url(
                    urljoin(current_url, location),
                    resolve_dns=resolve_dns,
                )
                continue
            break

        assert resp is not None
        if resp.status_code < 200 or resp.status_code >= 300:
            code = resp.status_code
            resp.close()
            raise ModelPopError(f"Media URL returned HTTP {code}.")

        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ModelPopError("Media file exceeds 15 MiB plugin transfer limit.")
                chunks.append(chunk)
        finally:
            resp.close()
        data = b"".join(chunks)
        if not data:
            raise ModelPopError("Media URL returned an empty body.")
        mime = (resp.headers.get("Content-Type") or "application/octet-stream").split(";")[0].strip().lower()
        return data, mime

    def generate_image(
        self,
        *,
        model_id: str,
        prompt: str,
        resolution: str = "",
        aspect_ratio: str = "",
        size: str = "",
        n: int = 1,
        reference_image_urls: list[str] | None = None,
        reference_image_files: list[tuple[str, bytes, str]] | None = None,
        wait_seconds: int = 300,
        resolve_dns: bool = True,
    ) -> MediaResult:
        clean_model = (model_id or "").strip()
        clean_prompt = (prompt or "").strip()
        if not clean_model or not clean_prompt:
            raise ModelPopError("Both 'model' and 'prompt' are required.")

        low = clean_model.lower()
        res = "" if (resolution or "").strip().lower() == "auto" else (resolution or "").strip()
        ar = "" if (aspect_ratio or "").strip().lower() == "auto" else (aspect_ratio or "").strip()
        clean_size = (size or "").strip()
        refs = list(reference_image_urls or [])
        uploaded_files = list(reference_image_files or [])
        total_refs = len(refs) + len(uploaded_files)

        is_async_mj = is_async_midjourney(clean_model)
        is_sync_mj = low.startswith("midjourney-imagine-") and not is_async_mj
        is_mj = is_async_mj or is_sync_mj
        is_seedream = "seedream" in low
        is_unified_clarity = low.startswith("gpt-image-2") or low.startswith("nano-banana")

        def _inspect_mj_flag(text: str, names: tuple[str, ...]) -> tuple[bool, bool]:
            present = False
            active = False
            for tok in re.split(r"[\s,;]+", text or ""):
                tok_low = tok.lower()
                for name in names:
                    prefix = f"--{name}"
                    if tok_low == prefix:
                        present = True
                        active = True
                    elif tok_low.startswith(prefix + "="):
                        present = True
                        active = tok_low[len(prefix) + 1 :].strip() not in ("false", "0", "no", "off")
            return present, active

        def _has_active_mj_flag(text: str, names: tuple[str, ...]) -> bool:
            return _inspect_mj_flag(text, names)[1]

        def _infer_mj_ar(w: int, h: int) -> str:
            if w <= 0 or h <= 0 or w == h:
                return ""
            ratio = w / h
            for label, target in (
                ("16:9", 16 / 9),
                ("9:16", 9 / 16),
                ("21:9", 21 / 9),
                ("9:21", 9 / 21),
                ("3:2", 3 / 2),
                ("2:3", 2 / 3),
                ("4:3", 4 / 3),
                ("3:4", 3 / 4),
                ("5:4", 5 / 4),
                ("4:5", 4 / 5),
            ):
                if abs(ratio - target) / target <= 0.025:
                    return label
            g = math.gcd(w, h) or 1
            return f"{w // g}:{h // g}"

        m_dim = MJ_SIZE_DIMS_RE.match(clean_size) if clean_size else None
        size_w = int(m_dim.group(1)) if m_dim else 0
        size_h = int(m_dim.group(2)) if m_dim else 0
        size_max_side = max(size_w, size_h)

        if is_sync_mj and n not in (1, 4):
            raise ModelPopError(
                f"{clean_model} returns 4 standalone PNGs per call; omit n or set n=1 / n=4 (rejected at $0)."
            )

        if low == "midjourney-imagine-v7":
            bad: list[str] = []
            if _has_active_mj_flag(clean_prompt, ("hd",)):
                bad.append("--hd")
            if _has_active_mj_flag(clean_prompt, ("4k", "uhd")):
                bad.append("--4k")
            for flag, pat in MJ_V7_FORBIDDEN:
                if flag != "--hd" and pat.search(clean_prompt):
                    bad.append(flag)
            if res.upper() in ("2K", "4K") and "--hd" not in bad:
                bad.append(f"--hd (resolution={res.upper()})")
            if size_max_side >= 1800 and "--hd" not in bad:
                bad.append(f"--hd (size={clean_size})")
            if bad:
                raise ModelPopError(
                    f"midjourney-imagine-v7 does not support {', '.join(bad)} (rejected before execution). "
                    "Remove unsupported flags or switch to midjourney-imagine-v9 or midjourney-imagine-v8.2."
                )

        if low in ("midjourney-imagine-v9", "midjourney-imagine-v8.2"):
            bad_4k = (
                res.upper() == "4K"
                or _has_active_mj_flag(clean_prompt, ("4k", "uhd"))
                or "4k" in clean_size.lower()
                or "uhd" in clean_size.lower()
                or size_max_side >= 3200
            )
            if bad_4k:
                raise ModelPopError(
                    f"{clean_model} supports 1K (default) and native 2K (--hd) only; 4K (>=3200px) is not supported (rejected at $0)."
                )
            hd_present, hd_active = _inspect_mj_flag(clean_prompt, ("hd",))
            if res.upper() == "1K" and (size_max_side >= 1800 or hd_active):
                raise ModelPopError(f"{clean_model} has conflicting resolution (1K) and 2K/--hd parameters.")
            if (res.upper() == "2K" or (1800 <= size_max_side < 3200)) and hd_present and not hd_active:
                raise ModelPopError(f"{clean_model} has conflicting resolution/size (2K) and disabled --hd flag.")

        if is_async_mj and total_refs > 0:
            raise ModelPopError(
                f"Async {clean_model} (/generations) does not support reference images. "
                "Use midjourney-imagine-v9 or midjourney-imagine-v8.2 for reference images."
            )
        if (is_sync_mj or is_seedream) and uploaded_files:
            raise ModelPopError(
                f"{clean_model} requires public https:// reference_image_urls rather than raw uploaded file blobs."
            )
        if is_sync_mj:
            max_mj_refs = 4
            if len(refs) > max_mj_refs:
                raise ModelPopError(f"{clean_model} supports at most {max_mj_refs} reference image URL(s).")
        if is_seedream and n != 1:
            raise ModelPopError(f"{clean_model} requires n=1.")

        idem_key = f"dify-img-{uuid.uuid4()}"

        # Unified-clarity & OpenAI-compatible image edits require multipart/form-data on /v1/images/edits
        if not is_mj and not is_seedream and total_refs > 0:
            if total_refs > MAX_REF_IMAGES:
                raise ModelPopError(f"At most {MAX_REF_IMAGES} reference images are supported per request.")
            files_param: list[tuple[str, tuple[str, bytes, str]]] = []
            field_name = "image[]" if total_refs > 1 else "image"
            for fname, img_bytes, img_mime in uploaded_files:
                safe_mime = img_mime if (img_mime or "").startswith("image/") else "image/png"
                files_param.append((field_name, (fname or "reference.png", img_bytes, safe_mime)))
            for idx, ref_url in enumerate(refs, start=len(uploaded_files) + 1):
                img_bytes, img_mime = self.download_public_media(ref_url, resolve_dns=resolve_dns)
                if not img_mime.startswith("image/"):
                    img_mime = "image/png"
                ext = "jpg" if "jpeg" in img_mime else ("webp" if "webp" in img_mime else "png")
                files_param.append((field_name, (f"reference-{idx}.{ext}", img_bytes, img_mime)))

            form_data: dict[str, str] = {"model": clean_model, "prompt": clean_prompt, "n": str(max(1, min(4, n)))}
            if clean_size:
                form_data["size"] = clean_size
            if ar:
                form_data["aspect_ratio"] = ar
            if res:
                form_data["resolution"] = res
                if is_unified_clarity:
                    form_data["imageSize"] = res
                    form_data["quality"] = res

            headers = dict(self._headers)
            headers["Idempotency-Key"] = idem_key
            last_edit_err = "Image edit request failed."
            data: dict[str, Any] = {}
            for attempt in range(1, 4):
                try:
                    resp = requests.post(
                        f"{self._base_url}/v1/images/edits",
                        headers=headers,
                        data=form_data,
                        files=files_param,
                        timeout=180.0,
                        allow_redirects=False,
                    )
                except requests.RequestException as exc:
                    last_edit_err = f"Image edit request failed: {exc.__class__.__name__}"
                    if attempt < 3:
                        time.sleep(min(1.5 * attempt, 4.0))
                        continue
                    raise ModelPopError(last_edit_err) from None
                if 200 <= resp.status_code < 300:
                    data = resp.json() if resp.content else {}
                    return MediaResult(
                        state="completed",
                        model=clean_model,
                        urls=_collect_media_urls(data),
                        inline_images=_collect_b64_images(data),
                        raw=data,
                    )
                msg = _extract_error_message(resp)
                if resp.status_code in RETRYABLE_STATUSES and attempt < 3:
                    time.sleep(min(2.0 * attempt, 5.0))
                    continue
                raise ModelPopError(msg)
            raise ModelPopError(last_edit_err)

        effective_prompt = clean_prompt
        if is_mj:
            eff_ar = ar or _infer_mj_ar(size_w, size_h)
            if eff_ar and not MJ_AR_FLAG_RE.search(effective_prompt):
                effective_prompt += f" --ar {eff_ar}"
            if (
                is_sync_mj
                and low != "midjourney-imagine-v7"
                and (res.upper() == "2K" or (1800 <= size_max_side < 3200))
                and not _has_active_mj_flag(effective_prompt, ("hd",))
            ):
                effective_prompt += " --hd"

        body: dict[str, Any] = {"model": clean_model, "prompt": effective_prompt}
        endpoint = "/generations" if is_async_mj else ("/v1/images/edits" if (not is_mj and refs) else "/v1/images/generations")

        if is_seedream:
            body["size"] = resolve_seedream_size(clean_size, res, ar)
            body["n"] = 1
            if len(refs) == 1:
                body["image"] = validate_public_https_url(refs[0], resolve_dns=resolve_dns)
            elif len(refs) > 1:
                body["image"] = [validate_public_https_url(u, resolve_dns=resolve_dns) for u in refs]
        elif is_async_mj:
            body["n"] = 1
        elif is_sync_mj:
            if len(refs) == 1:
                body["image"] = validate_public_https_url(refs[0], resolve_dns=resolve_dns)
            elif len(refs) > 1:
                body["images"] = [validate_public_https_url(u, resolve_dns=resolve_dns) for u in refs]
        else:
            body["n"] = max(1, min(4, n))
            if clean_size:
                body["size"] = clean_size
            if ar:
                body["aspect_ratio"] = ar
            if res:
                body["resolution"] = res
                if is_unified_clarity:
                    body["imageSize"] = res
                    body["quality"] = res

        timeout = 300.0 if is_sync_mj else 180.0
        data = self._request_json(
            "POST",
            endpoint,
            json_body=body,
            extra_headers={"Idempotency-Key": idem_key},
            timeout=timeout,
            max_attempts=3,
        )
        urls = _collect_media_urls(data)
        inline_images = _collect_b64_images(data)
        if (urls or inline_images) and not is_async_mj:
            return MediaResult(
                state="completed",
                model=clean_model,
                urls=urls,
                inline_images=inline_images,
                raw=data,
            )

        task_id = _extract_task_id(data)
        if task_id:
            if wait_seconds > 0:
                return self.poll_task(task_id=task_id, task_type="image", wait_seconds=wait_seconds, model_hint=clean_model)
            return MediaResult(state="running", model=clean_model, task_id=task_id, raw=data)
        return MediaResult(state="completed", model=clean_model, urls=urls, inline_images=inline_images, raw=data)

    def submit_video(
        self,
        *,
        model_id: str,
        prompt: str,
        duration: int | None = None,
        resolution: str = "",
        aspect_ratio: str = "",
        generate_audio: bool | None = None,
        first_frame_url: str = "",
        last_frame_url: str = "",
        reference_image_urls: list[str] | None = None,
        reference_video_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        wait_seconds: int = 540,
    ) -> MediaResult:
        body = build_video_payload(
            model_id=model_id,
            prompt=prompt,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            generate_audio=generate_audio,
            first_frame_url=first_frame_url,
            last_frame_url=last_frame_url,
            reference_image_urls=reference_image_urls,
            reference_video_urls=reference_video_urls,
            reference_audio_urls=reference_audio_urls,
        )
        idem_key = f"dify-vid-{uuid.uuid4()}"
        data = self._request_json(
            "POST",
            "/v1/videos",
            json_body=body,
            extra_headers={"Idempotency-Key": idem_key},
            timeout=60.0,
            max_attempts=3,
        )
        task_id = _extract_task_id(data)
        urls = _collect_media_urls(data)
        if urls and not task_id:
            return MediaResult(state="completed", model=model_id, urls=urls, raw=data)
        if not task_id:
            raise ModelPopError("Video API did not return a task_id.")
        if wait_seconds > 0:
            return self.poll_task(task_id=task_id, task_type="video", wait_seconds=wait_seconds, model_hint=model_id)
        return MediaResult(state="running", model=model_id, task_id=task_id, raw=data)

    def get_task_once(self, *, task_id: str, task_type: str = "auto", model_hint: str = "") -> MediaResult:
        safe_id = validate_task_id(task_id)
        escaped = quote(safe_id, safe="")
        kind = (task_type or "auto").strip().lower()

        if kind in {"image", "generation"}:
            data = self._request_json("GET", f"/generations/{escaped}", timeout=30.0, max_attempts=3)
        elif kind == "video":
            data = self._request_json("GET", f"/v1/videos/{escaped}", timeout=30.0, max_attempts=3)
        else:
            try:
                data = self._request_json("GET", f"/v1/videos/{escaped}", timeout=30.0, max_attempts=2)
            except ModelPopError:
                data = self._request_json("GET", f"/generations/{escaped}", timeout=30.0, max_attempts=2)

        status = _extract_status(data)
        urls = _collect_media_urls(data)
        if status in TERMINAL_FAIL:
            return MediaResult(
                state="failed",
                model=model_hint,
                task_id=safe_id,
                message=_extract_failure_reason(data),
                raw=data,
            )
        if status in TERMINAL_OK or urls:
            return MediaResult(state="completed", model=model_hint, task_id=safe_id, urls=urls, raw=data)
        return MediaResult(state="running", model=model_hint, task_id=safe_id, raw=data)

    def poll_task(
        self,
        *,
        task_id: str,
        task_type: str = "auto",
        wait_seconds: int = 300,
        poll_interval: float = 8.0,
        model_hint: str = "",
    ) -> MediaResult:
        safe_id = validate_task_id(task_id)
        deadline = time.monotonic() + max(0, wait_seconds)
        while True:
            try:
                result = self.get_task_once(task_id=safe_id, task_type=task_type, model_hint=model_hint)
            except ModelPopError as exc:
                raise ModelPopError(
                    f"Polling task {safe_id} failed ({exc}). "
                    f"Your job may still be running — call get_task with task_id='{safe_id}' instead of resubmitting."
                ) from None
            if result.state in {"completed", "failed"}:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return result
            time.sleep(min(poll_interval, remaining))
