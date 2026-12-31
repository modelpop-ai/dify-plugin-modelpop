from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import requests

from tools._client import (
    ModelPopClient,
    ModelPopError,
    build_video_payload,
    extract_english_description,
    format_billing_expr_usd,
    parse_strict_int,
    parse_url_list,
    resolve_seedream_size,
    validate_public_https_url,
    validate_task_id,
)


def _mock_response(
    status_code: int = 200,
    json_data: Any = None,
    content: bytes = b"",
    headers: dict[str, str] | None = None,
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.headers = headers or {"Content-Type": "application/json"}
    if json_data is not None:
        raw = json.dumps(json_data).encode("utf-8")
        resp.content = raw
        resp.text = raw.decode("utf-8")
        resp.json.return_value = json_data
    else:
        resp.content = content
        resp.text = content.decode("utf-8", errors="ignore")
        resp.json.side_effect = ValueError("not json")
        resp.iter_content.return_value = [content] if content else []
    return resp


class TestWireContracts(unittest.TestCase):
    def test_muse_video_2_payload_and_guards(self) -> None:
        body = build_video_payload(
            model_id="muse-video-2",
            prompt="Neon rain street",
            duration=6,
            resolution="720P",
            aspect_ratio="16:9",
            generate_audio=True,
            first_frame_url="https://cdn.example.com/a.png",
            last_frame_url="https://cdn.example.com/b.png",
            reference_image_urls=["https://cdn.example.com/ref1.png"],
            reference_video_urls=["https://cdn.example.com/v1.mp4"],
            reference_audio_urls=["https://cdn.example.com/a1.mp3"],
        )
        self.assertEqual(body["model"], "muse-video-2")
        self.assertEqual(body["duration"], 6)
        self.assertEqual(body["seconds"], "6")
        self.assertEqual(body["resolution"], "720P")
        self.assertEqual(body["first_frame"], "https://cdn.example.com/a.png")
        self.assertEqual(body["last_frame"], "https://cdn.example.com/b.png")
        self.assertEqual(body["images"], ["https://cdn.example.com/ref1.png"])
        self.assertEqual(body["videos"], ["https://cdn.example.com/v1.mp4"])
        self.assertEqual(body["audios"], ["https://cdn.example.com/a1.mp3"])
        self.assertTrue(body["generate_audio"])

        with self.assertRaises(ModelPopError):
            build_video_payload(model_id="muse-video-2", prompt="test", resolution="1080P")
        with self.assertRaises(ModelPopError):
            build_video_payload(model_id="muse-video-2", prompt="test", duration=3)
        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="muse-video-2",
                prompt="test",
                last_frame_url="https://cdn.example.com/b.png",
            )
        with self.assertRaises(ModelPopError):
            build_video_payload(model_id="muse-video-2", prompt="test", aspect_ratio="9:21")
        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="muse-video-2",
                prompt="test",
                first_frame_url="https://cdn.example.com/a.png",
                last_frame_url="https://cdn.example.com/b.png",
                generate_audio=False,
            )
        flf_auto = build_video_payload(
            model_id="muse-video-2",
            prompt="test",
            first_frame_url="https://cdn.example.com/a.png",
            last_frame_url="https://cdn.example.com/b.png",
        )
        self.assertTrue(flf_auto["generate_audio"])

    def test_seedance_26_and_flash_contracts(self) -> None:
        body = build_video_payload(
            model_id="seedance-2.6",
            prompt="Orbital sunrise @Video1",
            duration=10,
            resolution="4K",
            aspect_ratio="16:9",
            reference_video_urls=["https://cdn.example.com/v1.mp4"],
        )
        self.assertEqual(body["resolution"], "4k")
        self.assertEqual(body["videos"], ["https://cdn.example.com/v1.mp4"])

        with self.assertRaises(ModelPopError):
            build_video_payload(model_id="seedance-2.6-flash", prompt="x", resolution="4K")
        with self.assertRaises(ModelPopError):
            build_video_payload(model_id="seedance-2.6", prompt="x", generate_audio=False)
        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="seedance-2.6",
                prompt="x",
                first_frame_url="https://cdn.example.com/a.png",
                last_frame_url="https://cdn.example.com/b.png",
                reference_video_urls=["https://cdn.example.com/v1.mp4"],
            )

    def test_kling_45_contract(self) -> None:
        body = build_video_payload(
            model_id="kling-4.5-preview",
            prompt="Long crane shot",
            duration=45,
            resolution="1080p",
            first_frame_url="https://cdn.example.com/start.png",
            last_frame_url="https://cdn.example.com/end.png",
        )
        self.assertEqual(body["resolution"], "1080P")
        self.assertEqual(body["start_image_url"], "https://cdn.example.com/start.png")
        self.assertEqual(body["end_image_url"], "https://cdn.example.com/end.png")
        with self.assertRaises(ModelPopError):
            build_video_payload(model_id="kling-4.5-preview", prompt="x", resolution="720P")
        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="kling-4.5-preview",
                prompt="x",
                reference_video_urls=["https://cdn.example.com/v1.mp4"],
            )

    def test_happywan_minimax_wan3_grok_contracts(self) -> None:
        hw = build_video_payload(
            model_id="happywan",
            prompt="Anime wind",
            duration=5,
            resolution="720p",
            aspect_ratio="9:16",
            generate_audio=False,
            first_frame_url="https://cdn.example.com/f.png",
            reference_image_urls=["https://cdn.example.com/f.png"],
        )
        self.assertEqual(hw["duration"], 5)
        self.assertEqual(hw["resolution"], "720P")
        self.assertEqual(hw["ratio"], "9:16")
        self.assertFalse(hw["audio"])
        self.assertNotIn("reference_images", hw)

        for bad_dur in (-1, 0, 2, 3, 46):
            with self.assertRaises(ModelPopError):
                build_video_payload(model_id="happywan", prompt="bad", duration=bad_dur)
        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="happywan",
                prompt="mix different ref",
                duration=5,
                first_frame_url="https://cdn.example.com/f.png",
                reference_image_urls=["https://cdn.example.com/other.png"],
            )

        # Seedance mutual exclusion (no duplicate input_reference + metadata.content) & >=4s lower bound
        sd_flf = build_video_payload(
            model_id="seedance-2.5",
            prompt="transition",
            duration=-1,
            first_frame_url="https://cdn.example.com/a.png",
            last_frame_url="https://cdn.example.com/b.png",
        )
        self.assertNotIn("input_reference", sd_flf)
        self.assertNotIn("images", sd_flf)
        self.assertEqual(len(sd_flf["metadata"]["content"]), 2)
        sd_multi = build_video_payload(
            model_id="seedance-2.5",
            prompt="multi",
            duration=5,
            reference_image_urls=["https://cdn.example.com/1.png", "https://cdn.example.com/2.png"],
        )
        self.assertNotIn("input_reference", sd_multi)
        self.assertEqual(sd_multi["images"], ["https://cdn.example.com/1.png", "https://cdn.example.com/2.png"])
        for bad_sd_dur in (0, 1, 2, 3, 31):
            with self.assertRaises(ModelPopError):
                build_video_payload(model_id="seedance-2.5", prompt="bad", duration=bad_sd_dur)

        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="MiniMax-H3",
                prompt="test",
                reference_video_urls=["https://cdn.example.com/v.mp4"],
            )
        for bad_h3_dur in (-1, 0, 1, 2, 3, 16):
            with self.assertRaises(ModelPopError):
                build_video_payload(model_id="MiniMax-H3", prompt="bad", duration=bad_h3_dur)
        mm_max = build_video_payload(
            model_id="MiniMax-H3-Max",
            prompt="test",
            duration=30,
            resolution="4K",
            reference_video_urls=["https://cdn.example.com/v.mp4"],
        )
        self.assertEqual(mm_max["metadata"]["content"][0]["type"], "video_url")

        w3 = build_video_payload(
            model_id="wan3.0-video",
            prompt="test",
            reference_video_urls=["https://cdn.example.com/v.mp4"],
        )
        self.assertEqual(w3["video_urls"], ["https://cdn.example.com/v.mp4"])
        self.assertEqual(w3["metadata"]["input"]["media"][0]["type"], "reference_video")

        with self.assertRaises(ModelPopError):
            build_video_payload(
                model_id="grok-imagine-video-1.5",
                prompt="test",
                reference_audio_urls=["https://cdn.example.com/a.mp3"],
            )

    def test_seedream_size_resolution(self) -> None:
        self.assertEqual(resolve_seedream_size("", "2K", "16:9"), "2560x1440")
        self.assertEqual(resolve_seedream_size("", "4K", "1:1"), "2048x2048")
        self.assertEqual(resolve_seedream_size("1024x1024", "2K", "16:9"), "1024x1024")


class TestSecurityAndRetries(unittest.TestCase):
    def test_ssrf_and_task_id_guards(self) -> None:
        for bad in [
            "http://example.com/a.png",
            "https://127.0.0.1/a.png",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/secret.png",
            "https://100.64.0.1/cgnat.png",
            "https://localhost/a.png",
            "https://user:pass@cdn.example.com/a.png",
            "data:image/png;base64,AAAA",
        ]:
            with self.assertRaises(ModelPopError):
                validate_public_https_url(bad, resolve_dns=False)

        self.assertEqual(
            validate_public_https_url("https://8.8.8.8/img.png", resolve_dns=False),
            "https://8.8.8.8/img.png",
        )
        for bad_id in ["", "../etc/passwd", "abc/def", "task with spaces"]:
            with self.assertRaises(ModelPopError):
                validate_task_id(bad_id)
        self.assertEqual(validate_task_id("vid_123-abc:45"), "vid_123-abc:45")

    @patch("tools._client.time.sleep", return_value=None)
    @patch("tools._client.requests.request")
    def test_fail_fast_4xx_and_retry_5xx_with_idempotency(self, mock_req: MagicMock, _sleep: MagicMock) -> None:
        client = ModelPopClient("sk-test-123")

        # 401 must fail immediately on attempt 1 (NO retry!)
        mock_req.return_value = _mock_response(401, {"error": {"message": "Invalid token"}})
        with self.assertRaises(ModelPopError) as ctx:
            client.submit_video(model_id="muse-video-2", prompt="test", wait_seconds=0)
        self.assertEqual(mock_req.call_count, 1)
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn("sk-test-123", str(ctx.exception))

        # 503 then 200 must retry with the EXACT SAME Idempotency-Key
        mock_req.reset_mock()
        mock_req.side_effect = [
            _mock_response(503, {"error": {"message": "busy"}}),
            _mock_response(200, {"id": "task_ok_1", "status": "queued"}),
        ]
        res = client.submit_video(model_id="muse-video-2", prompt="test", wait_seconds=0)
        self.assertEqual(mock_req.call_count, 2)
        self.assertEqual(res.state, "running")
        self.assertEqual(res.task_id, "task_ok_1")
        h1 = mock_req.call_args_list[0].kwargs["headers"]["Idempotency-Key"]
        h2 = mock_req.call_args_list[1].kwargs["headers"]["Idempotency-Key"]
        self.assertTrue(h1.startswith("dify-vid-"))
        self.assertEqual(h1, h2)

    @patch("tools._client.requests.post")
    @patch("tools._client.requests.get")
    def test_no_auth_header_leaked_to_third_party_media_host(
        self, mock_get: MagicMock, mock_post: MagicMock
    ) -> None:
        client = ModelPopClient("sk-secret-key-xyz")
        mock_get.return_value = _mock_response(200, content=b"\x89PNG\r\n\x1a\n1234", headers={"Content-Type": "image/png"})
        mock_post.return_value = _mock_response(200, {"data": [{"url": "https://modelpop.dev/v1/media/out.png"}]})

        res = client.generate_image(
            model_id="nano-banana-3",
            prompt="Edit lighting",
            resolution="4K",
            reference_image_urls=["https://8.8.8.8/input.png"],
            resolve_dns=False,
        )
        self.assertEqual(res.state, "completed")
        self.assertEqual(res.urls, ["https://modelpop.dev/v1/media/out.png"])

        # Verify third-party GET did NOT carry Authorization header!
        third_party_headers = mock_get.call_args.kwargs["headers"]
        self.assertNotIn("Authorization", third_party_headers)
        self.assertNotIn("sk-secret-key-xyz", json.dumps(third_party_headers))

        # Verify ModelPop multipart POST DID carry Authorization + Idempotency-Key + imageSize/quality
        mp_headers = mock_post.call_args.kwargs["headers"]
        self.assertEqual(mp_headers["Authorization"], "Bearer sk-secret-key-xyz")
        self.assertTrue(mp_headers["Idempotency-Key"].startswith("dify-img-"))
        mp_data = mock_post.call_args.kwargs["data"]
        self.assertEqual(mp_data["imageSize"], "4K")
        self.assertEqual(mp_data["quality"], "4K")

    @patch("tools._client.requests.request")
    def test_seedream_edit_routes_to_images_edits(self, mock_req: MagicMock) -> None:
        client = ModelPopClient("sk-test")
        mock_req.return_value = _mock_response(200, {"data": [{"url": "https://modelpop.dev/v1/media/sd.png"}]})
        res = client.generate_image(
            model_id="Seedream5.5",
            prompt="Cyberpunk remix",
            resolution="2K",
            aspect_ratio="16:9",
            reference_image_urls=["https://8.8.8.8/ref.png"],
            resolve_dns=False,
        )
        self.assertEqual(res.state, "completed")
        called_url = mock_req.call_args.args[1]
        self.assertTrue(called_url.endswith("/v1/images/edits"))
        sent_body = mock_req.call_args.kwargs["json"]
        self.assertEqual(sent_body["size"], "2560x1440")
        self.assertEqual(sent_body["image"], "https://8.8.8.8/ref.png")

    def test_midjourney_v7_and_async_guards(self) -> None:
        client = ModelPopClient("sk-test")
        for bad_prompt in ("cat --hd", "cat --cref=https://8.8.8.8/ref.png", "cat --stop=80", "cat --stop, 80"):
            with self.assertRaises(ModelPopError):
                client.generate_image(model_id="midjourney-imagine-v7", prompt=bad_prompt)
        with self.assertRaises(ModelPopError):
            client.generate_image(model_id="midjourney-imagine-v7", prompt="cat", resolution="2K")
        with self.assertRaises(ModelPopError):
            client.generate_image(
                model_id="midjourney-imagine",
                prompt="cat",
                reference_image_urls=["https://8.8.8.8/ref.png"],
                resolve_dns=False,
            )

    @patch("tools._client.requests.request")
    def test_midjourney_v9_sync_hd_and_4k_n_guards(self, mock_req: MagicMock) -> None:
        mock_req.return_value = _mock_response(200, {"data": [{"url": "https://modelpop.dev/v1/media/v9.png"}]})
        client = ModelPopClient("sk-test-v9")

        # 1K default with --thinking passes through cleanly (no --hd appended)
        res1k = client.generate_image(
            model_id="midjourney-imagine-v9",
            prompt="sunlit pavilion --thinking",
            resolution="1K",
            aspect_ratio="16:9",
        )
        self.assertEqual(res1k.state, "completed")
        sent1k = mock_req.call_args.kwargs["json"]
        self.assertEqual(sent1k["model"], "midjourney-imagine-v9")
        self.assertEqual(sent1k["prompt"], "sunlit pavilion --thinking --ar 16:9")
        self.assertEqual(mock_req.call_args.kwargs["timeout"], 300.0)

        # 2K resolution without --hd appends --hd automatically
        client.generate_image(
            model_id="midjourney-imagine-v9",
            prompt="sunlit pavilion",
            resolution="2K",
        )
        self.assertEqual(mock_req.call_args.kwargs["json"]["prompt"], "sunlit pavilion --hd")

        # 2K resolution with existing --hd=true does NOT duplicate --hd
        client.generate_image(
            model_id="midjourney-imagine-v9",
            prompt="sunlit pavilion --hd=true",
            resolution="2K",
            reference_image_urls=["https://8.8.8.8/ref.png"],
            resolve_dns=False,
        )
        sent2k = mock_req.call_args.kwargs["json"]
        self.assertEqual(sent2k["prompt"], "sunlit pavilion --hd=true")
        self.assertEqual(sent2k["image"], "https://8.8.8.8/ref.png")

        # n=4, 16:9 2K (2752x1536), --4k=false -> appends --hd, and up to 4 reference URLs are allowed (V9/V8.2/V7)
        client.generate_image(
            model_id="midjourney-imagine-v9",
            prompt="sunlit pavilion --4k=false",
            size="2752x1536",
            n=4,
            reference_image_urls=["https://8.8.8.8/1.png", "https://8.8.8.8/2.png"],
            resolve_dns=False,
        )
        sent_multi = mock_req.call_args.kwargs["json"]
        self.assertEqual(sent_multi["images"], ["https://8.8.8.8/1.png", "https://8.8.8.8/2.png"])
        self.assertTrue(sent_multi["prompt"].endswith("--ar 16:9 --hd"))

        # V8.2 also rejects 4K / --4k / >=3200px pre-flight
        for bad_v82 in (
            {"prompt": "cat", "resolution": "4K"},
            {"prompt": "cat --4k"},
            {"prompt": "cat", "size": "3200x1800"},
        ):
            with self.assertRaises(ModelPopError):
                client.generate_image(model_id="midjourney-imagine-v8.2", **bad_v82)

        # V7 also accepts up to 4 reference URLs
        client.generate_image(
            model_id="midjourney-imagine-v7",
            prompt="sunlit pavilion",
            n=4,
            reference_image_urls=["https://8.8.8.8/1.png", "https://8.8.8.8/2.png"],
            resolve_dns=False,
        )
        self.assertEqual(mock_req.call_args.kwargs["json"]["images"], ["https://8.8.8.8/1.png", "https://8.8.8.8/2.png"])

        # Pre-flight $0 guards reject 4K, --4k, >=3200px size, 1K/2K conflicts, invalid n (2/3), and >4 ref images
        for bad_kwargs in (
            {"prompt": "cat", "resolution": "4K"},
            {"prompt": "cat --4k=false --4k", "resolution": "1K"},
            {"prompt": "cat", "size": "3200x1800"},
            {"prompt": "cat", "size": "4096x4096"},
            {"prompt": "cat --hd", "resolution": "1K"},
            {"prompt": "cat --hd=false", "resolution": "2K"},
            {"prompt": "cat --hd=false", "size": "2752x1536"},
            {"prompt": "cat", "n": 2},
            {"prompt": "cat", "n": 3},
            {"prompt": "cat", "reference_image_urls": [f"https://8.8.8.8/{i}.png" for i in range(5)], "resolve_dns": False},
        ):
            with self.assertRaises(ModelPopError):
                client.generate_image(model_id="midjourney-imagine-v9", **bad_kwargs)
        with self.assertRaises(ModelPopError):
            client.generate_image(model_id="midjourney-imagine-v7", prompt="cat", size="2048x2048")
        with self.assertRaises(ModelPopError):
            client.generate_image(model_id="midjourney-imagine-v8.2", prompt="cat", n=2)

    def test_pricing_formatter_and_english_description(self) -> None:
        self.assertEqual(
            extract_english_description('{"en": "Meta Muse Video 2.0", "zh-CN": "元宇宙"}'),
            "Meta Muse Video 2.0",
        )
        self.assertEqual(
            format_billing_expr_usd('tier("720P", u("seconds") * 0.032)'),
            "720P: $0.032/s",
        )
        self.assertEqual(
            format_billing_expr_usd('tier("base", p * 2.48 + c * 12.4 + cr * 0.062 + cc * 3.1 + cc1h * 4.96)'),
            "Input $2.48/1M, Output $12.40/1M, Cache Read $0.062/1M, Cache Write 5m $3.10/1M, Cache Write 1h $4.96/1M",
        )
        self.assertEqual(
            format_billing_expr_usd('tier("base", p * 1.8 + c * 9 + cr * 0.09)'),
            "Input $1.80/1M, Output $9.00/1M, Cache Read $0.09/1M",
        )
        self.assertIn("$0.017/img (<=1.5K)", format_billing_expr_usd(
            'tier("base", u("images_above_1_5k") * 0.029 + u("images_up_to_1_5k") * 0.017 + u("input_images") * 0.0068)'
        ))

    @patch("tools._client.requests.post")
    def test_uploaded_file_blobs_and_b64_json_output(self, mock_post: MagicMock) -> None:
        import base64

        png_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"
        b64_png = base64.b64encode(png_bytes).decode("ascii")
        mock_post.return_value = _mock_response(200, {"data": [{"b64_json": b64_png}]})

        client = ModelPopClient("sk-test-upload")
        res = client.generate_image(
            model_id="gpt-image-2.6-flare",
            prompt="Make it sunset",
            resolution="2K",
            reference_image_files=[("chat-upload.png", png_bytes, "image/png")],
        )
        self.assertEqual(res.state, "completed")
        self.assertEqual(res.urls, [])
        self.assertEqual(len(res.inline_images), 1)
        self.assertEqual(res.inline_images[0], (png_bytes, "image/png"))
        self.assertTrue(mock_post.call_args.args[0].endswith("/v1/images/edits"))

    def test_happywan_minimax_grok_haiku_pricing_accuracy(self) -> None:
        hw = format_billing_expr_usd(
            'u("resolution") == "480P" ? tier("480P", u("input_video_seconds") * 0.028 + u("seconds") * 0.028) : '
            'tier("1080P", u("input_video_seconds") * 0.112 + u("seconds") * 0.112)'
        )
        self.assertEqual(hw, "480P: $0.028/s (out + ref video); 1080P: $0.112/s (out + ref video)")

        mm_max = format_billing_expr_usd(
            'u("resolution") == "768P" ? tier("768P", u("extra_input_images") * 0.032 + u("input_video_seconds") * 0 + u("seconds") * 0.076) : '
            'tier("4K", u("extra_input_images") * 0.032 + u("input_video_seconds") * 0 + u("seconds") * 0.144)'
        )
        self.assertEqual(mm_max, "768P: $0.076/s, +$0.032/extra ref img; 4K: $0.144/s, +$0.032/extra ref img")

        grok = format_billing_expr_usd(
            'u("resolution") == "480p" ? tier("480p", u("input_images") * 0 + u("seconds") * 0.029) : '
            'tier("1080p", u("input_images") * 0 + u("seconds") * 0.088)'
        )
        self.assertEqual(grok, "480p: $0.029/s; 1080p: $0.088/s")
        self.assertNotIn("$0.00", grok)

        haiku = format_billing_expr_usd(
            'len <= 100000 ? tier("standard", p * 0.032 + c * 0.16 + cr * 0.0032) : '
            'tier("long_context", p * 0.064 + c * 0.32 + cr * 0.0064)'
        )
        self.assertIn("standard (<=100K):", haiku)
        self.assertIn("long_context (>100K):", haiku)

    def test_disabled_combinations_excluded_and_midjourney_grid_unit(self) -> None:
        # 1. seedance-2.5-flash disables 480p·video ($3.90) while keeping 480p·none / 720p·none / 720p·video
        s25f = format_billing_expr_usd(
            'u("resolution") == "480p" && u("video_input") == "none" ? tier("480p·none", u("tokens") * 6.8 / 1000000) : '
            'u("resolution") == "480p" && u("video_input") == "video" ? tier("480p·video", u("tokens") * 3.9 / 1000000) : '
            'u("resolution") == "720p" && u("video_input") == "none" ? tier("720p·none", u("tokens") * 5.5 / 1000000) : '
            'tier("720p·video", u("tokens") * 3.4 / 1000000)',
            disabled_combinations=[{"resolution": "480p", "video_input": "video"}],
        )
        self.assertNotIn("480p·video", s25f)
        self.assertNotIn("$3.90", s25f)
        self.assertIn("480p·none: $6.80/1M video tokens", s25f)
        self.assertIn("720p·none: $5.50/1M video tokens", s25f)
        self.assertIn("720p·video: $3.40/1M video tokens", s25f)

        # 2. seedance-2.0-fast disables 1080p·none ($4.40) and 1080p·video ($2.60)
        s20f = format_billing_expr_usd(
            'u("resolution") == "480p" && u("video_input") == "none" ? tier("480p·none", u("tokens") * 3.95 / 1000000) : '
            'u("resolution") == "480p" && u("video_input") == "video" ? tier("480p·video", u("tokens") * 2.35 / 1000000) : '
            'u("resolution") == "720p" && u("video_input") == "none" ? tier("720p·none", u("tokens") * 3.95 / 1000000) : '
            'u("resolution") == "720p" && u("video_input") == "video" ? tier("720p·video", u("tokens") * 2.35 / 1000000) : '
            'u("resolution") == "1080p" && u("video_input") == "none" ? tier("1080p·none", u("tokens") * 4.4 / 1000000) : '
            'tier("1080p·video", u("tokens") * 2.6 / 1000000)',
            disabled_combinations=[
                {"resolution": "1080p", "video_input": "none"},
                {"resolution": "1080p", "video_input": "video"},
            ],
        )
        self.assertNotIn("1080p", s20f)
        self.assertNotIn("$4.40", s20f)
        self.assertNotIn("$2.60", s20f)
        self.assertIn("480p·none: $3.95/1M video tokens", s20f)
        self.assertIn("720p·video: $2.35/1M video tokens", s20f)

        # 3. seedance-2.0-mini disables 1080p·none ($2.50) and 1080p·video ($1.50)
        s20m = format_billing_expr_usd(
            'u("resolution") == "480p" && u("video_input") == "none" ? tier("480p·none", u("tokens") * 2.25 / 1000000) : '
            'u("resolution") == "480p" && u("video_input") == "video" ? tier("480p·video", u("tokens") * 1.35 / 1000000) : '
            'u("resolution") == "720p" && u("video_input") == "none" ? tier("720p·none", u("tokens") * 2.25 / 1000000) : '
            'u("resolution") == "720p" && u("video_input") == "video" ? tier("720p·video", u("tokens") * 1.35 / 1000000) : '
            'u("resolution") == "1080p" && u("video_input") == "none" ? tier("1080p·none", u("tokens") * 2.5 / 1000000) : '
            'tier("1080p·video", u("tokens") * 1.5 / 1000000)',
            disabled_combinations=[
                {"resolution": "1080p", "video_input": "none"},
                {"resolution": "1080p", "video_input": "video"},
            ],
        )
        self.assertNotIn("1080p", s20m)
        self.assertNotIn("$2.50", s20m)
        self.assertNotIn("$1.50", s20m)
        self.assertIn("480p·none: $2.25/1M video tokens", s20m)
        self.assertIn("720p·video: $1.35/1M video tokens", s20m)

        # 4. Async midjourney-imagine uses four-image grid (NEVER /img)
        mj = format_billing_expr_usd(
            'tier("base", u("images") * 0.045)',
            usage_schema={"images": {"type": "number", "unit": "count", "unitLabel": {"en": "four-image grid", "zh": "组四宫格"}}},
            model_name="midjourney-imagine",
        )
        self.assertEqual(mj, "$0.045/four-image grid")
        self.assertNotIn("/img", mj)

    def test_preflight_blocks_all_38_disabled_combinations_and_allows_54_valid_controls(self) -> None:
        disabled_cases = [
            ("MiniMax-H3", "4K", False),
            ("seedance-2.0", "4k", False),
            ("seedance-2.0", "4k", True),
            ("seedance-2.0-cn", "2k", False),
            ("seedance-2.0-cn", "2k", True),
            ("seedance-2.0-fast", "1080p", False),
            ("seedance-2.0-fast", "1080p", True),
            ("seedance-2.0-fast", "4k", False),
            ("seedance-2.0-fast", "4k", True),
            ("seedance-2.0-fast-cn", "1080p", False),
            ("seedance-2.0-fast-cn", "1080p", True),
            ("seedance-2.0-fast-cn", "4k", False),
            ("seedance-2.0-fast-cn", "4k", True),
            ("seedance-2.0-mini", "1080p", False),
            ("seedance-2.0-mini", "1080p", True),
            ("seedance-2.0-mini", "4k", False),
            ("seedance-2.0-mini", "4k", True),
            ("seedance-2.0-mini-cn", "1080p", False),
            ("seedance-2.0-mini-cn", "1080p", True),
            ("seedance-2.0-mini-cn", "4k", False),
            ("seedance-2.0-mini-cn", "4k", True),
            ("seedance-2.5", "4k", False),
            ("seedance-2.5", "4k", True),
            ("seedance-2.5-cn", "2k", False),
            ("seedance-2.5-cn", "2k", True),
            ("seedance-2.5-flash", "480p", True),
            ("seedance-2.5-flash", "1080p", False),
            ("seedance-2.5-flash", "1080p", True),
            ("seedance-2.5-flash", "2k", False),
            ("seedance-2.5-flash", "2k", True),
            ("seedance-2.5-flash", "4k", False),
            ("seedance-2.5-flash", "4k", True),
            ("seedance-2.5-flash-cn", "1080p", False),
            ("seedance-2.5-flash-cn", "1080p", True),
            ("seedance-2.5-flash-cn", "2k", False),
            ("seedance-2.5-flash-cn", "2k", True),
            ("seedance-2.5-flash-cn", "4k", False),
            ("seedance-2.5-flash-cn", "4k", True),
        ]
        self.assertEqual(len(disabled_cases), 38)
        for model_id, res, has_vid in disabled_cases:
            with self.subTest(disabled=(model_id, res, has_vid)):
                with self.assertRaises(ModelPopError):
                    build_video_payload(
                        model_id=model_id,
                        prompt="test clip",
                        resolution=res,
                        reference_video_urls=["https://cdn.example.com/v1.mp4"] if has_vid else None,
                    )

        # Explicitly verify 480p·none on seedance-2.5-flash is ALLOWED (never over-blocked!)
        ok_flash = build_video_payload(
            model_id="seedance-2.5-flash",
            prompt="test clip",
            resolution="480p",
        )
        self.assertEqual(ok_flash["resolution"], "480p")

        # Verify manifest.yaml version matches USER_AGENT in _client.py
        from tools._client import USER_AGENT
        manifest_text = (Path(__file__).resolve().parents[1] / "manifest.yaml").read_text(encoding="utf-8")
        self.assertIn(f"version: {USER_AGENT.split('/')[-1]}", manifest_text)

    def test_parse_strict_int_handles_float_strings(self) -> None:
        self.assertEqual(parse_strict_int(5, "duration"), 5)
        self.assertEqual(parse_strict_int(5.0, "duration"), 5)
        self.assertEqual(parse_strict_int("5.0", "duration"), 5)
        self.assertEqual(parse_strict_int("-1", "duration"), -1)
        for bad in ["5.5", "abc", True, float("nan"), float("inf"), ""]:
            with self.assertRaises(ValueError):
                parse_strict_int(bad, "duration")

    @patch("tools._client.requests.request")
    def test_poll_task_preserves_task_id_on_error(self, mock_req: MagicMock) -> None:
        client = ModelPopClient("sk-test")
        mock_req.return_value = _mock_response(503, {"error": {"message": "upstream blip"}})
        with patch("tools._client.time.sleep", return_value=None):
            with self.assertRaises(ModelPopError) as ctx:
                client.poll_task(task_id="vid_keep_me_99", task_type="video", wait_seconds=30)
        self.assertIn("vid_keep_me_99", str(ctx.exception))
        self.assertIn("get_task", str(ctx.exception))

    @patch("tools._client.requests.get")
    def test_download_public_media_safe_redirect_and_ssrf_block(self, mock_get: MagicMock) -> None:
        # 1. Valid HTTPS -> HTTPS 302 redirect succeeds with zero Authorization header
        mock_get.side_effect = [
            _mock_response(302, headers={"Location": "https://1.1.1.1/final.png"}),
            _mock_response(200, content=b"\x89PNG\r\n\x1a\nOK", headers={"Content-Type": "image/png"}),
        ]
        data, mime = ModelPopClient.download_public_media("https://8.8.8.8/start.png", resolve_dns=False)
        self.assertEqual(data, b"\x89PNG\r\n\x1a\nOK")
        self.assertEqual(mime, "image/png")
        self.assertEqual(mock_get.call_count, 2)
        for call in mock_get.call_args_list:
            self.assertNotIn("Authorization", call.kwargs["headers"])

        # 2. 302 redirecting to private IP MUST be blocked before hop 2 executes
        mock_get.reset_mock()
        mock_get.side_effect = [
            _mock_response(302, headers={"Location": "https://127.0.0.1/secret.png"}),
        ]
        with self.assertRaises(ModelPopError):
            ModelPopClient.download_public_media("https://8.8.8.8/evil.png", resolve_dns=False)
        self.assertEqual(mock_get.call_count, 1)

        # 3. >3 redirects MUST fail cleanly
        mock_get.reset_mock()
        mock_get.side_effect = [_mock_response(302, headers={"Location": "https://8.8.8.8/loop.png"})] * 5
        with self.assertRaises(ModelPopError):
            ModelPopClient.download_public_media("https://8.8.8.8/loop.png", resolve_dns=False)
        self.assertEqual(mock_get.call_count, 4)

    def test_parse_url_list_and_no_forbidden_terms(self) -> None:
        self.assertEqual(
            parse_url_list("https://a.com/1.png, https://a.com/1.png\nhttps://b.com/2.png"),
            ["https://a.com/1.png", "https://b.com/2.png"],
        )
        root = Path(__file__).resolve().parents[1]
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".yaml", ".md"} and "tests" not in p.parts:
                text = p.read_text(encoding="utf-8", errors="ignore").lower()
                self.assertNotIn("creem", text, f"Forbidden token in {p}")


if __name__ == "__main__":
    unittest.main()
