from __future__ import annotations

import base64
import unittest
from io import BytesIO
from unittest import mock

from PIL import Image

from services.protocol import conversation
from services.protocol.conversation import ConversationRequest, collect_image_outputs, stream_image_outputs_with_pool
from utils.helper import UpstreamHTTPError


def tiny_png_b64() -> str:
    buffer = BytesIO()
    Image.new("RGB", (16, 9), "white").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class CodexImageRouteTests(unittest.TestCase):
    def test_high_resolution_uses_codex_responses_size(self):
        calls = []

        class FakeAccountService:
            def get_available_access_token(self, **kwargs):
                calls.append(("token", kwargs))
                return "codex-token"

            def get_account(self, token):
                return {
                    "access_token": token,
                    "type": "Plus",
                    "status": "正常",
                    "source_type": "codex",
                    "quota": 1,
                    "image_quota_unknown": True,
                }

            def refresh_oauth_access_token(self, token, force=False):
                calls.append(("refresh", {"token": token}))
                return ""

            def mark_image_result(self, token, success):
                calls.append(("mark", {"token": token, "success": success}))

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

            def generate_codex_image(self, **kwargs):
                calls.append(("generate", kwargs))
                return [{"type": "image_generation_call", "result": tiny_png_b64()}]

        with (
            mock.patch.object(conversation, "account_service", FakeAccountService()),
            mock.patch.object(conversation, "OpenAIBackendAPI", FakeBackend),
        ):
            result = collect_image_outputs(stream_image_outputs_with_pool(
                ConversationRequest(
                    model="gpt-image-2",
                    prompt="cat",
                    resolution="4k",
                    size="16:9",
                    response_format="b64_json",
                )
            ))

        generate_call = next(payload for kind, payload in calls if kind == "generate")
        self.assertEqual(generate_call["image_size"], "3840x2160")
        self.assertEqual(generate_call["model"], "gpt-image-2")
        self.assertEqual(result["data"][0]["b64_json"], tiny_png_b64())
        self.assertIn(("mark", {"token": "codex-token", "success": True}), calls)

    def test_high_resolution_codex_failure_does_not_fallback_to_picture_v2(self):
        calls = []

        class FakeAccountService:
            def get_available_access_token(self, **kwargs):
                calls.append(("token", kwargs))
                return "codex-token"

            def get_account(self, token):
                return {
                    "access_token": token,
                    "type": "Plus",
                    "status": "正常",
                    "source_type": "codex",
                    "quota": 1,
                    "image_quota_unknown": True,
                }

            def refresh_oauth_access_token(self, token, force=False):
                return ""

            def mark_image_result(self, token, success):
                calls.append(("mark", {"token": token, "success": success}))

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

            def generate_codex_image(self, **kwargs):
                calls.append(("generate", kwargs))
                raise RuntimeError("codex upstream rejected size")

        with (
            mock.patch.object(conversation, "account_service", FakeAccountService()),
            mock.patch.object(conversation, "OpenAIBackendAPI", FakeBackend),
        ):
            with self.assertRaises(conversation.ImageGenerationError) as context:
                collect_image_outputs(stream_image_outputs_with_pool(
                    ConversationRequest(
                        model="gpt-image-2",
                        prompt="cat",
                        resolution="4k",
                        size="9:16",
                        response_format="b64_json",
                    )
                ))

        self.assertIn("4K 高清生成失败", str(context.exception))
        generate_call = next(payload for kind, payload in calls if kind == "generate")
        self.assertEqual(generate_call["image_size"], "2160x3840")
        self.assertIn(("mark", {"token": "codex-token", "success": False}), calls)

    def test_high_resolution_429_marks_account_and_retries_next_codex_account(self):
        calls = []

        class FakeAccountService:
            def get_available_access_token(self, **kwargs):
                calls.append(("token", kwargs))
                excluded = kwargs.get("excluded_tokens") or set()
                if "codex-token-1" not in excluded:
                    return "codex-token-1"
                if "codex-token-2" not in excluded:
                    return "codex-token-2"
                raise RuntimeError("no available codex image quota")

            def get_account(self, token):
                return {
                    "access_token": token,
                    "type": "Plus",
                    "status": "正常",
                    "source_type": "codex",
                    "quota": 1,
                    "image_quota_unknown": True,
                }

            def refresh_oauth_access_token(self, token, force=False):
                return ""

            def mark_image_rate_limited(self, token, **kwargs):
                calls.append(("limited", {"token": token, "error": kwargs.get("error", "")}))

            def mark_image_result(self, token, success):
                calls.append(("mark", {"token": token, "success": success}))

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

            def generate_codex_image(self, **kwargs):
                calls.append(("generate", {"token": self.access_token, **kwargs}))
                if self.access_token == "codex-token-1":
                    raise UpstreamHTTPError(
                        "/backend-api/codex/responses",
                        429,
                        {"error": {"type": "rate_limit_exceeded"}},
                        {"x-codex-primary-used-percent": "100", "x-codex-primary-reset-after-seconds": "60", "x-codex-primary-window-minutes": "300"},
                    )
                return [{"type": "image_generation_call", "result": tiny_png_b64()}]

        with (
            mock.patch.object(conversation, "account_service", FakeAccountService()),
            mock.patch.object(conversation, "OpenAIBackendAPI", FakeBackend),
        ):
            result = collect_image_outputs(stream_image_outputs_with_pool(
                ConversationRequest(
                    model="gpt-image-2",
                    prompt="cat",
                    resolution="4k",
                    size="9:16",
                    response_format="b64_json",
                )
            ))

        generated_tokens = [payload["token"] for kind, payload in calls if kind == "generate"]
        self.assertEqual(generated_tokens, ["codex-token-1", "codex-token-2"])
        self.assertIn(("limited", {"token": "codex-token-1", "error": "/backend-api/codex/responses failed: status=429, body={'error': {'type': 'rate_limit_exceeded'}}"}), calls)
        self.assertIn(("mark", {"token": "codex-token-2", "success": True}), calls)
        self.assertEqual(result["data"][0]["b64_json"], tiny_png_b64())

    def test_high_resolution_401_invalid_token_retries_next_codex_account(self):
        calls = []

        class FakeAccountService:
            def get_available_access_token(self, **kwargs):
                calls.append(("token", kwargs))
                excluded = kwargs.get("excluded_tokens") or set()
                if "codex-token-1" not in excluded:
                    return "codex-token-1"
                if "codex-token-2" not in excluded:
                    return "codex-token-2"
                raise RuntimeError("no available codex image quota")

            def get_account(self, token):
                return {
                    "access_token": token,
                    "type": "Plus",
                    "status": "正常",
                    "source_type": "codex",
                    "quota": 1,
                    "image_quota_unknown": True,
                }

            def refresh_oauth_access_token(self, token, force=False):
                return ""

            def invalidate_token(self, token, event):
                calls.append(("invalid", {"token": token, "event": event}))
                return True

            def mark_image_result(self, token, success):
                calls.append(("mark", {"token": token, "success": success}))

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

            def generate_codex_image(self, **kwargs):
                calls.append(("generate", {"token": self.access_token, **kwargs}))
                if self.access_token == "codex-token-1":
                    raise UpstreamHTTPError(
                        "/backend-api/codex/responses",
                        401,
                        {"error": {"code": "token_revoked", "message": "invalidated oauth token"}},
                    )
                return [{"type": "image_generation_call", "result": tiny_png_b64()}]

        with (
            mock.patch.object(conversation, "account_service", FakeAccountService()),
            mock.patch.object(conversation, "OpenAIBackendAPI", FakeBackend),
        ):
            result = collect_image_outputs(stream_image_outputs_with_pool(
                ConversationRequest(
                    model="gpt-image-2",
                    prompt="cat",
                    resolution="4k",
                    size="9:16",
                    response_format="b64_json",
                )
            ))

        generated_tokens = [payload["token"] for kind, payload in calls if kind == "generate"]
        self.assertEqual(generated_tokens, ["codex-token-1", "codex-token-2"])
        self.assertIn(("invalid", {"token": "codex-token-1", "event": "codex_image_stream"}), calls)
        self.assertIn(("mark", {"token": "codex-token-2", "success": True}), calls)
        self.assertEqual(result["data"][0]["b64_json"], tiny_png_b64())

    def test_high_resolution_401_force_refreshes_codex_token_before_switching_account(self):
        calls = []

        class FakeAccountService:
            def get_available_access_token(self, **kwargs):
                calls.append(("token", kwargs))
                return "codex-token-1"

            def get_account(self, token):
                return {
                    "access_token": token,
                    "type": "Plus",
                    "status": "正常",
                    "source_type": "codex",
                    "quota": 1,
                    "image_quota_unknown": True,
                }

            def refresh_oauth_access_token(self, token, force=False):
                calls.append(("refresh", {"token": token, "force": force}))
                if token == "codex-token-1" and force:
                    return "codex-token-1-fresh"
                return ""

            def invalidate_token(self, token, event):
                calls.append(("invalid", {"token": token, "event": event}))
                return True

            def mark_image_result(self, token, success):
                calls.append(("mark", {"token": token, "success": success}))

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

            def generate_codex_image(self, **kwargs):
                calls.append(("generate", {"token": self.access_token, **kwargs}))
                if self.access_token == "codex-token-1":
                    raise UpstreamHTTPError(
                        "/backend-api/codex/responses",
                        401,
                        {"error": {"code": "token_revoked", "message": "invalidated oauth token"}},
                    )
                return [{"type": "image_generation_call", "result": tiny_png_b64()}]

        with (
            mock.patch.object(conversation, "account_service", FakeAccountService()),
            mock.patch.object(conversation, "OpenAIBackendAPI", FakeBackend),
        ):
            result = collect_image_outputs(stream_image_outputs_with_pool(
                ConversationRequest(
                    model="gpt-image-2",
                    prompt="cat",
                    resolution="4k",
                    size="9:16",
                    response_format="b64_json",
                )
            ))

        generated_tokens = [payload["token"] for kind, payload in calls if kind == "generate"]
        self.assertEqual(generated_tokens, ["codex-token-1", "codex-token-1-fresh"])
        self.assertIn(("refresh", {"token": "codex-token-1", "force": True}), calls)
        self.assertNotIn(("invalid", {"token": "codex-token-1", "event": "codex_image_stream"}), calls)
        self.assertIn(("mark", {"token": "codex-token-1-fresh", "success": True}), calls)
        self.assertEqual(result["data"][0]["b64_json"], tiny_png_b64())

    def test_web_image_invalid_token_after_progress_retries_next_account(self):
        calls = []

        class FakeAccountService:
            def get_available_access_token(self, **kwargs):
                calls.append(("token", kwargs))
                excluded = kwargs.get("excluded_tokens") or set()
                if "web-token-1" not in excluded:
                    return "web-token-1"
                if "web-token-2" not in excluded:
                    return "web-token-2"
                raise RuntimeError("no available image quota")

            def get_account(self, token):
                return {
                    "access_token": token,
                    "type": "free",
                    "status": "正常",
                    "source_type": "web",
                    "quota": 1,
                    "image_quota_unknown": True,
                }

            def invalidate_token(self, token, event):
                calls.append(("invalid", {"token": token, "event": event}))
                return True

            def mark_image_result(self, token, success):
                calls.append(("mark", {"token": token, "success": success}))

        class FakeBackend:
            def __init__(self, access_token):
                self.access_token = access_token

        def fake_stream_image_outputs(backend, request, index=1, total=1):
            calls.append(("stream", {"token": backend.access_token}))
            if backend.access_token == "web-token-1":
                yield conversation.ImageOutput(
                    kind="progress",
                    model=request.model,
                    index=index,
                    total=total,
                    text="starting",
                )
                raise UpstreamHTTPError(
                    "/backend-api/conversation/abc",
                    401,
                    {"error": {"code": "token_revoked", "message": "invalidated oauth token"}},
                )
            yield conversation.ImageOutput(
                kind="result",
                model=request.model,
                index=index,
                total=total,
                data=[{"b64_json": tiny_png_b64()}],
            )

        with (
            mock.patch.object(conversation, "account_service", FakeAccountService()),
            mock.patch.object(conversation, "OpenAIBackendAPI", FakeBackend),
            mock.patch.object(conversation, "stream_image_outputs", fake_stream_image_outputs),
        ):
            result = collect_image_outputs(stream_image_outputs_with_pool(
                ConversationRequest(
                    model="gpt-image-2",
                    prompt="cat",
                    response_format="b64_json",
                )
            ))

        streamed_tokens = [payload["token"] for kind, payload in calls if kind == "stream"]
        self.assertEqual(streamed_tokens, ["web-token-1", "web-token-2"])
        self.assertIn(("invalid", {"token": "web-token-1", "event": "image_stream"}), calls)
        self.assertIn(("mark", {"token": "web-token-2", "success": True}), calls)
        self.assertEqual(result["data"][0]["b64_json"], tiny_png_b64())


if __name__ == "__main__":
    unittest.main()
