from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

os.environ.setdefault("CHATGPT2API_AUTH_KEY", "test-auth")

from services.account_service import AccountService
from services.auth_service import AuthService
from services.cpa_service import _account_payload_from_auth_file
from services.sub2api_service import _account_payload_from_remote
from services.storage.json_storage import JSONStorageBackend
from utils.helper import UpstreamHTTPError, anonymize_token


class AccountCapabilityTests(unittest.TestCase):
    def test_unknown_quota_accounts_are_available_only_when_not_throttled(self) -> None:
        self.assertFalse(
            AccountService._is_image_account_available(
                {"status": "限流", "image_quota_unknown": True, "quota": 0}
            )
        )
        self.assertTrue(
            AccountService._is_image_account_available(
                {"status": "正常", "image_quota_unknown": True, "quota": 0}
            )
        )

    def test_runtime_rate_limit_blocks_until_reset_time(self) -> None:
        future = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
        past = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()

        self.assertFalse(
            AccountService._is_image_account_available(
                {"status": "限流", "image_quota_unknown": True, "quota": 0, "rate_limit_reset_at": future}
            )
        )
        self.assertTrue(
            AccountService._is_image_account_available(
                {"status": "限流", "image_quota_unknown": True, "quota": 0, "rate_limit_reset_at": past}
            )
        )

    def test_prolite_variants_are_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            self.assertEqual(service._normalize_account_type("prolite"), "ProLite")
            self.assertEqual(service._normalize_account_type("pro_lite"), "ProLite")

    def test_search_account_type_ignores_unrelated_scalar_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            self.assertIsNone(
                service._search_account_type(
                    {
                        "amr": ["pwd", "otp", "mfa"],
                        "chatgpt_compute_residency": "no_constraint",
                        "chatgpt_data_residency": "no_constraint",
                        "user_id": "user-I52GFfLGFM0dokFk2dBiKEBn",
                    }
                )
            )

    def test_add_account_items_preserves_codex_source_and_plan_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))

            result = service.add_account_items([
                {"accessToken": "token-1", "type": "codex", "plan_type": "plus"}
            ])

            self.assertEqual(result["added"], 1)
            account = service.get_account("token-1")
            self.assertIsNotNone(account)
            self.assertEqual(account["source_type"], "codex")
            self.assertEqual(account["export_type"], "codex")
            self.assertEqual(account["type"], "Plus")

    def test_add_accounts_uses_account_records_payload_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))

            result = service.add_accounts(
                ["token-1"],
                [{"accessToken": "token-1", "source_type": "codex", "plan_type": "team"}],
            )

            self.assertEqual(result["added"], 1)
            account = service.get_account("token-1")
            self.assertIsNotNone(account)
            self.assertEqual(account["source_type"], "codex")
            self.assertEqual(account["type"], "Team")

    def test_oauth_payload_with_refresh_token_is_codex_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))

            result = service.add_account_items([{
                "access_token": "token-1",
                "refresh_token": "rt-1",
                "id_token": "id-1",
                "account_id": "acc-1",
                "plan_type": "plus",
            }])

            self.assertEqual(result["added"], 1)
            account = service.get_account("token-1")
            self.assertIsNotNone(account)
            self.assertEqual(account["source_type"], "codex")
            self.assertEqual(account["refresh_token"], "rt-1")
            self.assertEqual(account["id_token"], "id-1")
            self.assertEqual(account["account_id"], "acc-1")
            self.assertEqual(account["type"], "Plus")

    def test_cpa_auth_file_payload_preserves_codex_oauth_fields(self) -> None:
        payload = _account_payload_from_auth_file(
            {
                "type": "codex",
                "access_token": "token-1",
                "refresh_token": "rt-1",
                "id_token": "id-1",
                "account_id": "acc-1",
                "email": "a@example.com",
            },
            "codex-account.json",
        )

        self.assertIsNotNone(payload)
        self.assertEqual(payload["access_token"], "token-1")
        self.assertEqual(payload["refresh_token"], "rt-1")
        self.assertEqual(payload["id_token"], "id-1")
        self.assertEqual(payload["account_id"], "acc-1")
        self.assertEqual(payload["source_type"], "codex")
        self.assertEqual(payload["cpa_file_name"], "codex-account.json")

    def test_sub2api_account_payload_preserves_credentials(self) -> None:
        payload = _account_payload_from_remote(
            {
                "id": 42,
                "name": "a@example.com",
                "platform": "openai",
                "type": "oauth",
                "credentials": {
                    "access_token": "token-1",
                    "refresh_token": "rt-1",
                    "id_token": "id-1",
                    "chatgpt_account_id": "acc-1",
                    "plan_type": "team",
                },
            },
            "42",
        )

        self.assertEqual(payload["access_token"], "token-1")
        self.assertEqual(payload["refresh_token"], "rt-1")
        self.assertEqual(payload["id_token"], "id-1")
        self.assertEqual(payload["chatgpt_account_id"], "acc-1")
        self.assertEqual(payload["source_type"], "codex")
        self.assertEqual(payload["plan_type"], "team")
        self.assertEqual(payload["sub2api_account_id"], "42")

    def test_mark_image_result_does_not_consume_unknown_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_accounts(["token-1"])
            service.update_account(
                "token-1",
                {
                    "status": "正常",
                    "quota": 0,
                    "image_quota_unknown": True,
                },
            )

            updated = service.mark_image_result("token-1", success=True)

            self.assertIsNotNone(updated)
            self.assertEqual(updated["quota"], 0)
            self.assertEqual(updated["status"], "正常")
            self.assertTrue(updated["image_quota_unknown"])

    def test_mark_image_rate_limited_uses_codex_reset_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_accounts(["token-1"])
            service.update_account(
                "token-1",
                {
                    "status": "正常",
                    "quota": 0,
                    "image_quota_unknown": True,
                },
            )

            before = datetime.now(timezone.utc)
            updated = service.mark_image_rate_limited(
                "token-1",
                error="status=429",
                headers={
                    "x-codex-primary-used-percent": "100",
                    "x-codex-primary-reset-after-seconds": "60",
                    "x-codex-primary-window-minutes": "300",
                    "x-codex-secondary-used-percent": "10",
                    "x-codex-secondary-reset-after-seconds": "3600",
                    "x-codex-secondary-window-minutes": "10080",
                },
            )
            after = datetime.now(timezone.utc)

            self.assertIsNotNone(updated)
            self.assertEqual(updated["status"], "限流")
            self.assertEqual(updated["fail"], 1)
            reset_at = AccountService._parse_datetime(updated["rate_limit_reset_at"])
            self.assertIsNotNone(reset_at)
            self.assertGreaterEqual(reset_at, before + timedelta(seconds=60))
            self.assertLessEqual(reset_at, after + timedelta(seconds=60))
            self.assertFalse(AccountService._is_image_account_available(updated))

    def test_get_available_access_token_skips_invalid_probe_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "bad-token", "quota": 1, "image_quota_unknown": True},
                {"access_token": "good-token", "quota": 1, "image_quota_unknown": True},
            ])
            invalidated = []

            from services import account_service as account_module
            from services.openai_backend_api import InvalidAccessTokenError

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def probe_user(self, timeout_secs: float = 5) -> dict:
                    if self.access_token == "bad-token":
                        raise InvalidAccessTokenError("status=401 token_revoked")
                    return {"id": "user-1"}

            service.refresh_oauth_access_token = lambda token, force=False: ""
            service.invalidate_token = lambda token, event: invalidated.append((token, event)) or False

            with (
                mock.patch.dict(account_module.config.data, {
                    "image_probe_timeout_secs": 5,
                    "image_probe_success_ttl_secs": 5,
                }),
                mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend),
            ):
                token = service.get_available_access_token()

            self.assertEqual(token, "good-token")
            self.assertEqual(invalidated, [("bad-token", "get_available_access_token")])

    def test_get_available_access_token_uses_recent_success_probe_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "token-1", "quota": 1, "image_quota_unknown": True},
            ])
            calls = []

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def probe_user(self, timeout_secs: float = 5) -> dict:
                    calls.append((self.access_token, timeout_secs))
                    return {"id": "user-1", "email": "u@example.com"}

                def get_user_info(self) -> dict:
                    raise AssertionError("full refresh should not run in image selection")

            from services import account_service as account_module

            with (
                mock.patch.dict(account_module.config.data, {
                    "image_probe_success_ttl_secs": 5,
                    "image_probe_timeout_secs": 5,
                }),
                mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend),
            ):
                self.assertEqual(service.get_available_access_token(), "token-1")
                self.assertEqual(service.get_available_access_token(), "token-1")

            self.assertEqual(calls, [("token-1", 5)])

    def test_get_available_access_token_reprobes_after_success_ttl_expires(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "token-1", "quota": 1, "image_quota_unknown": True},
            ])
            service._image_probe_success_at["token-1"] = datetime.now(timezone.utc) - timedelta(seconds=10)
            calls = []

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def probe_user(self, timeout_secs: float = 5) -> dict:
                    calls.append(self.access_token)
                    return {"id": "user-1"}

                def get_user_info(self) -> dict:
                    raise AssertionError("full refresh should not run in image selection")

            from services import account_service as account_module

            with (
                mock.patch.dict(account_module.config.data, {
                    "image_probe_success_ttl_secs": 5,
                    "image_probe_timeout_secs": 5,
                }),
                mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend),
            ):
                self.assertEqual(service.get_available_access_token(), "token-1")

            self.assertEqual(calls, ["token-1"])

    def test_get_available_access_token_forces_oauth_refresh_on_probe_401(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "old-token", "quota": 1, "image_quota_unknown": True, "refresh_token": "rt-1"},
                {"access_token": "fresh-token", "quota": 1, "image_quota_unknown": True, "refresh_token": "rt-1"},
            ])
            refresh_calls = []

            from services.openai_backend_api import InvalidAccessTokenError

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def probe_user(self, timeout_secs: float = 5) -> dict:
                    if self.access_token == "old-token":
                        raise InvalidAccessTokenError("status=401 token_revoked")
                    return {"id": "user-1"}

            def fake_refresh(token: str, *, force: bool = False) -> str:
                refresh_calls.append((token, force))
                return "fresh-token"

            from services import account_service as account_module

            service.refresh_oauth_access_token = fake_refresh
            with (
                mock.patch.dict(account_module.config.data, {"image_probe_timeout_secs": 5}),
                mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend),
            ):
                self.assertEqual(service.get_available_access_token(), "fresh-token")

            self.assertEqual(refresh_calls, [("old-token", True)])

    def test_get_available_access_token_marks_429_and_tries_next_account(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "limited-token", "quota": 1, "image_quota_unknown": True},
                {"access_token": "good-token", "quota": 1, "image_quota_unknown": True},
            ])

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def probe_user(self, timeout_secs: float = 5) -> dict:
                    if self.access_token == "limited-token":
                        raise UpstreamHTTPError("/backend-api/me", 429, {"error": "rate_limit_exceeded"})
                    return {"id": "user-1"}

            from services import account_service as account_module

            with (
                mock.patch.dict(account_module.config.data, {"image_probe_timeout_secs": 5}),
                mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend),
            ):
                self.assertEqual(service.get_available_access_token(), "good-token")

            self.assertEqual(service.get_account("limited-token")["status"], "限流")

    def test_get_available_access_token_skips_recent_probe_network_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "slow-token", "quota": 1, "image_quota_unknown": True},
                {"access_token": "good-token", "quota": 1, "image_quota_unknown": True},
            ])
            calls = []

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def probe_user(self, timeout_secs: float = 5) -> dict:
                    calls.append(self.access_token)
                    if self.access_token == "slow-token":
                        raise RuntimeError("temporary network timeout")
                    return {"id": "user-1"}

            from services import account_service as account_module

            with (
                mock.patch.dict(account_module.config.data, {
                    "image_probe_failure_ttl_secs": 10,
                    "image_probe_timeout_secs": 5,
                }),
                mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend),
            ):
                self.assertEqual(service.get_available_access_token(), "good-token")
                self.assertEqual(service.get_available_access_token(), "good-token")

            self.assertEqual(calls, ["slow-token", "good-token"])

    def test_list_refresh_candidate_tokens_includes_limited_and_stale_active_accounts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            stale = (datetime.now(timezone.utc) - timedelta(seconds=400)).isoformat()
            fresh = datetime.now(timezone.utc).isoformat()
            service.add_account_items([
                {"access_token": "limited-token", "status": "限流", "quota": 0, "image_quota_unknown": True, "remote_info_refreshed_at": fresh},
                {"access_token": "stale-token", "status": "正常", "quota": 1, "remote_info_refreshed_at": stale},
                {"access_token": "fresh-token", "status": "正常", "quota": 1, "remote_info_refreshed_at": fresh},
                {"access_token": "disabled-token", "status": "禁用", "quota": 1, "remote_info_refreshed_at": stale},
            ])

            from services import account_service as account_module

            with mock.patch.dict(account_module.config.data, {"account_info_refresh_ttl_secs": 300}):
                self.assertEqual(
                    set(service.list_refresh_candidate_tokens()),
                    {"limited-token", "stale-token"},
                )

    def test_refresh_oauth_access_token_skips_when_not_near_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            expires_at = int((datetime.now(timezone.utc) + timedelta(minutes=30)).timestamp())
            service.add_account_items([
                {"access_token": "token-1", "refresh_token": "rt-1", "expires_at": expires_at},
            ])

            from services import account_service as account_module

            with (
                mock.patch.dict(account_module.config.data, {"codex_oauth_refresh_skew_secs": 300}),
                mock.patch("services.openai_backend_api.refresh_codex_oauth_token") as refresh,
            ):
                self.assertEqual(service.refresh_oauth_access_token("token-1"), "")

            refresh.assert_not_called()

    def test_refresh_oauth_access_token_refreshes_when_near_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            expires_at = int((datetime.now(timezone.utc) + timedelta(seconds=30)).timestamp())
            service.add_account_items([
                {"access_token": "old-token", "refresh_token": "rt-1", "expires_at": expires_at},
            ])

            from services import account_service as account_module

            with (
                mock.patch.dict(account_module.config.data, {"codex_oauth_refresh_skew_secs": 300}),
                mock.patch("services.openai_backend_api.refresh_codex_oauth_token") as refresh,
            ):
                refresh.return_value = {
                    "access_token": "new-token",
                    "refresh_token": "rt-2",
                    "expires_at": int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()),
                }
                self.assertEqual(service.refresh_oauth_access_token("old-token"), "new-token")

            refresh.assert_called_once()
            self.assertIsNone(service.get_account("old-token"))
            self.assertIsNotNone(service.get_account("new-token"))

    def test_fetch_remote_info_uses_refreshed_oauth_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "old-token", "refresh_token": "rt-1", "id_token": "id-1", "quota": 1},
                {"access_token": "fresh-token", "refresh_token": "rt-1", "id_token": "id-1", "quota": 1},
            ])
            backend_tokens = []

            from services.openai_backend_api import InvalidAccessTokenError

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token
                    backend_tokens.append(access_token)

                def get_user_info(self) -> dict:
                    if self.access_token == "old-token":
                        raise InvalidAccessTokenError("status=401 token_revoked")
                    return {
                        "status": "正常",
                        "quota": 1,
                        "image_quota_unknown": True,
                        "source_type": "codex",
                        "type": "Plus",
                    }

            service.refresh_oauth_access_token = lambda token, force=False: "fresh-token"
            with mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend):
                account = service.fetch_remote_info("old-token", "unit_test")

            self.assertEqual(backend_tokens, ["old-token", "fresh-token"])
            self.assertIsNotNone(account)
            self.assertEqual(account["access_token"], "fresh-token")

    def test_fetch_remote_info_invalidates_when_oauth_refresh_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_account_items([
                {"access_token": "old-token", "refresh_token": "rt-1", "id_token": "id-1", "quota": 1},
            ])
            invalidated = []

            from services.openai_backend_api import InvalidAccessTokenError

            class FakeBackend:
                def __init__(self, access_token: str):
                    self.access_token = access_token

                def get_user_info(self) -> dict:
                    raise InvalidAccessTokenError("status=401 token_revoked")

            service.refresh_oauth_access_token = lambda token, force=False: ""
            service.invalidate_token = lambda token, event: invalidated.append((token, event)) or False

            with mock.patch("services.openai_backend_api.OpenAIBackendAPI", FakeBackend):
                with self.assertRaises(InvalidAccessTokenError):
                    service.fetch_remote_info("old-token", "unit_test")

            self.assertEqual(invalidated, [("old-token", "unit_test")])

    def test_remove_unhealthy_accounts_removes_failed_accounts_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_accounts(["healthy-token", "failed-token"])
            service.update_account("failed-token", {"fail": 1})

            from services import account_service as account_module

            original_value = account_module.config.data.get("auto_remove_unhealthy_accounts")
            try:
                account_module.config.data["auto_remove_unhealthy_accounts"] = True
                result = service.remove_unhealthy_accounts()
            finally:
                if original_value is None:
                    account_module.config.data.pop("auto_remove_unhealthy_accounts", None)
                else:
                    account_module.config.data["auto_remove_unhealthy_accounts"] = original_value

            self.assertEqual(result["removed"], 1)
            self.assertIsNotNone(service.get_account("healthy-token"))
            self.assertIsNone(service.get_account("failed-token"))

    def test_remove_unhealthy_accounts_does_not_delete_mailboxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AccountService(JSONStorageBackend(Path(tmp_dir) / "accounts.json"))
            service.add_accounts(["failed-token"])
            service.update_account("failed-token", {"fail": 1})

            from services import account_service as account_module

            original_value = account_module.config.data.get("auto_remove_unhealthy_accounts")
            calls = []
            original_delete = service._delete_account_mailboxes
            try:
                account_module.config.data["auto_remove_unhealthy_accounts"] = True
                service._delete_account_mailboxes = lambda accounts: calls.append(accounts) or {"removed": 0, "errors": []}
                result = service.remove_unhealthy_accounts()
            finally:
                service._delete_account_mailboxes = original_delete
                if original_value is None:
                    account_module.config.data.pop("auto_remove_unhealthy_accounts", None)
                else:
                    account_module.config.data["auto_remove_unhealthy_accounts"] = original_value

            self.assertEqual(result["removed"], 1)
            self.assertEqual(calls, [])


class TokenLogTests(unittest.TestCase):
    def test_anonymize_token_hides_raw_value(self) -> None:
        token = "super-secret-token"
        token_ref = anonymize_token(token)

        self.assertTrue(token_ref.startswith("token:"))
        self.assertNotIn(token, token_ref)


class AuthServiceTests(unittest.TestCase):
    def test_create_authenticate_disable_and_delete_user_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))

            item, raw_key = service.create_key(role="user", name="Alice")

            self.assertEqual(item["role"], "user")
            self.assertEqual(item["name"], "Alice")
            self.assertEqual(item["account_tier"], "free")
            self.assertFalse(item["can_use_high_resolution"])
            self.assertTrue(item["enabled"])
            self.assertTrue(raw_key.startswith("sk-"))

            authed = service.authenticate(raw_key)
            self.assertIsNotNone(authed)
            self.assertEqual(authed["id"], item["id"])
            self.assertEqual(authed["role"], "user")
            self.assertEqual(authed["account_tier"], "free")
            self.assertIsNotNone(authed["last_used_at"])

            updated = service.update_key(item["id"], {"enabled": False}, role="user")
            self.assertIsNotNone(updated)
            self.assertFalse(updated["enabled"])
            self.assertIsNone(service.authenticate(raw_key))

            self.assertTrue(service.delete_key(item["id"], role="user"))
            self.assertFalse(service.delete_key(item["id"], role="user"))
            self.assertEqual(service.list_keys(role="user"), [])

    def test_authenticate_ignores_last_used_save_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))
            item, raw_key = service.create_key(role="user", name="Alice")

            def fail_save() -> None:
                raise OSError("disk unavailable")

            service._save = fail_save

            authed = service.authenticate(raw_key)

            self.assertIsNotNone(authed)
            self.assertEqual(authed["id"], item["id"])

    def test_user_key_account_tier_controls_public_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))

            item, raw_key = service.create_key(role="user", name="Alice", account_tier="premium")

            self.assertEqual(item["account_tier"], "premium")
            self.assertTrue(item["can_use_paid_image_accounts"])
            self.assertTrue(item["can_use_high_resolution"])

            authed = service.authenticate(raw_key)
            self.assertIsNotNone(authed)
            self.assertEqual(authed["account_tier"], "premium")
            self.assertTrue(authed["can_use_high_resolution"])

            updated = service.update_key(item["id"], {"account_tier": "free"}, role="user")
            self.assertIsNotNone(updated)
            self.assertEqual(updated["account_tier"], "free")
            self.assertFalse(updated["can_use_high_resolution"])
            self.assertIsNotNone(authed["last_used_at"])

    def test_update_user_key_replaces_raw_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))
            item, raw_key = service.create_key(role="user", name="Alice")

            updated = service.update_key(item["id"], {"key": "sk-user-custom-key"}, role="user")

            self.assertIsNotNone(updated)
            self.assertIsNone(service.authenticate(raw_key))

            authed = service.authenticate("sk-user-custom-key")
            self.assertIsNotNone(authed)
            self.assertEqual(authed["id"], item["id"])

    def test_user_key_name_must_be_unique(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))
            first, _ = service.create_key(role="user", name="Alice")
            second, _ = service.create_key(role="user", name="Bob")

            with self.assertRaisesRegex(ValueError, "这个名称已经在使用中了"):
                service.create_key(role="user", name="Alice")

            with self.assertRaisesRegex(ValueError, "这个名称已经在使用中了"):
                service.update_key(second["id"], {"name": "Alice"}, role="user")

            updated = service.update_key(first["id"], {"name": "Alice"}, role="user")
            self.assertIsNotNone(updated)
            self.assertEqual(updated["name"], "Alice")

    def test_user_key_quota_hierarchy_is_validated_on_create(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))

            with self.assertRaisesRegex(ValueError, "画图月限额不能大于画图总额度"):
                service.create_key(
                    role="user",
                    name="Alice",
                    image_monthly_quota=200,
                    image_monthly_unlimited=False,
                    image_total_quota=12,
                    image_total_unlimited=False,
                )

    def test_user_key_quota_hierarchy_is_validated_on_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = AuthService(JSONStorageBackend(Path(tmp_dir) / "accounts.json", Path(tmp_dir) / "auth_keys.json"))
            item, _ = service.create_key(
                role="user",
                name="Alice",
                image_monthly_quota=10,
                image_monthly_unlimited=False,
                image_total_quota=100,
                image_total_unlimited=False,
            )

            with self.assertRaisesRegex(ValueError, "画图月限额不能大于画图总额度"):
                service.update_key(item["id"], {"image_monthly_quota": 200}, role="user")


if __name__ == "__main__":
    unittest.main()
