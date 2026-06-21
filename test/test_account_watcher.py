import unittest


class AccountWatcherTests(unittest.TestCase):
    def test_limited_account_watcher_uses_config_value_as_seconds(self) -> None:
        from api import support

        waits = []

        class StopEvent:
            def __init__(self) -> None:
                self.waits = 0

            def is_set(self) -> bool:
                return self.waits > 0

            def wait(self, timeout: float) -> bool:
                waits.append(timeout)
                self.waits += 1
                return True

        class FakeAccountService:
            def list_limited_tokens(self) -> list[str]:
                return []

        old_interval = support.config.data.get("refresh_account_interval_minute")
        old_unhealthy = support.config.data.get("auto_remove_unhealthy_accounts")
        old_account_service = support.account_service
        try:
            support.config.data["refresh_account_interval_minute"] = 7
            support.config.data["auto_remove_unhealthy_accounts"] = False
            support.account_service = FakeAccountService()

            thread = support.start_limited_account_watcher(StopEvent())
            thread.join(timeout=1)
        finally:
            support.account_service = old_account_service
            if old_interval is None:
                support.config.data.pop("refresh_account_interval_minute", None)
            else:
                support.config.data["refresh_account_interval_minute"] = old_interval
            if old_unhealthy is None:
                support.config.data.pop("auto_remove_unhealthy_accounts", None)
            else:
                support.config.data["auto_remove_unhealthy_accounts"] = old_unhealthy

        self.assertFalse(thread.is_alive())
        self.assertEqual(waits, [7])


if __name__ == "__main__":
    unittest.main()
