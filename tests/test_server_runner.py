import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server_runner import (
    account_records,
    is_demo_account,
    last_digit_from_quote,
    validate_demo_ws_url,
    RunnerError,
)


class ServerRunnerTests(unittest.TestCase):
    def test_last_digit_uses_market_precision(self):
        self.assertEqual(last_digit_from_quote("1234.5678", 2), 7)
        self.assertEqual(last_digit_from_quote("101.20", 2), 0)
        self.assertEqual(last_digit_from_quote("101", 0), 1)

    def test_invalid_quotes_do_not_create_digits(self):
        self.assertIsNone(last_digit_from_quote(None, 2))
        self.assertIsNone(last_digit_from_quote("not-a-price", 2))

    def test_only_demo_websocket_endpoint_is_accepted(self):
        valid = "wss://api.derivws.com/trading/v1/options/ws/demo?otp=one-time-token"
        self.assertEqual(validate_demo_ws_url(valid), valid)
        invalid_urls = [
            "wss://api.derivws.com/trading/v1/options/ws/real?otp=token",
            "wss://example.com/trading/v1/options/ws/demo?otp=token",
            "https://api.derivws.com/trading/v1/options/ws/demo?otp=token",
            "wss://api.derivws.com/trading/v1/options/ws/demo",
            "wss://user:password@api.derivws.com/trading/v1/options/ws/demo?otp=token",
        ]
        for url in invalid_urls:
            with self.subTest(url=url):
                with self.assertRaises(RunnerError):
                    validate_demo_ws_url(url)

    def test_account_records_only_returns_objects(self):
        body = {"data": {"accounts": [{"account_id": "VRTC1234"}, "bad", 3]}}
        self.assertEqual(account_records(body), [{"account_id": "VRTC1234"}])

    def test_demo_detection_does_not_accept_real_account(self):
        self.assertTrue(is_demo_account({"account_type": "demo"}))
        self.assertTrue(is_demo_account({"is_virtual": True}))
        self.assertFalse(is_demo_account({"account_type": "real"}))
        self.assertFalse(is_demo_account({"account_id": "CR123456"}))


if __name__ == "__main__":
    unittest.main()
