import asyncio
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cryptography.fernet import Fernet
from server_runner import (
    DemoRunner,
    CONTROL_POLL_SECONDS,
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

    def test_control_and_ui_reconciliation_interval_is_two_seconds(self):
        self.assertEqual(CONTROL_POLL_SECONDS, 2.0)

    def test_worker_event_journal_is_ordered_bounded_and_persistable(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-sync-test",
            "state": {},
        }
        state = runner.state_defaults()
        runner.session["state"] = state

        prediction = runner.record_event(
            "PREDICTION", "Previsão PAR no tick 12.", seq=12, decision="EVEN"
        )
        opened = runner.record_event(
            "TRADE_OPENED", "Contrato aberto.", contract_id="contract-1"
        )
        settled = runner.record_event(
            "TRADE_SETTLED", "Contrato liquidado.", contract_id="contract-1",
            outcome="WIN", profit=0.8, operation_prequential_status="SCORED",
        )

        self.assertEqual([prediction["id"], opened["id"], settled["id"]], [1, 2, 3])
        self.assertEqual(state["eventSeq"], 3)
        self.assertEqual(state["events"][-1]["details"]["operation_prequential_status"], "SCORED")
        timed_event = runner.record_event(
            "TRADE_OPENED", "Entrada confirmada.",
            timing={"queue_wait_ms": 1.25, "model_ms": 12.5, "persistence_ms": None},
        )
        self.assertEqual(timed_event["details"]["timing"]["queue_wait_ms"], 1.25)
        self.assertIsNone(timed_event["details"]["timing"]["persistence_ms"])
        state["events"] = state["events"][-1:]
        restored = runner.state_defaults()
        self.assertEqual(restored["eventSeq"], 4)
        self.assertEqual(len(restored["events"]), 1)

    def test_demo_detection_does_not_accept_real_account(self):
        self.assertTrue(is_demo_account({"account_type": "demo"}))
        self.assertTrue(is_demo_account({"is_virtual": True}))
        self.assertFalse(is_demo_account({"account_type": "real"}))
        self.assertFalse(is_demo_account({"account_id": "CR123456"}))



class RunnerTelemetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_forecast_keeps_its_own_latency_telemetry(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-telemetry-test",
            "client_id": "telemetry-client",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.tick_queue = asyncio.Queue()
        runner.desired_state = "PAUSED"
        runner.last_deriv_epoch = 1699999998
        captured = {}

        async def fake_api_post(path, payload, *, internal=False):
            captured["path"] = path
            captured["payload"] = payload
            return {
                "ok": True,
                "seq": 1,
                "ensemble": {
                    "decision": "WAIT", "p_even": 0.51, "p_odd": 0.49,
                    "votes_even": 3, "votes_odd": 3, "votes_neutral": 0,
                },
                "new_forecast": {"forecast_id": "forecast-telemetry-1"},
                "forecast_count": 1,
                "server_processing_ms": 26.0,
                "model_processing_ms": 18.0,
                "persistence_ms": 4.0,
                "lock_wait_ms": 1.0,
                "tick_timing": {
                    "worker_to_server_ms": 2.0,
                    "lock_wait_ms": 1.0,
                    "model_ms": 18.0,
                    "server_compute_ms": 19.0,
                    "persistence_ms": 4.0,
                    "server_total_ms": 26.0,
                },
            }

        runner.api_post = fake_api_post
        await runner.handle_tick(
            {"symbol": "R_10", "pip_size": 2, "quote": "1234.56", "epoch": 1700000000, "id": "tick-1"},
            received_at=time.time(),
            received_monotonic=time.perf_counter(),
            received_counter=1,
            arrival_interval_ms=2000.0,
        )

        self.assertEqual(captured["path"], "/api/neural/tick")
        self.assertEqual(captured["payload"]["worker_arrival_interval_ms"], 2000.0)
        history = runner.session["state"]["tickTelemetryHistory"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["forecast_id"], "forecast-telemetry-1")
        self.assertEqual(history[0]["seq"], 1)
        timing = history[0]["timing"]
        self.assertEqual(timing["model_ms"], 18.0)
        self.assertEqual(timing["persistence_ms"], 4.0)
        self.assertGreaterEqual(timing["api_round_trip_ms"], 0.0)
        self.assertEqual(runner.session["state"]["lastTickTelemetry"]["forecast_id"], "forecast-telemetry-1")


    async def test_worker_discards_ticks_unless_deriv_epoch_interval_is_exactly_two_seconds(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-cadence-test",
            "client_id": "cadence-client",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.tick_queue = asyncio.Queue()
        runner.desired_state = "RUNNING"
        api_calls = []
        trade_calls = []

        async def fake_api_post(path, payload, *, internal=False):
            api_calls.append(dict(payload))
            seq = int(payload["seq"])
            return {
                "ok": True,
                "seq": seq,
                "ensemble": {
                    "decision": "EVEN", "p_even": 0.55, "p_odd": 0.45,
                    "votes_even": 4, "votes_odd": 2, "votes_neutral": 0,
                    "decision_probability": 0.55,
                    "professor": {"context_key": "test"},
                },
                "new_forecast": {"forecast_id": f"forecast-{seq}"},
                "forecast_count": seq,
                "eligible_for_demo_trade": True,
                "server_processing_ms": 10.0,
                "model_processing_ms": 6.0,
                "persistence_ms": 1.0,
                "lock_wait_ms": 0.5,
                "tick_timing": {
                    "worker_to_server_ms": 1.0,
                    "lock_wait_ms": 0.5,
                    "model_ms": 6.0,
                    "server_compute_ms": 6.5,
                    "persistence_ms": 1.0,
                    "server_total_ms": 10.0,
                },
            }

        async def fake_maybe_trade(result, prediction):
            trade_calls.append(prediction["seq"])

        runner.api_post = fake_api_post
        runner.maybe_trade = fake_maybe_trade
        epochs = [1700000000, 1700000001, 1700000003, 1700000006, 1700000008]
        for index, epoch in enumerate(epochs, start=1):
            await runner.handle_tick(
                {
                    "symbol": "R_10",
                    "pip_size": 2,
                    "quote": "1234.56",
                    "epoch": epoch,
                    "id": f"tick-{index}",
                },
                received_at=time.time(),
                received_monotonic=time.perf_counter(),
                received_counter=index,
                arrival_interval_ms=2000.0,
            )
            await asyncio.sleep(0)

        self.assertEqual([call["deriv_epoch"] for call in api_calls], [1700000003, 1700000008])
        self.assertEqual([call["seq"] for call in api_calls], [1, 2])
        self.assertEqual([call["worker_tick_interval_ms"] for call in api_calls], [2000.0, 2000.0])
        self.assertEqual(trade_calls, [1, 2])
        self.assertEqual(runner.seq, 2)
        self.assertEqual(runner.last_deriv_epoch, 1700000008)


class RunnerEventSyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_sends_only_unacknowledged_events_and_advances_after_commit(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-event-cursor-test",
            "state": {
                "eventSeq": 1,
                "persistedEventSeq": 1,
                "persistedTelemetrySeq": 9,
                "tickTelemetryHistory": [
                    {"forecast_id": "f9", "seq": 9, "timing": {"model_ms": 1.0}},
                    {"forecast_id": "f10", "seq": 10, "timing": {"model_ms": 2.0}},
                ],
                "events": [
                    {"id": 1, "type": "PREDICTION"},
                    {"id": 2, "type": "ENTRY_SUBMITTED"},
                    {"id": 3, "type": "TRADE_SETTLED"},
                ],
            },
        }
        captured = {}

        async def fake_api_post(path, payload, *, internal=False):
            captured["path"] = path
            captured["payload"] = payload
            captured["internal"] = internal
            return {"ok": True, "persisted_event_seq": 3, "persisted_telemetry_seq": 10}

        runner.api_post = fake_api_post
        await runner.update("RUNNING")

        self.assertEqual(captured["path"], "/api/runner/internal/update")
        self.assertTrue(captured["internal"])
        self.assertEqual(
            [row["id"] for row in captured["payload"]["state"]["events"]],
            [2, 3],
        )
        self.assertEqual(runner.session["state"]["persistedEventSeq"], 3)
        self.assertEqual(
            captured["payload"]["state"]["tickTelemetryHistory"],
            [{"forecast_id": "f10", "seq": 10, "timing": {"model_ms": 2.0}}],
        )
        self.assertEqual(runner.session["state"]["persistedTelemetrySeq"], 10)
        self.assertEqual(runner.session["state"]["eventSeq"], 3)


if __name__ == "__main__":
    unittest.main()
