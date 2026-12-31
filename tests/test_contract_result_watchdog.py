import asyncio
import inspect
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cryptography.fernet import Fernet
import server_runner
from server_runner import DemoRunner, CONTRACT_RESULT_WATCHDOG_SECONDS


class WatchdogConnection:
    def __init__(self, snapshot_response, refresh_response=None, block_refresh=False):
        self.snapshot_response = snapshot_response
        self.refresh_response = refresh_response or snapshot_response
        self.block_refresh = block_refresh
        self.requests = []
        self.snapshot_requested = asyncio.Event()
        self.refresh_requested = asyncio.Event()
        self.release_refresh = asyncio.Event()

    async def request(self, payload, timeout=15.0):
        self.requests.append(dict(payload))
        if payload.get("forget"):
            return {"msg_type": "forget"}
        if payload.get("proposal_open_contract") == 1:
            if payload.get("subscribe") == 1:
                self.refresh_requested.set()
                if self.block_refresh:
                    await self.release_refresh.wait()
                return self.refresh_response
            self.snapshot_requested.set()
            return self.snapshot_response
        return {"msg_type": "ok"}


def make_runner(contract_id, connection):
    runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
    runner.session = {
        "runner_id": "runner-result-watchdog-test",
        "client_id": "client-result-watchdog-test",
        "symbol": "R_10",
        "state": {},
    }
    runner.session["state"] = runner.state_defaults()
    runner.config = {"max_loss": 35.0, "max_martingale_levels": 5}
    runner.desired_state = "RUNNING"
    runner.connection = connection
    runner.active_contracts[str(contract_id)] = {
        "direction": "EVEN",
        "type": "DIGITEVEN",
        "amount": 0.35,
        "symbol": "R_10",
        "forecastId": f"forecast-{contract_id}",
        "predictionEpoch": 1700000000,
        "purchaseEpoch": 1700000000,
        "subscriptionId": f"old-subscription-{contract_id}",
        "subscriptionSource": "proposal_open_contract",
    }
    runner._sync_active_contract_state()
    return runner


class ContractResultWatchdogTests(unittest.IsolatedAsyncioTestCase):
    async def test_four_second_watchdog_recovers_terminal_result_from_snapshot(self):
        contract_id = 910001
        terminal = {
            "contract_id": contract_id,
            "status": "won",
            "is_expired": 1,
            "is_sold": 0,
            "profit": "0.31",
            "buy_price": "0.35",
            "entry_spot_time": 1700000000,
            "exit_spot_time": 1700000001,
        }
        connection = WatchdogConnection({"proposal_open_contract": terminal})
        runner = make_runner(contract_id, connection)
        recorded_results = []
        finalized = asyncio.Event()

        async def fake_api_post(path, payload, *, internal=False):
            if path == "/api/neural/trade_result":
                recorded_results.append(dict(payload))
                return {"operation_prequential": {"status": "SAVED", "samples": 1}}
            if path == "/api/runner/internal/update":
                state = payload.get("state", {})
                if str(contract_id) in {str(value) for value in state.get("settledIds", [])}:
                    finalized.set()
                return {
                    "ok": True,
                    "persisted_event_seq": state.get("eventSeq", 0),
                    "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
                }
            raise AssertionError("Unexpected API path: " + path)

        runner.api_post = fake_api_post
        with patch.object(server_runner, "CONTRACT_RESULT_WATCHDOG_SECONDS", 0.01):
            runner._schedule_contract_watchdog(str(contract_id))
            await asyncio.wait_for(connection.snapshot_requested.wait(), timeout=1.0)
            await asyncio.wait_for(finalized.wait(), timeout=1.0)
            task = runner.contract_watchdog_tasks.get(str(contract_id))
            if task is not None:
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1.0)

        self.assertEqual(len(recorded_results), 1)
        self.assertEqual(recorded_results[0]["contract_id"], str(contract_id))
        self.assertAlmostEqual(recorded_results[0]["profit"], 0.31, places=8)
        self.assertNotIn(str(contract_id), runner.active_contracts)
        self.assertIn(str(contract_id), runner.session["state"]["settledIds"])
        self.assertIn(
            {"forget": f"old-subscription-{contract_id}"},
            connection.requests,
        )

    async def test_open_snapshot_rebuilds_the_contract_subscription(self):
        contract_id = 910002
        open_contract = {
            "contract_id": contract_id,
            "status": "open",
            "is_expired": 0,
            "is_sold": 0,
            "profit": "0",
            "buy_price": "0.35",
        }
        connection = WatchdogConnection(
            {"proposal_open_contract": open_contract},
            {
                "msg_type": "proposal_open_contract",
                "subscription": {"id": "fresh-subscription"},
                "proposal_open_contract": open_contract,
            },
            block_refresh=True,
        )
        runner = make_runner(contract_id, connection)
        with patch.object(server_runner, "CONTRACT_RESULT_WATCHDOG_SECONDS", 0.01):
            runner._schedule_contract_watchdog(str(contract_id))
            await asyncio.wait_for(connection.refresh_requested.wait(), timeout=1.0)
            runner.shutdown_requested = True
            connection.release_refresh.set()
            task = runner.contract_watchdog_tasks.get(str(contract_id))
            if task is not None:
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1.0)

        requests = connection.requests
        self.assertTrue(any(row.get("proposal_open_contract") == 1 and "subscribe" not in row for row in requests))
        self.assertIn({"forget": f"old-subscription-{contract_id}"}, requests)
        self.assertTrue(any(row.get("proposal_open_contract") == 1 and row.get("subscribe") == 1 for row in requests))
        self.assertEqual(
            runner.active_contracts[str(contract_id)]["subscriptionId"],
            "fresh-subscription",
        )
        self.assertEqual(
            runner.active_contracts[str(contract_id)]["subscriptionSource"],
            "proposal_open_contract",
        )

    async def test_live_contract_update_resets_the_four_second_silence_window(self):
        contract_id = 910003
        open_contract = {
            "contract_id": contract_id,
            "status": "open",
            "is_expired": 0,
            "is_sold": 0,
            "profit": "0",
        }
        connection = WatchdogConnection({"proposal_open_contract": open_contract})
        runner = make_runner(contract_id, connection)
        with patch.object(server_runner, "CONTRACT_RESULT_WATCHDOG_SECONDS", 0.08):
            runner._schedule_contract_watchdog(str(contract_id))
            await asyncio.sleep(0.05)
            runner._schedule_contract_update(open_contract)
            await asyncio.sleep(0.05)
            self.assertFalse(connection.snapshot_requested.is_set())
            runner.shutdown_requested = True
            runner._stop_contract_watchdog(str(contract_id))
            task = runner.contract_watchdog_tasks.get(str(contract_id))
            if task is not None:
                await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1.0)

    async def test_slow_control_poll_does_not_block_contract_websocket_dispatch(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.connection = None
        control_started = asyncio.Event()
        control_release = asyncio.Event()
        contract_dispatched = asyncio.Event()

        class OneMessageConnection:
            async def next_message(self, timeout=1.0):
                await asyncio.sleep(0)
                runner.shutdown_requested = True
                return {
                    "msg_type": "proposal_open_contract",
                    "proposal_open_contract": {"contract_id": 910004, "status": "won"},
                }

        async def slow_control_poll():
            control_started.set()
            await control_release.wait()

        runner.connection = OneMessageConnection()
        runner._control_poll_loop = slow_control_poll
        runner._schedule_contract_update = lambda contract: contract_dispatched.set()
        await runner.stream_loop()

        self.assertTrue(control_started.is_set())
        self.assertTrue(contract_dispatched.is_set())
        control_release.set()

    def test_worker_and_ui_use_four_second_result_watchdog(self):
        self.assertEqual(CONTRACT_RESULT_WATCHDOG_SECONDS, 4.0)
        root = Path(__file__).resolve().parents[1]
        html = (root / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn(
            "serverRunnerPollTimer=setInterval(()=>pollServerRunner(false),4000);",
            html,
        )
        self.assertNotIn(
            "serverRunnerPollTimer=setInterval(()=>pollServerRunner(false),5000);",
            html,
        )
        stream_source = inspect.getsource(DemoRunner.stream_loop)
        control_source = inspect.getsource(DemoRunner._control_poll_loop)
        self.assertIn("control_poller = asyncio.create_task(self._control_poll_loop())", stream_source)
        self.assertIn("await self.update(self.runtime_status())", control_source)
        self.assertIn("await self.get_lease()", control_source)
        self.assertNotIn("await self.get_lease()", stream_source)


if __name__ == "__main__":
    unittest.main()
