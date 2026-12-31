import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cryptography.fernet import Fernet
from server_runner import DerivConnection, DemoRunner


class FakeWebSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.incoming.get()
        if raw is None:
            raise StopAsyncIteration
        return raw

    async def close(self):
        await self.incoming.put(None)


class ImmediateContractConnection:
    def __init__(self, contract):
        self.contract = contract
        self.sent_messages = 0
        self.requests = []
        self.runner = None

    async def next_message(self, timeout=1.0):
        if self.sent_messages == 0:
            self.sent_messages += 1
            return {
                "msg_type": "proposal_open_contract",
                "proposal_open_contract": dict(self.contract),
            }
        await asyncio.sleep(0)
        if self.runner is not None:
            self.runner.shutdown_requested = True
        raise asyncio.TimeoutError()

    async def request(self, payload, timeout=15.0):
        self.requests.append(dict(payload))
        return {"msg_type": "forget"}


class BurstContractConnection:
    def __init__(self, contracts):
        self.contracts = list(contracts)
        self.index = 0
        self.runner = None
        self.requests = []
        self.settlement_persisted = asyncio.Event()

    async def next_message(self, timeout=1.0):
        if self.index < len(self.contracts):
            contract = self.contracts[self.index]
            self.index += 1
            return {
                "msg_type": "proposal_open_contract",
                "proposal_open_contract": dict(contract),
            }
        try:
            await asyncio.wait_for(self.settlement_persisted.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            pass
        if self.runner is not None:
            self.runner.shutdown_requested = True
        raise asyncio.TimeoutError()

    async def request(self, payload, timeout=15.0):
        self.requests.append(dict(payload))
        return {"msg_type": "forget"}


class OneTickSettlementTests(unittest.IsolatedAsyncioTestCase):
    async def test_subscription_update_after_req_id_response_reaches_stream_consumer(self):
        websocket = FakeWebSocket()
        connection = DerivConnection(websocket)
        request_task = asyncio.create_task(connection.request({
            "proposal_open_contract": 1,
            "contract_id": 910101,
            "subscribe": 1,
        }, timeout=1.0))
        for _ in range(5):
            await asyncio.sleep(0)
        req_id = websocket.sent[0]["req_id"]

        initial = {
            "req_id": req_id,
            "msg_type": "proposal_open_contract",
            "subscription": {"id": "subscription-910101"},
            "proposal_open_contract": {
                "contract_id": 910101,
                "status": "open",
                "is_expired": 0,
                "is_sold": 0,
                "profit": "0",
            },
        }
        await websocket.incoming.put(json.dumps(initial))
        response = await asyncio.wait_for(request_task, timeout=1.0)
        self.assertEqual(response["subscription"]["id"], "subscription-910101")

        # The terminal subscription message may carry the original req_id.
        # Once the request has completed, it must be delivered to the event inbox.
        terminal = {
            "req_id": req_id,
            "msg_type": "proposal_open_contract",
            "subscription": {"id": "subscription-910101"},
            "proposal_open_contract": {
                "contract_id": 910101,
                "status": "won",
                "is_expired": 1,
                "is_sold": 0,
                "profit": "0.31",
            },
        }
        await websocket.incoming.put(json.dumps(terminal))
        streamed = await asyncio.wait_for(connection.next_message(timeout=1.0), timeout=1.0)
        self.assertEqual(streamed["proposal_open_contract"]["status"], "won")
        self.assertEqual(streamed["proposal_open_contract"]["is_expired"], 1)
        await connection.close()

    async def test_one_tick_win_and_loss_are_processed_from_first_terminal_stream_event(self):
        for status, profit, expected_outcome in (
            ("won", "0.31", "WIN"),
            ("lost", "-0.35", "LOSS"),
        ):
            with self.subTest(status=status):
                contract_id = 910102 if status == "won" else 910103
                contract = {
                    "contract_id": contract_id,
                    "status": status,
                    "is_expired": 1,
                    "is_sold": 0,
                    "profit": profit,
                    "buy_price": "0.35",
                    "entry_spot_time": 1700000000,
                    "exit_spot_time": 1700000002,
                }
                connection = ImmediateContractConnection(contract)
                runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
                runner.session = {
                    "runner_id": f"runner-one-tick-{contract_id}",
                    "client_id": f"client-one-tick-{contract_id}",
                    "symbol": "R_10",
                    "state": {},
                }
                runner.session["state"] = runner.state_defaults()
                runner.config = {"max_loss": 35.0, "max_martingale_levels": 5}
                runner.desired_state = "RUNNING"
                runner.connection = connection
                connection.runner = runner
                runner.active_contracts[str(contract_id)] = {
                    "direction": "EVEN",
                    "type": "DIGITEVEN",
                    "amount": 0.35,
                    "symbol": "R_10",
                    "forecastId": f"forecast-{contract_id}",
                    "predictionEpoch": 1700000000,
                    "purchaseEpoch": 1700000000,
                    "subscriptionId": f"subscription-{contract_id}",
                    "subscriptionSource": "proposal_open_contract",
                }
                runner._sync_active_contract_state()
                result_received = asyncio.Event()
                recorded = []

                async def fake_api_post(path, payload, *, internal=False):
                    if path == "/api/neural/trade_result":
                        recorded.append(dict(payload))
                        result_received.set()
                        return {"operation_prequential": {"status": "SAVED", "samples": 1}}
                    if path == "/api/runner/internal/update":
                        state = payload.get("state", {})
                        return {
                            "ok": True,
                            "persisted_event_seq": state.get("eventSeq", 0),
                            "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
                        }
                    raise AssertionError("Unexpected API path: " + path)

                runner.api_post = fake_api_post
                await runner.stream_loop()
                settlement_tasks = list(runner.settlement_tasks.values())
                if settlement_tasks:
                    await asyncio.gather(*settlement_tasks)
                await asyncio.wait_for(result_received.wait(), timeout=0.5)

                self.assertEqual(len(recorded), 1)
                self.assertEqual(recorded[0]["contract_id"], str(contract_id))
                self.assertEqual(recorded[0]["profit"], float(profit))
                self.assertIn(str(contract_id), runner.session["state"]["settledIds"])
                settled_event = next(
                    event for event in runner.session["state"]["events"]
                    if event["type"] == "TRADE_SETTLED"
                )
                self.assertEqual(settled_event["details"]["outcome"], expected_outcome)
                self.assertNotIn(str(contract_id), runner.active_contracts)
                self.assertIn({"forget": f"subscription-{contract_id}"}, connection.requests)


    async def test_terminal_tick_update_is_not_dropped_behind_queued_open_update(self):
        contract_id = 910104
        open_contract = {
            "contract_id": contract_id,
            "status": "open",
            "is_expired": 0,
            "is_sold": 0,
            "profit": "0",
        }
        terminal_contract = {
            "contract_id": contract_id,
            "status": "won",
            "is_expired": 1,
            "is_sold": 0,
            "profit": "0.31",
            "buy_price": "0.35",
            "entry_spot_time": 1700000000,
            "exit_spot_time": 1700000002,
        }
        connection = BurstContractConnection([open_contract, terminal_contract])
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": f"runner-burst-one-tick-{contract_id}",
            "client_id": f"client-burst-one-tick-{contract_id}",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {"max_loss": 35.0, "max_martingale_levels": 5}
        runner.desired_state = "RUNNING"
        runner.connection = connection
        connection.runner = runner
        runner.active_contracts[str(contract_id)] = {
            "direction": "EVEN",
            "type": "DIGITEVEN",
            "amount": 0.35,
            "symbol": "R_10",
            "forecastId": f"forecast-{contract_id}",
            "predictionEpoch": 1700000000,
            "purchaseEpoch": 1700000000,
            "subscriptionId": f"subscription-{contract_id}",
            "subscriptionSource": "proposal_open_contract",
        }
        runner._sync_active_contract_state()
        result_received = asyncio.Event()
        finalized = asyncio.Event()
        recorded = []

        async def fake_api_post(path, payload, *, internal=False):
            if path == "/api/neural/trade_result":
                recorded.append(dict(payload))
                result_received.set()
                return {"operation_prequential": {"status": "SAVED", "samples": 1}}
            if path == "/api/runner/internal/update":
                state = payload.get("state", {})
                if str(contract_id) in {str(item) for item in state.get("settledIds", [])}:
                    finalized.set()
                    connection.settlement_persisted.set()
                return {
                    "ok": True,
                    "persisted_event_seq": state.get("eventSeq", 0),
                    "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
                }
            raise AssertionError("Unexpected API path: " + path)

        runner.api_post = fake_api_post
        await runner.stream_loop()
        await asyncio.wait_for(result_received.wait(), timeout=0.5)
        await asyncio.wait_for(finalized.wait(), timeout=0.5)
        await asyncio.sleep(0)

        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0]["contract_id"], str(contract_id))
        self.assertAlmostEqual(recorded[0]["profit"], 0.31, places=8)
        self.assertNotIn(str(contract_id), runner.active_contracts)
        self.assertIn(str(contract_id), runner.session["state"]["settledIds"])
        self.assertFalse(runner.pending_settlement_updates)
        self.assertIn({"forget": f"subscription-{contract_id}"}, connection.requests)


if __name__ == "__main__":
    unittest.main()
