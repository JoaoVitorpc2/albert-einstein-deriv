import asyncio
import inspect
import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cryptography.fernet import Fernet
from server_runner import (
    DemoRunner,
    DerivConnection,
    CONTROL_POLL_SECONDS,
    MIN_BUY_INTERVAL_MS,
    account_records,
    is_demo_account,
    last_digit_from_quote,
    validate_demo_ws_url,
    RunnerError,
    expected_tick_gap,
)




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


class FakeDerivTradeConnection:
    def __init__(self, include_purchase_time=True):
        self.requests = []
        self.include_purchase_time = include_purchase_time

    async def request(self, payload, timeout=15.0):
        self.requests.append(dict(payload))
        if payload.get("proposal") == 1:
            return {
                "msg_type": "proposal",
                "proposal": {
                    "id": "proposal-900001",
                    "spot_time": 1700000000,
                    "ask_price": "0.35",
                    "payout": "0.66",
                },
            }
        if payload.get("buy") == "proposal-900001":
            buy = {
                "contract_id": 900001,
                "buy_price": "0.35",
                "payout": "0.66",
                "start_time": 1700000000,
            }
            if self.include_purchase_time:
                buy["purchase_time"] = 1700000000
            return {
                "msg_type": "buy",
                "buy": buy,
                "subscription": {"id": "buy-subscription-900001"},
            }
        if payload.get("proposal_open_contract") == 1:
            return {
                "msg_type": "proposal_open_contract",
                "subscription": {"id": "contract-subscription-900001"},
                "proposal_open_contract": {
                    "contract_id": 900001,
                    "status": "open",
                    "is_sold": False,
                    "profit": "0",
                },
            }
        return {"msg_type": "forget"}


class DerivConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_websocket_request_responses_are_routed_by_req_id(self):
        websocket = FakeWebSocket()
        connection = DerivConnection(websocket)
        buy_task = asyncio.create_task(
            connection.request({"buy": "1", "price": 0.35}, timeout=2.0)
        )
        contract_task = asyncio.create_task(
            connection.request({"proposal_open_contract": 1, "contract_id": 99, "subscribe": 1}, timeout=2.0)
        )
        for _ in range(5):
            await asyncio.sleep(0)
        self.assertEqual(len(websocket.sent), 2)
        buy_req_id = next(item["req_id"] for item in websocket.sent if item.get("buy") == "1")
        contract_req_id = next(item["req_id"] for item in websocket.sent if item.get("proposal_open_contract") == 1)

        # Responses intentionally arrive in reverse request order.
        await websocket.incoming.put(json.dumps({
            "req_id": contract_req_id,
            "msg_type": "proposal_open_contract",
            "proposal_open_contract": {"contract_id": 99},
        }))
        await websocket.incoming.put(json.dumps({
            "req_id": buy_req_id,
            "msg_type": "buy",
            "buy": {"contract_id": 88},
        }))
        buy_result, contract_result = await asyncio.gather(buy_task, contract_task)
        self.assertEqual(buy_result["buy"]["contract_id"], 88)
        self.assertEqual(contract_result["proposal_open_contract"]["contract_id"], 99)
        await connection.close()

    async def test_direct_buy_is_bound_to_tick_and_tracks_its_own_contract(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-direct-buy-test",
            "client_id": "client-direct-buy-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 12
        runner.latest_received_tick_counter = 44
        runner.balance = 100.0
        runner.currency = "USD"
        runner.connection = FakeDerivTradeConnection()
        captured_updates = []

        async def fake_api_post(path, payload, *, internal=False):
            captured_updates.append((path, payload))
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post
        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "eligible_for_demo_trade": False,
                "deriv_tick_id": "R_10:1700000000",
                "cadence_interval_ms": 2000.0,
                "new_forecast": {"forecast_id": "forecast-12"},
            },
            {
                "seq": 12,
                "eligible": False,
                "derivEpoch": 1700000000,
                "derivTickId": "R_10:1700000000",
                "tickIntervalMs": 2000.0,
                "tickReceivedMonotonic": time.perf_counter(),
                "decision": "EVEN",
                "receiveCounter": 44,
                "forecastId": "forecast-12",
                "votesEven": 4,
                "votesOdd": 2,
                "pDecision": 0.52,
                "timing": {"deriv_epoch": 1700000000},
            },
        )

        proposal_calls = [item for item in runner.connection.requests if item.get("proposal") == 1]
        buy_calls = [item for item in runner.connection.requests if item.get("buy") == "proposal-900001"]
        self.assertEqual(len(proposal_calls), 1)
        self.assertEqual(proposal_calls[0]["contract_type"], "DIGITEVEN")
        self.assertEqual(proposal_calls[0]["duration"], 1)
        self.assertEqual(proposal_calls[0]["duration_unit"], "t")
        self.assertEqual(proposal_calls[0]["underlying_symbol"], "R_10")
        self.assertEqual(len(buy_calls), 1)
        self.assertEqual(buy_calls[0]["price"], 0.35)
        self.assertNotIn("subscribe", buy_calls[0])
        contract_subscriptions = [item for item in runner.connection.requests if item.get("proposal_open_contract") == 1]
        self.assertEqual(len(contract_subscriptions), 1)
        self.assertEqual(contract_subscriptions[0]["subscribe"], 1)
        self.assertIn("900001", runner.active_contracts)
        self.assertEqual(runner.active_contracts["900001"]["predictionEpoch"], 1700000000)
        self.assertEqual(runner.active_contracts["900001"]["subscriptionId"], "contract-subscription-900001")
        self.assertEqual(runner.active_contracts["900001"]["subscriptionSource"], "proposal_open_contract")
        opened = next(event for event in runner.session["state"]["events"] if event["type"] == "TRADE_OPENED")
        self.assertEqual(opened["at"], 1700000000)
        self.assertTrue(captured_updates)
        self.assertEqual(MIN_BUY_INTERVAL_MS, 1700.0)
        self.assertGreater(runner.session["state"]["lastBuyRequestAtMs"], 0)
        self.assertIsNotNone(runner.last_buy_request_monotonic)

    async def test_minimum_buy_interval_waits_but_discards_if_source_tick_is_superseded(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-buy-interval-test",
            "client_id": "client-buy-interval-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.session["state"]["lastBuyRequestAtMs"] = int(time.time() * 1000) - 500
        runner.last_buy_request_monotonic = time.perf_counter() - 0.5
        runner.last_deriv_epoch = 1700000001
        runner.desired_state = "RUNNING"
        runner.seq = 13
        runner.connection = FakeDerivTradeConnection()

        async def supersede_source_tick():
            await asyncio.sleep(0.05)
            runner.last_deriv_epoch = 1700000002

        supersede_task = asyncio.create_task(supersede_source_tick())
        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "deriv_tick_id": "R_10:1700000001",
                "cadence_interval_ms": 1000.0,
                "new_forecast": {"forecast_id": "forecast-too-soon"},
            },
            {
                "seq": 13,
                "derivEpoch": 1700000001,
                "derivTickId": "R_10:1700000001",
                "tickIntervalMs": 1000.0,
                "tickReceivedMonotonic": time.perf_counter(),
                "decision": "ODD",
                "receiveCounter": 45,
                "forecastId": "forecast-too-soon",
                "votesEven": 2,
                "votesOdd": 4,
                "pDecision": 0.53,
                "timing": {},
            },
        )
        await supersede_task

        self.assertEqual(runner.connection.requests, [])
        self.assertEqual(runner.session["state"]["lastTradeSeq"], 13)
        self.assertEqual(runner.session["state"]["pendingBuyRequests"], {})
        skipped = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "ENTRY_SKIPPED"
        )
        self.assertEqual(skipped["details"]["reason_code"], "tick_superseded_during_buy_interval")
        self.assertEqual(skipped["details"]["minimum_interval_ms"], MIN_BUY_INTERVAL_MS)

    async def test_waits_for_previous_one_tick_contract_and_buys_only_when_source_tick_remains_current(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-prior-contract-barrier",
            "client_id": "client-prior-contract-barrier",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 13
        runner.latest_received_tick_counter = 45
        runner.last_deriv_epoch = 1700000000
        runner.balance = 100.0
        runner.currency = "USD"
        runner.connection = FakeDerivTradeConnection()
        runner.active_contracts["previous-contract"] = {
            "direction": "EVEN",
            "type": "DIGITEVEN",
            "amount": 0.35,
            "symbol": "R_10",
            "forecastId": "previous-forecast",
            "subscriptionId": "previous-subscription",
            "subscriptionSource": "proposal_open_contract",
        }
        runner._sync_active_contract_state()

        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}
        runner.api_post = fake_api_post

        prediction = {
            "seq": 13,
            "derivEpoch": 1700000000,
            "derivTickId": "R_10:1700000000",
            "tickIntervalMs": 1000.0,
            "tickReceivedMonotonic": time.perf_counter(),
            "decision": "ODD",
            "receiveCounter": 45,
            "forecastId": "forecast-after-previous",
            "votesEven": 2,
            "votesOdd": 4,
            "pDecision": 0.53,
            "timing": {},
        }
        result = {
            "cadence_valid": True,
            "deriv_tick_id": "R_10:1700000000",
            "cadence_interval_ms": 1000.0,
            "new_forecast": {"forecast_id": "forecast-after-previous"},
        }
        task = asyncio.create_task(runner.maybe_trade(result, prediction))
        for _ in range(10):
            await asyncio.sleep(0)
        self.assertEqual(runner.connection.requests, [])
        runner.active_contracts.pop("previous-contract")
        runner._sync_active_contract_state()
        await task

        proposal = next(item for item in runner.connection.requests if item.get("proposal") == 1)
        buy = next(item for item in runner.connection.requests if item.get("buy"))
        self.assertEqual(proposal["passthrough"]["prediction_seq"], 13)
        self.assertEqual(proposal["passthrough"]["forecast_id"], "forecast-after-previous")
        self.assertEqual(buy["buy"], "proposal-900001")
        self.assertEqual(buy["passthrough"]["deriv_tick_id"], "R_10:1700000000")
        self.assertIn("900001", runner.active_contracts)
        self.assertFalse(runner.contract_idle_event.is_set())

    async def test_contract_settlement_wait_does_not_hold_buy_lock_against_successor_tick(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-contract-wait-lock-release",
            "client_id": "client-contract-wait-lock-release",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 14
        runner.latest_received_tick_counter = 46
        runner.last_deriv_epoch = 1700000000
        runner.last_deriv_tick_id = "R_10:1700000000"
        runner.balance = 100.0
        runner.currency = "USD"

        class UniqueEpochBoundFakeDerivConnection(FakeDerivTradeConnection):
            async def request(self, payload, timeout=15.0):
                self.requests.append(dict(payload))
                correlation = payload.get("passthrough")
                prediction_seq = (
                    int(correlation["prediction_seq"])
                    if isinstance(correlation, dict) else None
                )
                if payload.get("proposal") == 1 and prediction_seq is not None:
                    unique_contract_id = 900000 + prediction_seq
                    epoch = int(correlation["deriv_epoch"])
                    return {
                        "msg_type": "proposal",
                        "req_id": payload.get("req_id"),
                        "echo_req": {"passthrough": dict(correlation)},
                        "proposal": {
                            "id": f"proposal-{unique_contract_id}",
                            "spot_time": epoch,
                            "ask_price": "0.35",
                            "payout": "0.66",
                        },
                    }
                if payload.get("buy") and prediction_seq is not None:
                    unique_contract_id = 900000 + prediction_seq
                    epoch = int(correlation["deriv_epoch"])
                    return {
                        "msg_type": "buy",
                        "req_id": payload.get("req_id"),
                        "echo_req": {"passthrough": dict(correlation)},
                        "buy": {
                            "contract_id": unique_contract_id,
                            "buy_price": "0.35",
                            "payout": "0.66",
                            "start_time": epoch,
                            "purchase_time": epoch,
                        },
                        "subscription": {"id": f"buy-subscription-{unique_contract_id}"},
                    }
                if payload.get("proposal_open_contract") == 1:
                    unique_contract_id = int(payload["contract_id"])
                    return {
                        "msg_type": "proposal_open_contract",
                        "req_id": payload.get("req_id"),
                        "echo_req": {"contract_id": unique_contract_id},
                        "subscription": {"id": f"contract-subscription-{unique_contract_id}"},
                        "proposal_open_contract": {
                            "contract_id": unique_contract_id,
                            "status": "open",
                            "is_sold": False,
                            "profit": "0",
                        },
                    }
                return {"msg_type": "forget", "req_id": payload.get("req_id")}

        runner.connection = UniqueEpochBoundFakeDerivConnection()
        runner.active_contracts["previous-contract"] = {
            "direction": "EVEN",
            "type": "DIGITEVEN",
            "amount": 0.35,
            "symbol": "R_10",
            "forecastId": "previous-forecast",
            "subscriptionId": "previous-subscription",
            "subscriptionSource": "proposal_open_contract",
        }
        runner._sync_active_contract_state()

        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post
        base_received = time.perf_counter() - 0.120
        old_prediction = {
            "seq": 13,
            "derivEpoch": 1700000000,
            "derivTickId": "R_10:1700000000",
            "tickIntervalMs": 2000.0,
            "tickReceivedMonotonic": base_received,
            "predictionReadyMonotonic": base_received + 0.050,
            "decision": "ODD",
            "receiveCounter": 45,
            "forecastId": "forecast-old-waiter",
            "votesEven": 2,
            "votesOdd": 4,
            "pDecision": 0.53,
            "timing": {},
        }
        old_result = {
            "cadence_valid": True,
            "deriv_tick_id": "R_10:1700000000",
            "cadence_interval_ms": 2000.0,
            "new_forecast": {"forecast_id": "forecast-old-waiter"},
        }
        old_task = asyncio.create_task(runner.maybe_trade(old_result, old_prediction))
        for _ in range(10):
            await asyncio.sleep(0)
        self.assertFalse(
            runner.buy_send_lock.locked(),
            "A prior-contract wait must not hold the final buy-send lock.",
        )

        runner.seq = 14
        runner.last_deriv_epoch = 1700000002
        runner.last_deriv_tick_id = "R_10:1700000002"
        runner.latest_received_tick_counter = 46
        current_received = time.perf_counter() - 0.060
        current_prediction = {
            "seq": 14,
            "derivEpoch": 1700000002,
            "derivTickId": "R_10:1700000002",
            "tickIntervalMs": 2000.0,
            "tickReceivedMonotonic": current_received,
            "predictionReadyMonotonic": current_received + 0.025,
            "decision": "EVEN",
            "receiveCounter": 46,
            "forecastId": "forecast-current-waiter",
            "votesEven": 4,
            "votesOdd": 2,
            "pDecision": 0.54,
            "timing": {},
        }
        current_result = {
            "cadence_valid": True,
            "deriv_tick_id": "R_10:1700000002",
            "cadence_interval_ms": 2000.0,
            "new_forecast": {"forecast_id": "forecast-current-waiter"},
        }
        current_task = asyncio.create_task(
            runner.maybe_trade(current_result, current_prediction)
        )
        await asyncio.sleep(0.050)
        self.assertFalse(
            runner.buy_send_lock.locked(),
            "Contract settlement wait must not occupy the final buy-send lock.",
        )

        runner.active_contracts.pop("previous-contract")
        runner._sync_active_contract_state()
        await asyncio.gather(old_task, current_task)

        proposals = [
            item for item in runner.connection.requests if item.get("proposal") == 1
        ]
        buys = [item for item in runner.connection.requests if item.get("buy")]
        self.assertEqual(len(proposals), 1)
        self.assertEqual(
            len(buys),
            1,
            "Buy was not sent; requests="
            + repr(runner.connection.requests)
            + " events="
            + repr(runner.session["state"].get("events", []))
            + " active_contracts="
            + repr(runner.active_contracts),
        )
        self.assertEqual(
            proposals[0]["passthrough"]["forecast_id"],
            "forecast-current-waiter",
        )
        self.assertEqual(
            buys[0]["passthrough"]["deriv_tick_id"],
            "R_10:1700000002",
        )
        self.assertEqual(buys[0]["buy"], "proposal-900014")
        self.assertEqual(
            next(item for item in runner.connection.requests if item.get("proposal_open_contract") == 1)["contract_id"],
            900014,
        )
        self.assertIn("900014", runner.active_contracts)
        self.assertNotIn("900013", runner.active_contracts)
        self.assertEqual(
            runner.active_contracts["900014"]["forecastId"],
            "forecast-current-waiter",
        )
        opened = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "TRADE_OPENED"
        )
        self.assertGreaterEqual(
            opened["details"]["timing"]["contract_idle_wait_ms"],
            35.0,
        )

    async def test_slow_old_proposal_does_not_block_successor_tick_proposal(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-slow-proposal-does-not-block-successor",
            "client_id": "slow-proposal-successor-client",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 13
        runner.latest_received_tick_counter = 45
        runner.last_deriv_epoch = 1700000000
        runner.last_deriv_tick_id = "R_10:1700000000"
        runner.balance = 100.0
        runner.currency = "USD"

        class DelayedOldProposalConnection(FakeDerivTradeConnection):
            def __init__(self):
                super().__init__()
                self.old_proposal_started = asyncio.Event()
                self.release_old_proposal = asyncio.Event()
                self.new_proposal_started = asyncio.Event()

            async def request(self, payload, timeout=15.0):
                self.requests.append(dict(payload))
                correlation = payload.get("passthrough")
                seq = int(correlation["prediction_seq"]) if isinstance(correlation, dict) else None
                epoch = int(correlation["deriv_epoch"]) if isinstance(correlation, dict) else 1700000000
                contract_id = 900000 + seq if seq is not None else 900099
                if payload.get("proposal") == 1:
                    if seq == 13:
                        self.old_proposal_started.set()
                        await self.release_old_proposal.wait()
                    elif seq == 14:
                        self.new_proposal_started.set()
                    return {
                        "msg_type": "proposal",
                        "req_id": payload.get("req_id"),
                        "echo_req": {"passthrough": dict(correlation)},
                        "proposal": {
                            "id": f"proposal-{contract_id}",
                            "spot_time": epoch,
                            "ask_price": "0.35",
                            "payout": "0.66",
                        },
                    }
                if payload.get("buy"):
                    return {
                        "msg_type": "buy",
                        "req_id": payload.get("req_id"),
                        "echo_req": {"passthrough": dict(correlation)},
                        "buy": {
                            "contract_id": contract_id,
                            "buy_price": "0.35",
                            "payout": "0.66",
                            "start_time": epoch,
                            "purchase_time": epoch,
                        },
                        "subscription": {"id": f"buy-subscription-{contract_id}"},
                    }
                if payload.get("proposal_open_contract") == 1:
                    contract_id = int(payload["contract_id"])
                    return {
                        "msg_type": "proposal_open_contract",
                        "req_id": payload.get("req_id"),
                        "subscription": {"id": f"contract-subscription-{contract_id}"},
                        "proposal_open_contract": {
                            "contract_id": contract_id,
                            "status": "open",
                            "is_sold": False,
                            "profit": "0",
                        },
                    }
                return {"msg_type": "forget", "req_id": payload.get("req_id")}

        runner.connection = DelayedOldProposalConnection()

        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post

        def build_prediction(seq, epoch, receive_counter, decision):
            received = time.perf_counter() - (0.120 if seq == 13 else 0.060)
            return (
                {
                    "cadence_valid": True,
                    "deriv_tick_id": f"R_10:{epoch}",
                    "cadence_interval_ms": 2000.0,
                    "new_forecast": {"forecast_id": f"forecast-slow-{seq}"},
                },
                {
                    "seq": seq,
                    "derivEpoch": epoch,
                    "derivTickId": f"R_10:{epoch}",
                    "tickIntervalMs": 2000.0,
                    "tickReceivedMonotonic": received,
                    "predictionReadyMonotonic": received + 0.020,
                    "decision": decision,
                    "receiveCounter": receive_counter,
                    "forecastId": f"forecast-slow-{seq}",
                    "votesEven": 4 if decision == "EVEN" else 2,
                    "votesOdd": 4 if decision == "ODD" else 2,
                    "pDecision": 0.54,
                    "timing": {},
                },
            )

        old_result, old_prediction = build_prediction(13, 1700000000, 45, "ODD")
        old_task = asyncio.create_task(runner.maybe_trade(old_result, old_prediction))
        await asyncio.wait_for(runner.connection.old_proposal_started.wait(), timeout=0.5)

        # A real successor tick arrives while Deriv is still withholding the
        # old proposal response. Its request must not queue behind that wait.
        runner.seq = 14
        runner.last_deriv_epoch = 1700000002
        runner.last_deriv_tick_id = "R_10:1700000002"
        runner.latest_received_tick_counter = 46
        new_result, new_prediction = build_prediction(14, 1700000002, 46, "EVEN")
        new_task = asyncio.create_task(runner.maybe_trade(new_result, new_prediction))
        await asyncio.wait_for(runner.connection.new_proposal_started.wait(), timeout=0.5)
        await new_task

        runner.connection.release_old_proposal.set()
        await old_task

        proposals = [
            item for item in runner.connection.requests if item.get("proposal") == 1
        ]
        buys = [item for item in runner.connection.requests if item.get("buy")]
        self.assertEqual(
            [item["passthrough"]["forecast_id"] for item in proposals],
            ["forecast-slow-13", "forecast-slow-14"],
        )
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0]["passthrough"]["forecast_id"], "forecast-slow-14")
        self.assertEqual(buys[0]["buy"], "proposal-900014")
        self.assertEqual(
            runner.active_contracts["900014"]["forecastId"],
            "forecast-slow-14",
        )
        skipped = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "ENTRY_SKIPPED"
            and event["details"].get("reason_code") == "tick_superseded_before_buy"
        )
        self.assertEqual(skipped["details"]["forecast_id"], "forecast-slow-13")

    async def test_waiting_for_prior_contract_discards_old_tick_when_successor_arrives(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-prior-contract-superseded",
            "client_id": "client-prior-contract-superseded",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.desired_state = "RUNNING"
        runner.seq = 13
        runner.last_deriv_epoch = 1700000001
        runner.connection = FakeDerivTradeConnection()
        runner.active_contracts["previous-contract"] = {"direction": "EVEN"}
        runner._sync_active_contract_state()

        prediction = {
            "seq": 13,
            "derivEpoch": 1700000001,
            "derivTickId": "R_10:1700000001",
            "tickIntervalMs": 1000.0,
            "tickReceivedMonotonic": time.perf_counter(),
            "decision": "ODD",
            "forecastId": "forecast-stale-behind-contract",
            "votesEven": 2,
            "votesOdd": 4,
        }
        result = {
            "cadence_valid": True,
            "deriv_tick_id": "R_10:1700000001",
            "cadence_interval_ms": 1000.0,
            "new_forecast": {"forecast_id": "forecast-stale-behind-contract"},
        }
        task = asyncio.create_task(runner.maybe_trade(result, prediction))
        for _ in range(10):
            await asyncio.sleep(0)
        runner.last_deriv_epoch = 1700000002
        runner.active_contracts.clear()
        runner._sync_active_contract_state()
        await task

        self.assertEqual(runner.connection.requests, [])
        skipped = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "ENTRY_SKIPPED"
        )
        self.assertEqual(skipped["details"]["reason_code"], "tick_superseded_waiting_for_contract")

    async def test_worker_sends_buy_only_after_full_1700ms_gap_if_same_tick_is_current(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-buy-after-interval-test",
            "client_id": "client-buy-after-interval-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 14
        runner.latest_received_tick_counter = 46
        runner.last_deriv_epoch = 1700000000
        runner.balance = 100.0
        runner.currency = "USD"
        runner.connection = FakeDerivTradeConnection()
        previous_buy_monotonic = time.perf_counter() - 1.6
        runner.last_buy_request_monotonic = previous_buy_monotonic
        runner.session["state"]["lastBuyRequestAtMs"] = int(time.time() * 1000) - 1600

        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}
        runner.api_post = fake_api_post

        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "deriv_tick_id": "R_10:1700000000",
                "cadence_interval_ms": 1000.0,
                "new_forecast": {"forecast_id": "forecast-after-interval"},
            },
            {
                "seq": 14,
                "derivEpoch": 1700000000,
                "derivTickId": "R_10:1700000000",
                "tickIntervalMs": 1000.0,
                "tickReceivedMonotonic": time.perf_counter(),
                "decision": "EVEN",
                "receiveCounter": 46,
                "forecastId": "forecast-after-interval",
                "votesEven": 4,
                "votesOdd": 2,
                "pDecision": 0.53,
                "timing": {},
            },
        )

        buy = next(item for item in runner.connection.requests if item.get("buy"))
        self.assertEqual(buy["buy"], "proposal-900001")
        self.assertEqual(buy["passthrough"]["forecast_id"], "forecast-after-interval")
        self.assertGreaterEqual(
            (runner.last_buy_request_monotonic - previous_buy_monotonic) * 1000.0,
            MIN_BUY_INTERVAL_MS,
        )
        self.assertIn("900001", runner.active_contracts)

    async def test_final_buy_guard_discards_quote_if_another_buy_used_the_interval(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-buy-final-guard-test",
            "client_id": "client-buy-final-guard-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 12
        runner.latest_received_tick_counter = 44
        runner.balance = 100.0
        runner.currency = "USD"

        class RecentBuyDuringProposalConnection(FakeDerivTradeConnection):
            async def request(self, payload, timeout=15.0):
                response = await super().request(payload, timeout)
                if payload.get("proposal") == 1:
                    runner.session["state"]["lastBuyRequestAtMs"] = int(time.time() * 1000) - 500
                    runner.last_buy_request_monotonic = time.perf_counter() - 0.5
                return response

        runner.connection = RecentBuyDuringProposalConnection()
        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}
        runner.api_post = fake_api_post

        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "deriv_tick_id": "R_10:1700000000",
                "cadence_interval_ms": 1000.0,
                "new_forecast": {"forecast_id": "forecast-final-guard"},
            },
            {
                "seq": 12,
                "derivEpoch": 1700000000,
                "derivTickId": "R_10:1700000000",
                "tickIntervalMs": 1000.0,
                "tickReceivedMonotonic": time.perf_counter(),
                "decision": "EVEN",
                "receiveCounter": 44,
                "forecastId": "forecast-final-guard",
                "votesEven": 4,
                "votesOdd": 2,
                "pDecision": 0.52,
                "timing": {},
            },
        )

        self.assertEqual(
            len([item for item in runner.connection.requests if item.get("proposal") == 1]),
            1,
        )
        self.assertEqual(
            len([item for item in runner.connection.requests if item.get("buy")]),
            0,
        )
        self.assertEqual(runner.session["state"]["pendingBuyRequests"], {})
        skipped = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "ENTRY_SKIPPED"
        )
        self.assertEqual(skipped["details"]["reason_code"], "minimum_buy_interval_before_buy")

    async def test_missing_purchase_time_is_audit_only_for_a_confirmed_buy(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-missing-purchase-time-test",
            "client_id": "client-missing-purchase-time-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 12
        runner.latest_received_tick_counter = 44
        runner.balance = 100.0
        runner.currency = "USD"
        runner.connection = FakeDerivTradeConnection(include_purchase_time=False)
        captured_updates = []

        async def fake_api_post(path, payload, *, internal=False):
            if path == "/api/runner/internal/update":
                captured_updates.append(payload)
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post
        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "eligible_for_demo_trade": False,
                "deriv_tick_id": "R_10:1700000000",
                "cadence_interval_ms": 2000.0,
                "new_forecast": {"forecast_id": "forecast-missing-purchase-time"},
            },
            {
                "seq": 12,
                "eligible": False,
                "derivEpoch": 1700000000,
                "derivTickId": "R_10:1700000000",
                "tickIntervalMs": 2000.0,
                "tickReceivedMonotonic": time.perf_counter(),
                "decision": "EVEN",
                "receiveCounter": 44,
                "forecastId": "forecast-missing-purchase-time",
                "votesEven": 4,
                "votesOdd": 2,
                "pDecision": 0.52,
                "timing": {"deriv_epoch": 1700000000},
            },
        )

        self.assertIn("900001", runner.active_contracts)
        self.assertIsNone(runner.active_contracts["900001"]["purchaseEpoch"])
        self.assertTrue(runner.active_contracts["900001"]["purchaseTimeMissing"])
        self.assertFalse(runner.session["state"]["buyUncertain"])
        self.assertEqual(runner.desired_state, "RUNNING")
        opened = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "TRADE_OPENED"
        )
        self.assertEqual(opened["at"], 1700000000)
        self.assertIsNone(opened["details"]["purchase_epoch"])
        self.assertEqual(opened["details"]["timestamp_source"], "DERIV_PREDICTION_EPOCH")
        self.assertIn("purchase_time ausente", opened["message"])
        self.assertTrue(captured_updates)
        last_update = captured_updates[-1]
        self.assertEqual(last_update["status"], "CONTRACT_OPEN")
        self.assertEqual(last_update["active_contract"], "900001")
        recovery_tasks = list(runner.contract_recovery_tasks.values())
        for task in recovery_tasks:
            task.cancel()
        if recovery_tasks:
            await asyncio.gather(*recovery_tasks, return_exceptions=True)

    async def test_worker_discards_proposal_intent_if_successor_tick_arrives_during_network_wait(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-stale-buy-test",
            "client_id": "client-stale-buy-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 12
        runner.latest_received_tick_counter = 44
        runner.balance = 100.0
        runner.currency = "USD"
        runner.connection = FakeDerivTradeConnection()

        async def fake_api_post(path, payload, *, internal=False):
            if path == "/api/runner/internal/update":
                runner.seq = 13
                runner.latest_received_tick_counter = 45
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post
        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "deriv_tick_id": "R_10:1700000000",
                "cadence_interval_ms": 2000.0,
                "new_forecast": {"forecast_id": "forecast-stale"},
            },
            {
                "seq": 12,
                "eligible": True,
                "derivEpoch": 1700000000,
                "derivTickId": "R_10:1700000000",
                "decision": "ODD",
                "receiveCounter": 44,
                "tickReceivedMonotonic": time.perf_counter(),
                "tickIntervalMs": 2000.0,
                "forecastId": "forecast-stale",
                "votesEven": 2,
                "votesOdd": 4,
                "pDecision": 0.52,
                "timing": {},
            },
        )

        self.assertEqual(runner.connection.requests, [])
        self.assertNotIn("900001", runner.active_contracts)
        self.assertEqual(runner.session["state"]["pendingBuyRequests"], {})
        skipped = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "ENTRY_SKIPPED"
        )
        self.assertEqual(skipped["details"]["reason_code"], "tick_superseded_before_proposal")
        self.assertEqual(skipped["details"]["expected_receive_counter"], 44)
        self.assertEqual(skipped["details"]["latest_receive_counter"], 45)

    async def test_contract_updates_are_scheduled_without_blocking_stream_loop(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        gate = asyncio.Event()
        entered = asyncio.Event()
        seen = []

        async def fake_handle_contract(contract):
            seen.append(contract["contract_id"])
            entered.set()
            await gate.wait()

        runner.handle_contract = fake_handle_contract
        runner.active_contracts["111"] = {"direction": "EVEN"}
        runner._schedule_contract_update({"contract_id": 111, "is_sold": 0})
        await asyncio.wait_for(entered.wait(), timeout=1.0)

        # Scheduling returns immediately, so the stream loop can receive the next tick.
        self.assertIn("111", runner.settlement_tasks)
        self.assertEqual(seen, [111])
        gate.set()
        await asyncio.gather(*list(runner.settlement_tasks.values()))
        await asyncio.sleep(0)
        self.assertNotIn("111", runner.settlement_tasks)

    async def test_concurrent_worker_state_updates_are_serialized(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {"runner_id": "runner-update-lock-test", "state": {}}
        runner.session["state"] = runner.state_defaults()
        release = asyncio.Event()
        started = asyncio.Event()
        active = 0
        maximum_active = 0

        async def fake_api_post(path, payload, *, internal=False):
            nonlocal active, maximum_active
            active += 1
            maximum_active = max(maximum_active, active)
            started.set()
            await release.wait()
            active -= 1
            state = payload.get("state", {})
            return {
                "persisted_event_seq": state.get("eventSeq", 0),
                "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
            }

        runner.api_post = fake_api_post
        first = asyncio.create_task(runner.update("BUYING"))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        second = asyncio.create_task(runner.update("CONTRACT_OPEN"))
        await asyncio.sleep(0)
        self.assertEqual(maximum_active, 1)
        release.set()
        await asyncio.gather(first, second)
        self.assertEqual(maximum_active, 1)

    async def test_settlement_removes_only_matching_contract_and_uses_deriv_exit_epoch(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-multiple-contracts-test",
            "client_id": "client-multiple-contracts-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {"max_loss": 35.0, "max_martingale_levels": 5}
        runner.desired_state = "RUNNING"
        runner.active_contracts = {
            "101": {
                "direction": "EVEN",
                "amount": 0.35,
                "predictionEpoch": 1700000000,
                "purchaseEpoch": 1700000000,
                "subscriptionId": "subscription-101",
                "subscriptionSource": "proposal_open_contract",
                "forecastId": "forecast-101",
            },
            "202": {
                "direction": "ODD",
                "amount": 0.35,
                "predictionEpoch": 1700000002,
                "purchaseEpoch": 1700000002,
                "subscriptionId": "subscription-202",
                "subscriptionSource": "proposal_open_contract",
                "forecastId": "forecast-202",
            },
        }
        runner._sync_active_contract_state()
        runner.connection = FakeDerivTradeConnection()
        captured_results = []

        async def fake_api_post(path, payload, *, internal=False):
            if path == "/api/neural/trade_result":
                captured_results.append(payload)
                return {"operation_prequential": {"status": "SCORED", "samples": 1}}
            if path == "/api/runner/internal/update":
                state = payload.get("state", {})
                return {
                    "ok": True,
                    "persisted_event_seq": state.get("eventSeq", 0),
                    "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
                }
            return {"ok": True}

        runner.api_post = fake_api_post
        await runner.handle_contract({
            "contract_id": 101,
            "status": "sold",
            "is_sold": 1,
            "profit": "0.31",
            "buy_price": "0.35",
            "sell_price": "0.66",
            "entry_spot_time": 1700000000,
            "exit_spot_time": 1700000002,
        })

        self.assertEqual(len(captured_results), 1)
        self.assertEqual(captured_results[0]["entry_epoch"], 1700000000)
        self.assertEqual(captured_results[0]["settled_epoch"], 1700000002)
        self.assertNotIn("101", runner.active_contracts)
        self.assertIn("202", runner.active_contracts)
        self.assertAlmostEqual(runner.session["state"]["pl"], 0.31, places=8)
        settled_event = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "TRADE_SETTLED"
        )
        self.assertEqual(settled_event["at"], 1700000002)
        self.assertEqual(runner.active_contract, "202")
        forgotten = [item.get("forget") for item in runner.connection.requests if item.get("forget")]
        self.assertEqual(forgotten, ["subscription-101"])


    async def test_expiry_and_sale_flags_finalize_contract_without_premature_financial_update(self):
        async def make_runner(contract_id):
            runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
            runner.session = {
                "runner_id": f"runner-terminal-{contract_id}",
                "client_id": f"client-terminal-{contract_id}",
                "symbol": "R_10",
                "state": {},
            }
            runner.session["state"] = runner.state_defaults()
            runner.config = {"max_loss": 35.0, "max_martingale_levels": 5}
            runner.desired_state = "RUNNING"
            runner.active_contracts[str(contract_id)] = {
                "direction": "EVEN",
                "type": "DIGITEVEN",
                "amount": 0.35,
                "symbol": "R_10",
                "forecastId": f"forecast-{contract_id}",
                "predictionEpoch": 1700000000,
                "purchaseEpoch": 1700000000,
                "subscriptionId": f"contract-subscription-{contract_id}",
                "subscriptionSource": "proposal_open_contract",
            }
            runner._sync_active_contract_state()

            class TrackingConnection:
                def __init__(self):
                    self.requests = []

                async def request(self, payload, timeout=15.0):
                    self.requests.append(dict(payload))
                    return {"msg_type": "forget"}

            runner.connection = TrackingConnection()
            results = []

            async def fake_api_post(path, payload, *, internal=False):
                if path == "/api/neural/trade_result":
                    results.append(dict(payload))
                    return {"operation_prequential": {"status": "SAVED", "samples": 1}}
                if path == "/api/runner/internal/update":
                    state = payload.get("state", {})
                    return {
                        "persisted_event_seq": state.get("eventSeq", 0),
                        "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
                    }
                raise AssertionError("Rota inesperada: " + path)

            runner.api_post = fake_api_post
            return runner, results

        expired_runner, expired_results = await make_runner(900002)
        await expired_runner.handle_contract({
            "contract_id": 900002,
            "status": "open",
            "is_expired": 1,
            "is_sold": 0,
            "profit": "0.31",
            "buy_price": "0.35",
            "entry_spot_time": 1700000000,
            "exit_spot_time": 1700000001,
        })
        self.assertEqual(len(expired_results), 1)
        self.assertAlmostEqual(expired_results[0]["profit"], 0.31, places=8)
        self.assertAlmostEqual(expired_runner.session["state"]["pl"], 0.31, places=8)
        self.assertNotIn("900002", expired_runner.active_contracts)
        self.assertIn({"forget": "contract-subscription-900002"}, expired_runner.connection.requests)

        sold_runner, sold_results = await make_runner(900003)
        await sold_runner.handle_contract({
            "contract_id": 900003,
            "status": "open",
            "is_expired": 0,
            "is_sold": 1,
            "profit": "0",
            "buy_price": "0.35",
            "sell_price": "0.66",
            "sell_time": 1700000002,
            "entry_spot_time": 1700000000,
        })
        self.assertEqual(len(sold_results), 1)
        self.assertAlmostEqual(sold_results[0]["profit"], 0.31, places=8)
        self.assertAlmostEqual(sold_runner.session["state"]["pl"], 0.31, places=8)
        self.assertNotIn("900003", sold_runner.active_contracts)
        self.assertIn({"forget": "contract-subscription-900003"}, sold_runner.connection.requests)

        review_runner, review_results = await make_runner(900004)
        original_step = review_runner.session["state"]["martingaleStep"]
        scheduled_reviews = []
        review_runner._schedule_contract_reconciliation = lambda contract_id, **kwargs: scheduled_reviews.append(str(contract_id))
        await review_runner.handle_contract({
            "contract_id": 900004,
            "status": "open",
            "is_expired": 1,
            "is_sold": 0,
            "profit": None,
            "buy_price": "0.35",
        })
        self.assertEqual(review_results, [])
        self.assertEqual(review_runner.session["state"]["pl"], 0.0)
        self.assertEqual(review_runner.session["state"]["martingaleStep"], original_step)
        self.assertIn("900004", review_runner.active_contracts)
        self.assertIn("900004", review_runner.settlement_retry_contracts)
        self.assertEqual(review_runner.runtime_status(), "SETTLEMENT_REVIEW")
        self.assertEqual(scheduled_reviews, ["900004"])
        self.assertFalse(any(item.get("forget") for item in review_runner.connection.requests))


class ServerRunnerTests(unittest.TestCase):
    def test_expected_tick_gap_reports_only_missing_slots_between_real_ticks(self):
        self.assertIsNone(expected_tick_gap(1700000000, 1700000002))
        gap_four = expected_tick_gap(1700000000, 1700000004)
        self.assertEqual(gap_four["missing_expected_tick_count"], 1)
        self.assertEqual(gap_four["missing_expected_epochs"], [1700000002])
        gap_six = expected_tick_gap(1700000000, 1700000006)
        self.assertEqual(gap_six["missing_expected_tick_count"], 2)
        self.assertEqual(gap_six["missing_expected_epochs"], [1700000002, 1700000004])

    def test_runner_event_journal_preserves_full_deriv_execution_trace(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-trace-test",
            "symbol": "R_10",
            "state": {},
        }
        state = runner.state_defaults()
        trace_meta = {
            "symbol": "R_10",
            "derivTickId": "R_10:1700000000",
            "forecastId": "forecast-7",
            "proposalReqId": 101,
            "proposalResponseReqId": 101,
            "proposalId": "proposal-7",
            "proposalSpotEpoch": 1700000000,
            "buyReqId": 102,
            "buyResponseReqId": 102,
            "proposalResponseErrorCode": "InvalidContract",
            "buyTimeoutReqId": 103,
            "lastContractUpdateErrorCode": "SubscriptionFailure",
        }
        state["pendingBuyRequests"] = {"7": trace_meta}
        runner.execution_meta_by_forecast["forecast-7"] = trace_meta
        state["pendingBuyRequests"].clear()
        runner.tick_stream_req_id = 99
        runner.tick_stream_subscription_id = "ticks-sub-99"
        event = runner.record_event(
            "PROPOSAL_REJECTED",
            "proposal rejected",
            seq=7,
            forecast_id="forecast-7",
        )
        details = event["details"]
        self.assertEqual(details["tick_identity"], "R_10:1700000000")
        self.assertEqual(details["forecast_id"], "forecast-7")
        self.assertEqual(details["proposal_req_id"], 101)
        self.assertEqual(details["proposal_id"], "proposal-7")
        self.assertEqual(details["proposal_spot_time"], 1700000000)
        self.assertEqual(details["buy_req_id"], 102)
        self.assertEqual(details["proposal_response_error_code"], "InvalidContract")
        self.assertEqual(details["buy_timeout_req_id"], 103)
        self.assertEqual(details["proposal_open_contract_last_update_error_code"], "SubscriptionFailure")
        self.assertEqual(details["tick_stream_req_id"], 99)
        self.assertEqual(details["tick_stream_subscription_id"], "ticks-sub-99")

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

    def test_demo_detection_requires_official_active_demo_fields(self):
        self.assertTrue(is_demo_account({"account_type": "demo", "status": "active"}))
        self.assertFalse(is_demo_account({"account_type": "demo", "status": "inactive"}))
        self.assertFalse(is_demo_account({"is_virtual": True}))
        self.assertFalse(is_demo_account({"account_type": "real", "status": "active"}))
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
                "cadence_valid": True,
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
        received_monotonic = time.perf_counter() - 0.080
        dispatched_monotonic = received_monotonic + 0.055
        await runner.handle_tick(
            {"symbol": "R_10", "pip_size": 2, "quote": "1234.56", "epoch": 1700000000, "id": "tick-1"},
            received_at=time.time(),
            received_monotonic=received_monotonic,
            received_counter=1,
            arrival_interval_ms=2000.0,
            dispatched_monotonic=dispatched_monotonic,
            queue_depth_at_enqueue=3,
        )

        self.assertEqual(captured["path"], "/api/neural/tick")
        self.assertEqual(captured["payload"]["worker_arrival_interval_ms"], 2000.0)
        self.assertGreaterEqual(captured["payload"]["worker_websocket_dispatch_wait_ms"], 50.0)
        self.assertGreaterEqual(captured["payload"]["worker_processor_queue_wait_ms"], 15.0)
        self.assertEqual(captured["payload"]["worker_queue_depth_at_enqueue"], 3)
        history = runner.session["state"]["tickTelemetryHistory"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["forecast_id"], "forecast-telemetry-1")
        self.assertEqual(history[0]["seq"], 1)
        timing = history[0]["timing"]
        self.assertEqual(timing["model_ms"], 18.0)
        self.assertEqual(timing["persistence_ms"], 4.0)
        self.assertGreaterEqual(timing["api_round_trip_ms"], 0.0)
        self.assertGreaterEqual(timing["websocket_dispatch_wait_ms"], 50.0)
        self.assertGreaterEqual(timing["processor_queue_wait_ms"], 15.0)
        self.assertEqual(timing["queue_depth_at_enqueue"], 3)
        self.assertEqual(runner.session["state"]["lastTickTelemetry"]["forecast_id"], "forecast-telemetry-1")


    def test_restore_marks_only_buy_sent_requests_as_uncertain(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-restore-proposal-only",
            "symbol": "R_10",
            "state": {
                "pendingBuyRequests": {
                    "12": {
                        "predictionSeq": 12,
                        "forecastId": "proposal-only",
                        "proposalReqId": 101,
                    }
                }
            },
        }
        restored = runner.state_defaults()
        self.assertFalse(
            restored["buyUncertain"],
            "A proposal-only request never sent a buy and must not block restart.",
        )

        runner.session["state"] = {
            "pendingBuyRequests": {
                "13": {
                    "predictionSeq": 13,
                    "forecastId": "buy-was-sent",
                    "proposalReqId": 102,
                    "buyReqId": 103,
                }
            }
        }
        restored = runner.state_defaults()
        self.assertTrue(
            restored["buyUncertain"],
            "A persisted buy req_id remains protected for statement reconciliation.",
        )

    def test_new_real_tick_reclaims_only_superseded_proposal_capacity(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-prune-stale-proposals",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        old_proposal = {
            "predictionSeq": 12,
            "forecastId": "old-proposal",
            "proposalReqId": 101,
        }
        sent_buy = {
            "predictionSeq": 13,
            "forecastId": "buy-already-sent",
            "proposalReqId": 102,
            "buyReqId": 103,
        }
        uncertain_buy = {
            "predictionSeq": 11,
            "forecastId": "buy-uncertain",
            "uncertain": True,
        }
        runner.session["state"]["pendingBuyRequests"] = {
            "12": old_proposal,
            "13": sent_buy,
            "11": uncertain_buy,
        }
        runner.execution_meta_by_forecast = {
            "old-proposal": old_proposal,
            "buy-already-sent": sent_buy,
            "buy-uncertain": uncertain_buy,
        }

        removed = runner._discard_superseded_unbought_proposals(14)

        self.assertEqual(removed, 1)
        self.assertEqual(
            set(runner.session["state"]["pendingBuyRequests"]),
            {"11", "13"},
        )
        self.assertEqual(old_proposal["supersededByTickSeq"], 14)
        self.assertNotIn("old-proposal", runner.execution_meta_by_forecast)
        self.assertIn("buy-already-sent", runner.execution_meta_by_forecast)
        self.assertIn("buy-uncertain", runner.execution_meta_by_forecast)

    async def test_controlled_deriv_delays_are_attributed_to_their_own_trade_stages(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-stage-latency-test",
            "client_id": "client-stage-latency-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 15
        runner.latest_received_tick_counter = 47
        runner.last_deriv_epoch = 1700000000
        runner.last_deriv_tick_id = "R_10:1700000000"
        runner.balance = 100.0
        runner.currency = "USD"

        class DelayedDerivConnection(FakeDerivTradeConnection):
            async def request(self, payload, timeout=15.0):
                if payload.get("proposal") == 1:
                    await asyncio.sleep(0.025)
                elif payload.get("buy"):
                    await asyncio.sleep(0.035)
                elif payload.get("proposal_open_contract") == 1:
                    await asyncio.sleep(0.015)
                return await super().request(payload, timeout)

        runner.connection = DelayedDerivConnection()

        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post
        tick_received_monotonic = time.perf_counter() - 0.120
        prediction_ready_monotonic = time.perf_counter() - 0.060
        await runner.maybe_trade(
            {
                "cadence_valid": True,
                "deriv_tick_id": "R_10:1700000000",
                "cadence_interval_ms": 2000.0,
                "new_forecast": {"forecast_id": "forecast-stage-latency"},
            },
            {
                "seq": 15,
                "derivEpoch": 1700000000,
                "derivTickId": "R_10:1700000000",
                "tickIntervalMs": 2000.0,
                "tickReceivedMonotonic": tick_received_monotonic,
                "predictionReadyMonotonic": prediction_ready_monotonic,
                "decision": "EVEN",
                "receiveCounter": 47,
                "forecastId": "forecast-stage-latency",
                "votesEven": 4,
                "votesOdd": 2,
                "pDecision": 0.54,
                "timing": {"worker_arrival_interval_ms": 2000.0},
            },
        )

        meta = runner.active_contracts["900001"]
        timing = meta["timing"]
        self.assertGreaterEqual(timing["prediction_to_trade_start_ms"], 45.0)
        self.assertGreaterEqual(timing["proposal_request_ms"], 18.0)
        self.assertGreaterEqual(timing["proposal_response_to_buy_send_ms"], 0.0)
        self.assertGreaterEqual(timing["tick_received_to_buy_send_ms"], 90.0)
        self.assertGreaterEqual(timing["prediction_ready_to_buy_send_ms"], 45.0)
        self.assertGreaterEqual(timing["buy_request_ms"], 28.0)
        self.assertGreaterEqual(timing["contract_subscribe_request_ms"], 10.0)
        self.assertGreaterEqual(timing["contract_idle_wait_ms"], 0.0)
        self.assertGreaterEqual(timing["buy_send_lock_wait_ms"], 0.0)
        tracking = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "CONTRACT_STREAM_ATTACHED"
        )
        self.assertEqual(
            tracking["details"]["timing"]["buy_request_ms"],
            timing["buy_request_ms"],
        )

    async def test_contract_idle_gate_records_how_long_it_blocks_the_next_tick(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-contract-idle-latency",
            "client_id": "client-contract-idle-latency",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {
            "enabled": True,
            "stake": 0.35,
            "martingale_multiplier": 2.2,
            "max_loss": 35.0,
            "max_martingale_levels": 5,
        }
        runner.desired_state = "RUNNING"
        runner.seq = 16
        runner.latest_received_tick_counter = 48
        runner.last_deriv_epoch = 1700000000
        runner.last_deriv_tick_id = "R_10:1700000000"
        runner.balance = 100.0
        runner.currency = "USD"
        runner.connection = FakeDerivTradeConnection()
        runner.active_contracts["prior-contract"] = {"direction": "EVEN"}
        runner._sync_active_contract_state()

        async def fake_api_post(path, payload, *, internal=False):
            return {"ok": True, "persisted_event_seq": payload.get("state", {}).get("eventSeq", 0)}

        runner.api_post = fake_api_post
        task = asyncio.create_task(
            runner.maybe_trade(
                {
                    "cadence_valid": True,
                    "deriv_tick_id": "R_10:1700000000",
                    "cadence_interval_ms": 2000.0,
                    "new_forecast": {"forecast_id": "forecast-idle-block"},
                },
                {
                    "seq": 16,
                    "derivEpoch": 1700000000,
                    "derivTickId": "R_10:1700000000",
                    "tickIntervalMs": 2000.0,
                    "tickReceivedMonotonic": time.perf_counter(),
                    "predictionReadyMonotonic": time.perf_counter(),
                    "decision": "ODD",
                    "receiveCounter": 48,
                    "forecastId": "forecast-idle-block",
                    "votesEven": 2,
                    "votesOdd": 4,
                    "pDecision": 0.53,
                    "timing": {},
                },
            )
        )
        await asyncio.sleep(0.050)
        runner.active_contracts.clear()
        runner._sync_active_contract_state()
        await task

        opened = next(
            event for event in runner.session["state"]["events"]
            if event["type"] == "TRADE_OPENED"
        )
        self.assertGreaterEqual(opened["details"]["timing"]["contract_idle_wait_ms"], 35.0)
        self.assertIn("900001", runner.active_contracts)


class ContractRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def _runner_with_contract(self, status, portfolio_has_contract):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-contract-recovery-test",
            "client_id": "client-contract-recovery-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.config = {"max_loss": 35.0, "max_martingale_levels": 5}
        runner.desired_state = "RUNNING"
        runner.active_contracts["900001"] = {
            "direction": "EVEN",
            "type": "DIGITEVEN",
            "amount": 0.35,
            "symbol": "R_10",
            "forecastId": "forecast-900001",
            "predictionEpoch": 1700000000,
            "purchaseEpoch": 1700000000,
            "proposalSpotEpoch": 1700000000,
            "derivTickId": "R_10:1700000000",
            "contextKey": "recovery-test",
            "subscriptionId": "old-subscription",
            "subscriptionSource": "proposal_open_contract",
        }
        runner._sync_active_contract_state()

        class FakeRecoveryConnection:
            def __init__(self):
                self.requests = []

            async def request(self, payload, timeout=15.0):
                self.requests.append(dict(payload))
                if payload.get("portfolio") == 1:
                    rows = [{"contract_id": 900001}] if portfolio_has_contract else []
                    return {"msg_type": "portfolio", "portfolio": {"contracts": rows}}
                if payload.get("proposal_open_contract") == 1:
                    contract = {
                        "contract_id": 900001,
                        "status": status,
                        "profit": "0.31" if status == "won" else "0",
                        "buy_price": "0.35",
                        "sell_price": None,
                        "entry_spot_time": 1700000001,
                        "exit_spot_time": 1700000002 if status == "won" else None,
                    }
                    response = {
                        "msg_type": "proposal_open_contract",
                        "proposal_open_contract": contract,
                    }
                    if payload.get("subscribe") == 1:
                        response["subscription"] = {"id": "restored-subscription"}
                    return response
                return {"msg_type": "forget"}

        runner.connection = FakeRecoveryConnection()

        async def fake_api_post(path, payload, *, internal=False):
            if path == "/api/neural/trade_result":
                return {"operation_prequential": {"status": "SAVED", "samples": 1}}
            if path == "/api/runner/internal/update":
                state = payload.get("state", {})
                return {
                    "persisted_event_seq": state.get("eventSeq", 0),
                    "persisted_telemetry_seq": state.get("persistedTelemetrySeq", 0),
                }
            raise AssertionError("Rota inesperada: " + path)

        runner.api_post = fake_api_post
        return runner

    async def test_portfolio_missing_contract_plus_terminal_snapshot_releases_stale_active_state(self):
        runner = await self._runner_with_contract("won", False)
        runner._schedule_contract_reconciliation("900001", immediate=True)
        recovery = runner.contract_recovery_tasks["900001"]
        await asyncio.wait_for(recovery, timeout=2.0)
        self.assertFalse(recovery.cancelled(), "A reconciliação não pode cancelar a si mesma durante a liquidação.")
        await asyncio.sleep(0)
        settlement_tasks = list(runner.settlement_tasks.values())
        if settlement_tasks:
            await asyncio.wait_for(asyncio.gather(*settlement_tasks), timeout=2.0)

        sent = runner.connection.requests
        self.assertTrue(any(item.get("portfolio") == 1 for item in sent))
        self.assertTrue(any(item.get("proposal_open_contract") == 1 for item in sent))
        recovery_source = inspect.getsource(DemoRunner._schedule_contract_reconciliation)
        self.assertIn("await asyncio.shield(settlement_task)", recovery_source)
        self.assertIn("if contract_id in self.active_contracts", recovery_source)
        self.assertNotIn("900001", runner.active_contracts)
        self.assertIn("900001", runner.session["state"]["settledIds"])
        forgotten = [item.get("forget") for item in sent if item.get("forget")]
        self.assertEqual(forgotten, ["old-subscription"])
        self.assertFalse(any(item.get("subscribe") == 1 for item in sent if item.get("proposal_open_contract") == 1))
        self.assertEqual(runner.runtime_status(), "RUNNING")

    async def test_portfolio_listed_open_contract_reconciles_without_status_name_error(self):
        runner = await self._runner_with_contract("open", True)
        runner._schedule_contract_reconciliation("900001", immediate=True)
        first_reconciliation = runner.contract_recovery_tasks["900001"]
        await asyncio.wait_for(first_reconciliation, timeout=2.0)

        self.assertTrue(first_reconciliation.done())
        self.assertIsNone(first_reconciliation.exception())
        self.assertIn("900001", runner.active_contracts)
        self.assertFalse(runner.active_contracts["900001"].get("portfolioReviewPending"))
        self.assertEqual(runner.runtime_status(), "CONTRACT_OPEN")
        self.assertIn(
            {"proposal_open_contract": 1, "contract_id": 900001},
            [
                {key: value for key, value in item.items() if key != "req_id"}
                for item in runner.connection.requests
                if item.get("proposal_open_contract") == 1
            ],
        )

        # With a healthy per-contract subscription, periodic portfolio polling
        # is replaced by the four-second silence watchdog.
        self.assertNotIn("900001", runner.contract_recovery_tasks)
        watchdog = runner.contract_watchdog_tasks.get("900001")
        self.assertIsNotNone(watchdog)
        self.assertFalse(watchdog.done())
        watchdog.cancel()
        await asyncio.gather(watchdog, return_exceptions=True)
        self.assertNotIn("900001", runner.contract_watchdog_tasks)

    async def test_individual_open_status_keeps_contract_blocked_when_portfolio_snapshot_disagrees(self):
        runner = await self._runner_with_contract("open", False)
        runner._schedule_contract_reconciliation("900001", immediate=True)
        recovery = runner.contract_recovery_tasks["900001"]
        await asyncio.wait_for(recovery, timeout=2.0)

        self.assertIn("900001", runner.active_contracts)
        self.assertEqual(
            runner.active_contracts["900001"]["subscriptionId"],
            "old-subscription",
        )
        one_shot = next(
            item for item in runner.connection.requests
            if item.get("proposal_open_contract") == 1
        )
        self.assertNotIn("subscribe", one_shot)
        self.assertEqual(runner.runtime_status(), "SETTLEMENT_REVIEW")
        self.assertTrue(runner.active_contracts["900001"]["portfolioReviewPending"])
        self.assertFalse(runner.settlement_retry_contracts)
        for task in list(runner.contract_recovery_tasks.values()):
            task.cancel()

    async def test_reconnect_invalidates_old_subscription_and_checks_portfolio_before_open(self):
        reconnect = inspect.getsource(DemoRunner.connect_and_run)
        initialise = inspect.getsource(DemoRunner.initialise_stream)
        recovery = inspect.getsource(DemoRunner._schedule_contract_reconciliation)
        self.assertIn('meta["subscriptionId"] = None', reconnect)
        self.assertIn('meta["subscriptionSource"] = None', reconnect)
        self.assertIn('meta["portfolioReviewPending"] = True', reconnect)
        portfolio_request = initialise.index('self.connection.request({"portfolio": 1}')
        contract_stream_request = initialise.index('"proposal_open_contract": 1')
        self.assertLess(portfolio_request, contract_stream_request)
        self.assertIn('if not listed:', initialise)
        self.assertIn('"proposal_open_contract": 1', initialise)
        self.assertIn('"subscribe": 1', initialise)
        absent_review = recovery[recovery.index('if not listed:'):recovery.index('# Só sai de revisão')]
        self.assertIn('"proposal_open_contract": 1', absent_review)
        self.assertNotIn('"subscribe": 1', absent_review)
        self.assertIn('return "SETTLEMENT_REVIEW"', inspect.getsource(DemoRunner.runtime_status))

    async def test_portfolio_review_keeps_status_and_blocks_new_entries(self):
        runner = DemoRunner(None, Fernet.generate_key(), "x" * 40)
        runner.session = {
            "runner_id": "runner-review-gate-test",
            "client_id": "client-review-gate-test",
            "symbol": "R_10",
            "state": {},
        }
        runner.session["state"] = runner.state_defaults()
        runner.desired_state = "RUNNING"
        runner.active_contracts["900001"] = {
            "subscriptionId": None,
            "subscriptionSource": None,
            "portfolioReviewPending": True,
            "portfolioReviewStatus": "NOT_IN_PORTFOLIO",
        }
        runner._sync_active_contract_state()
        self.assertEqual(runner.runtime_status(), "SETTLEMENT_REVIEW")
        runner.active_contracts["900001"]["portfolioReviewPending"] = False
        runner.desired_state = "PAUSED"
        self.assertEqual(runner.runtime_status(), "PAUSED")
        runner.desired_state = "RUNNING"
        runner.active_contracts["900001"]["portfolioReviewPending"] = True
        stream_loop = inspect.getsource(DemoRunner.stream_loop)
        control_loop = inspect.getsource(DemoRunner._control_poll_loop)
        self.assertIn("await self.update(self.runtime_status())", control_loop)
        self.assertIn("await self.get_lease()", control_loop)
        self.assertNotIn("await self.get_lease()", stream_loop)
        self.assertNotIn("time.monotonic() - self.last_control_poll", stream_loop)
        self.assertNotIn('"PAUSED" if self.desired_state != "RUNNING" else "RUNNING"', stream_loop)
        handle_tick = inspect.getsource(DemoRunner.handle_tick)
        self.assertIn("portfolio_review_pending = any(", handle_tick)
        self.assertIn('bool(meta.get("portfolioReviewPending"))', handle_tick)
        self.assertIn("and not settlement_pending", handle_tick)
        self.assertIn('entry_reason_code = "settlement_persistence_pending"', handle_tick)

    async def test_worker_tick_transport_retry_uses_the_same_payload_and_validates_duplicate_identity(self):
        source = inspect.getsource(DemoRunner.handle_tick)
        self.assertIn("retry_delays = (0.25, 0.6, 1.2)", source)
        self.assertIn('self.api_post("/api/neural/tick", neural_payload, internal=True)', source)
        self.assertIn('identity.get("deriv_tick_source") or "") == "worker_live_subscription"', source)
        self.assertIn('result["duplicate"] = False', source)
        self.assertIn("forecast is None", source)
        tick_source = Path(__file__).resolve().parents[1] / "server_runner.py"
        tick_text = tick_source.read_text(encoding="utf-8")
        self.assertIn('entry_reason_code = "settlement_persistence_pending"', tick_text)
        self.assertIn("and not settlement_pending", tick_text)

    async def test_worker_marks_a_failed_contract_stream_for_portfolio_reconciliation(self):
        source = Path(__file__).resolve().parents[1] / "server_runner.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn('if "proposal_open_contract" in echo:', text)
        self.assertIn("self._schedule_contract_reconciliation(failed_contract_id)", text)
        self.assertIn('return "SETTLEMENT_REVIEW"', text)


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
