"""Regression tests for the official Deriv New API execution boundary."""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main
import server_runner


class DerivOfficialApiIntegrityTests(unittest.TestCase):
    def test_only_official_options_account_type_can_identify_demo(self):
        demo = {"account_type": "demo", "status": "active"}
        inactive_demo = {"account_type": "demo", "status": "inactive"}
        real = {"account_type": "real", "status": "active", "is_demo": True, "is_virtual": True}
        legacy_only = {"is_demo": True, "is_virtual": True, "isDemo": True}

        self.assertTrue(main._is_demo_account(demo))
        self.assertTrue(server_runner.is_demo_account(demo))
        self.assertFalse(main._is_demo_account(inactive_demo))
        self.assertFalse(server_runner.is_demo_account(inactive_demo))
        self.assertFalse(main._is_demo_account(real))
        self.assertFalse(server_runner.is_demo_account(real))
        self.assertFalse(main._is_demo_account(legacy_only))
        self.assertFalse(server_runner.is_demo_account(legacy_only))

    def test_worker_requires_valid_tick_and_final_direction_not_engine_eligibility(self):
        trade = inspect.getsource(server_runner.DemoRunner._maybe_trade_for_tick)
        wrapper = inspect.getsource(server_runner.DemoRunner.maybe_trade)
        self.assertIn('await self._wait_for_contract_idle(prediction)', wrapper)
        self.assertIn('await self._maybe_trade_for_tick(', wrapper)
        self.assertNotIn('async with lock:', wrapper)
        self.assertNotIn('trade_pipeline_lock', wrapper)
        self.assertIn('result.get("cadence_valid") is not True', trade)
        self.assertIn('prediction.get("decision") not in ("EVEN", "ODD")', trade)
        self.assertNotIn("eligible_for_demo_trade", trade)
        self.assertNotIn('prediction.get("eligible")', trade)
        self.assertIn("async with self.buy_send_lock", trade)

        tick = inspect.getsource(server_runner.DemoRunner.handle_tick)
        dispatch_start = tick.index("dispatch_allowed = (")
        dispatch_end = tick.index("\n        )", dispatch_start)
        dispatch = tick[dispatch_start:dispatch_end]
        self.assertIn('decision in ("EVEN", "ODD")', dispatch)
        self.assertNotIn("eligible_for_demo_trade", dispatch)
        self.assertNotIn("deriv_trade_is_eligible", tick)

    def test_worker_does_not_enter_purchase_flow_without_final_direction(self):
        import asyncio

        async def run_case():
            runner = object.__new__(server_runner.DemoRunner)
            runner.session = {
                "runner_id": "runner-wait-test",
                "symbol": "R_10",
                "state": {},
            }
            runner.session["state"] = runner.state_defaults()
            await runner.maybe_trade(
                {
                    "cadence_valid": True,
                    "eligible_for_demo_trade": False,
                    "new_forecast": {"forecast_id": "forecast-wait"},
                },
                {
                    "seq": 1,
                    "decision": "WAIT",
                    "forecastId": "forecast-wait",
                    "eligible": False,
                },
            )
            events = runner.session["state"]["events"]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["type"], "ENTRY_SKIPPED")
            self.assertEqual(events[0]["details"]["reason_code"], "final_forecast_not_executable")
            self.assertEqual(runner.session["state"]["pendingBuyRequests"], {})

        asyncio.run(run_case())

    def test_worker_uses_one_subscribed_ticks_history_request(self):
        source = inspect.getsource(server_runner.DemoRunner.initialise_stream)
        self.assertIn('"ticks_history": symbol', source)
        self.assertIn('"subscribe": 1', source)
        self.assertNotIn('self.connection.request({\n            "ticks": symbol', source)

    def test_local_panel_uses_one_shot_history_and_separate_live_ticks_subscription(self):
        source = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        start = source.index("  function requestFeed(){")
        end = source.index("\n  async function connectSocket", start)
        request_feed = source[start:end]

        self.assertIn("ticks_history:sym,count:1000,end:'latest',style:'ticks',req_id:historyReqId", request_feed)
        self.assertNotIn("ticks_history:sym,count:1000,end:'latest',style:'ticks',subscribe:1", request_feed)
        live_start = source.index("  function startLiveTickSubscription(){")
        live_end = source.index("\n  function onTick(tick){", live_start)
        live_subscription = source[live_start:live_end]
        self.assertIn("ticks:state.symbol,subscribe:1", live_subscription)

    def test_local_panel_tracks_subscription_id_from_live_ticks_response(self):
        source = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        start = source.index("ws.onmessage=(event)=>{")
        end = source.index("ws.onerror=()=>{", start)
        on_message = source[start:end]
        self.assertIn("state.tickStreamSubscriptionId=streamSubscriptionId", on_message)
        self.assertIn("state.subscriptionId=streamSubscriptionId", on_message)
        self.assertIn("responseReqId", on_message)

    def test_local_purchase_stages_use_final_direction_not_engine_eligibility_veto(self):
        source = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

        start = source.index("  function maybeRequestTrade(pred){")
        end = source.index("\n  async function handleProposal", start)
        maybe_request = source[start:end]
        self.assertNotIn("pred.eligible!==true", maybe_request)
        self.assertIn("['EVEN','ODD'].includes(pred.decision)", maybe_request)

        start = source.index("  async function handleProposal(data){")
        end = source.index("\n  function handleBuy", start)
        handle_proposal = source[start:end]
        self.assertNotIn("pending.eligible!==true", handle_proposal)
        self.assertIn("responseReqId=data?.req_id??data?.echo_req?.req_id", handle_proposal)
        self.assertIn("String(responseReqId)!==String(pending.proposalReqId)", handle_proposal)
        self.assertLess(handle_proposal.index("String(responseReqId)!==String(pending.proposalReqId)"), handle_proposal.index("state.pendingProposal=null"))
        self.assertIn("if(proposalSpotEpoch===null)", handle_proposal)
        self.assertIn("const proposalMatchesPrediction=proposalSpotEpoch===positiveDerivEpoch(pending.derivEpoch)", handle_proposal)
        mismatch_audit = handle_proposal[
            handle_proposal.index("if(!proposalMatchesPrediction)"):
            handle_proposal.index("const ask=")
        ]
        self.assertIn("return;", mismatch_audit)
        self.assertIn("Nenhuma compra será enviada com horário ou tick diferente da previsão", handle_proposal)


if __name__ == "__main__":
    unittest.main()
