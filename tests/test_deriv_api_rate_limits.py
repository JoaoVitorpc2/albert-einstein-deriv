from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


class DerivApiRateLimitFrontendTests(unittest.TestCase):
    def test_trade_bucket_is_below_the_official_limit(self):
        self.assertIn("80 chamadas/min", FRONTEND)
        self.assertIn("const DERIV_TRADE_BUCKET_LIMIT=60;", FRONTEND)
        self.assertIn("const DERIV_TRADE_BUCKET_WINDOW_MS=60000;", FRONTEND)

    def test_all_trading_calls_share_one_budget(self):
        self.assertIn(
            "['proposal','proposal_open_contract','buy','sell']",
            FRONTEND,
        )
        send_start = FRONTEND.index("function send(obj){")
        send_end = FRONTEND.index("function nextId()", send_start)
        send_impl = FRONTEND[send_start:send_end]
        self.assertIn("DERIV_TRADE_BUCKET_LIMIT", send_impl)
        self.assertIn("persistDerivTradeRequestTimes(times)", send_impl)

    def test_trade_reserves_proposal_and_buy_then_guards_contract_stream_separately(self):
        start = FRONTEND.index("function maybeRequestTrade(pred){")
        end = FRONTEND.index("function handleProposal(data){", start)
        trade_flow = FRONTEND[start:end]
        self.assertIn("reserveDerivTradeCalls(2)", trade_flow)
        self.assertLess(
            trade_flow.index("reserveDerivTradeCalls(2)"),
            trade_flow.index("send({proposal:1"),
        )

    def test_open_contract_uses_one_guarded_subscription_helper(self):
        subscription_requests = re.findall(
            r"send\(\{proposal_open_contract\s*:\s*1,\s*contract_id\s*:\s*Number\(contractId\),\s*subscribe\s*:\s*1",
            FRONTEND,
        )
        self.assertEqual(len(subscription_requests), 1)
        start = FRONTEND.index("function subscribeActiveContract(){")
        end = FRONTEND.index("function send(obj){", start)
        helper = FRONTEND[start:end]
        self.assertIn("state.contractSubscribedForId===contractId", helper)
        self.assertIn("state.contractSubscribePendingForId===contractId", helper)
        self.assertIn("Date.now()<state.rateLimitUntil", helper)
        self.assertIn("subscribe:1", helper)
        status_start = FRONTEND.index("function requestContractStatusSnapshot(")
        status_end = FRONTEND.index("function subscribeActiveContract(", status_start)
        status_snapshot = FRONTEND[status_start:status_end]
        self.assertIn("send({proposal_open_contract:1,contract_id:Number(id),req_id:requestId})", status_snapshot)
        self.assertNotIn("subscribe:1", status_snapshot)

    def test_rate_limit_uses_exponential_backoff_and_retries_contract_stream(self):
        self.assertIn("DERIV_RATE_LIMIT_MAX_BACKOFF_MS=300000", FRONTEND)
        self.assertIn("DERIV_RATE_LIMIT_MAX_BACKOFF_MS,delay*2", FRONTEND)
        self.assertIn("scheduleContractSubscriptionRetry(retryDelay||5000)", FRONTEND)

    def test_contract_subscription_is_released_after_settlement(self):
        self.assertIn("send({forget:state.contractSubscriptionId", FRONTEND)
        self.assertIn("state.contractSubscribedForId=null", FRONTEND)


if __name__ == "__main__":
    unittest.main()
