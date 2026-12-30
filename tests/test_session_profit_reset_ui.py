import unittest
from pathlib import Path


class SessionProfitResetUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")

    def test_reset_action_exists_once_and_is_bound(self):
        self.assertEqual(self.html.count('id="resetSessionPL"'), 1)
        self.assertIn('$("resetSessionPL").addEventListener("click",resetSessionProfit);', self.html)

    def test_reset_only_zeros_session_pl_and_persists_it(self):
        start = self.html.index("function resetSessionProfit(){")
        end = self.html.index('  $("resetSessionPL").addEventListener', start)
        reset_function = self.html[start:end]
        self.assertIn("state.session.pl=0;", reset_function)
        self.assertIn("persistMartingaleState();", reset_function)
        self.assertIn("renderStats();", reset_function)
        self.assertIn("const wasAuto=state.auto;", reset_function)
        self.assertNotIn("state.auto=false;", reset_function)
        self.assertNotIn("state.paused=true;", reset_function)
        self.assertIn("O estado da operação automática será preservado", reset_function)
        self.assertNotIn("state.session.trades=", reset_function)
        self.assertNotIn("state.session.wins=", reset_function)
        self.assertNotIn("state.session.losses=", reset_function)
        self.assertNotIn("state.session.martingaleStep=", reset_function)

    def test_reset_is_guarded_while_a_contract_or_proposal_is_open(self):
        start = self.html.index("function resetSessionProfit(){")
        end = self.html.index('  $("resetSessionPL").addEventListener', start)
        reset_function = self.html[start:end]
        self.assertIn("state.activeContract||state.pendingProposal", reset_function)
        self.assertIn("window.confirm(message)", reset_function)

    def test_reset_control_locks_for_pending_buy_confirmation(self):
        self.assertIn("state.activeContract||state.pendingProposal||state.pendingBuyMeta", self.html)

    def test_market_tabs_and_live_chart_are_present(self):
        self.assertEqual(self.html.count('id="modeTag"'), 1)
        self.assertEqual(self.html.count('id="symbol"'), 1)
        self.assertIn('id="priceChart"', self.html)
        self.assertIn('function renderPriceChart()', self.html)
        self.assertIn('class="market-tab active" data-symbol="R_10"', self.html)

    def test_deriv_inspired_layout_keeps_albert_einstein_brand(self):
        self.assertIn("ALBERT EINSTEIN AI", self.html)
        self.assertIn('class="primary-nav"', self.html)
        self.assertIn('class="market-toolbar"', self.html)
        self.assertIn('href="#neural-analysis"', self.html)
        self.assertIn('href="#history"', self.html)


if __name__ == "__main__":
    unittest.main()
