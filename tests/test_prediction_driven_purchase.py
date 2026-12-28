import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UI = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
RUNNER = (ROOT / "server_runner.py").read_text(encoding="utf-8")


def source_block(source: str, start: str, end: str) -> str:
    first = source.index(start)
    last = source.index(end, first)
    return source[first:last]


class PredictionDrivenPurchaseTests(unittest.TestCase):
    def test_browser_uses_only_forecast_direction_as_statistical_purchase_signal(self):
        request = source_block(
            UI,
            "function maybeRequestTrade(pred){",
            "function handleProposal(data){",
        )
        self.assertIn("['EVEN','ODD'].includes(pred.decision)", request)
        self.assertNotIn("eligible_for_demo_trade", request)
        self.assertNotIn("expected_value_gate", request)
        self.assertNotIn("EV Gate", request)

    def test_each_tick_attempts_the_directional_forecast_without_eligibility_veto(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(digit){",
        )
        self.assertIn(
            'if(state.auto&&state.mode==="demo"&&!state.paused&&!state.neuralBlocked)maybeRequestTrade(state.lastPrediction);',
            processor,
        )
        self.assertNotIn("&&result.eligible_for_demo_trade", processor)
        self.assertIn("updatePredictionUI(state.lastPrediction)", processor)

    def test_trade_request_is_dispatched_before_heavy_panel_rendering(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(digit){",
        )
        dispatch = processor.index(
            'if(state.auto&&state.mode==="demo"&&!state.paused&&!state.neuralBlocked)maybeRequestTrade(state.lastPrediction);'
        )
        forecast_render = processor.index("updatePredictionUI(state.lastPrediction)")
        history_render = processor.index("updateSavedForecastsFromTick(result)")
        self.assertLess(dispatch, forecast_render)
        self.assertLess(dispatch, history_render)

    def test_fixed_two_second_interval_limits_ui_trade_attempts(self):
        request = source_block(
            UI,
            "function maybeRequestTrade(pred){",
            "function handleProposal(data){",
        )
        self.assertIn("const MIN_TRADE_INTERVAL_MS=2000", UI)
        self.assertIn("now-state.lastTradeRequestAt<MIN_TRADE_INTERVAL_MS", request)
        self.assertIn("state.lastTradeRequestAt=Date.now()", request)
        self.assertNotIn("setTimeout", request)
        self.assertIn("state.activeContract", request)
        self.assertIn("state.pendingSettlement", request)

    def test_fixed_two_second_interval_limits_actual_buy_requests(self):
        proposal = source_block(
            UI,
            "function handleProposal(data){",
            "function handleBuy(data){",
        )
        self.assertIn("Date.now()-state.lastBuyRequestAt<MIN_TRADE_INTERVAL_MS", proposal)
        self.assertIn("state.lastBuyRequestAt=Date.now()", proposal)
        self.assertIn("state.tickCount!==pending.marketTickCount", proposal)

        settlement = source_block(
            UI,
            "async function finalizeDemoContractSettlement",
            "async function handleContract",
        )
        self.assertNotIn("maybeRequestTrade(state.lastPrediction)", settlement)
        self.assertIn("previsão gerada por um novo tick", settlement)

        self.assertIn("MIN_ACTION_INTERVAL_SECONDS = 2.0", RUNNER)
        self.assertIn('now - last_trade_at < MIN_ACTION_INTERVAL_SECONDS', RUNNER)
        self.assertIn('state["lastTradeAt"] = time.time()', RUNNER)
        self.assertIn('if self.active_contract or state.get("buyUncertain")', RUNNER)
        self.assertIn('prediction_seq <= int(state.get("lastTradeSeq"', RUNNER)

    def test_worker_logs_at_most_one_prediction_event_every_two_seconds(self):
        tick = source_block(
            RUNNER,
            "async def handle_tick(self, tick:",
            "def settings(self)",
        )
        self.assertIn("lastPredictionEventAt", tick)
        self.assertIn("now - last_prediction_event_at >= MIN_ACTION_INTERVAL_SECONDS", tick)
        self.assertIn('state["lastPredictionEventAt"] = now', tick)
        self.assertIn("await self.api_post(\"/api/neural/tick\"", tick)
        self.assertIn("state[\"lastPrediction\"] = prediction", tick)

    def test_worker_synchronizes_prediction_trade_state_and_event_history_every_two_seconds(self):
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("CONTROL_POLL_SECONDS = 2.0", RUNNER)
        self.assertIn("setInterval(()=>pollServerRunner(false),2000)", UI)
        self.assertIn("applyRunnerEventJournal(session.events,payload.runner_id)", UI)
        self.assertIn("const runnerEventCursor=state.lastRunnerEventRunnerId===String(state.cloudRunner.runnerId||'')", UI)
        self.assertIn("syncCredentials.since_event_seq=runnerEventCursor", UI)
        self.assertIn("payload.neural_sync", UI)
        self.assertIn("def runner_sync_snapshot(", backend)
        self.assertIn('"forecast_history": forecasts', backend)
        self.assertIn('"last_prediction": previous', backend)
        self.assertIn('"operation_prequential":', backend)
        self.assertIn("CREATE TABLE IF NOT EXISTS runner_events", backend)
        self.assertIn("since_event_seq: int = Field(default=0, ge=0)", backend)
        self.assertIn('"event_seq": event_seq', backend)
        self.assertIn('session_state["events"] = synced_events', backend)
        self.assertIn('"persisted_event_seq": persisted_event_seq', backend)

    def test_trade_pipeline_does_not_block_tick_ingestion_and_rejects_stale_signal(self):
        tick = source_block(
            RUNNER,
            "async def handle_tick(self, tick:",
            "def settings(self)",
        )
        trade = source_block(
            RUNNER,
            "async def maybe_trade(self, result:",
            "async def _pause_on_server",
        )
        self.assertIn("asyncio.create_task(", tick)
        self.assertIn("self.trade_task", tick)
        self.assertNotIn("await self.maybe_trade(", tick)
        self.assertNotIn("await self.update(", tick)
        control = source_block(
            RUNNER,
            "async def stream_loop(self)",
            "async def handle_tick(self, tick:",
        )
        self.assertIn("await self.update(", control)
        self.assertLess(control.index("await self.update("), control.index("lease = await self.get_lease()"))
        self.assertIn("prediction_seq = int(prediction.get(\"seq\", 0) or 0)", trade)
        self.assertIn("self.seq != prediction_seq", trade)
        self.assertIn("Cotação descartada: chegou um novo tick antes da compra", trade)
        self.assertIn('state["lastTradeSeq"] = prediction_seq', trade)
        self.assertEqual(trade.count("await self.get_lease()"), 1)
        self.assertLess(
            trade.index('"proposal": 1'),
            trade.index("lease = await self.get_lease()"),
        )

    def test_browser_never_reuses_previous_forecast_after_settlement(self):
        settlement = source_block(
            UI,
            "async function finalizeDemoContractSettlement",
            "async function handleContract",
        )
        self.assertNotIn("maybeRequestTrade(state.lastPrediction)", settlement)
        proposal = source_block(
            UI,
            "function handleProposal(data){",
            "function handleBuy(data){",
        )
        self.assertIn("state.tickCount!==pending.marketTickCount", proposal)
        self.assertNotIn("ageTicks>5", proposal)

    def test_professor_exposes_operation_level_prequential_learning(self):
        self.assertIn("operationPrequential=trades.operation_prequential||{}", UI)
        self.assertIn("Resultados de operações avaliados prequentialmente", UI)
        self.assertIn("Feedback de agentes por liquidação", UI)
        self.assertIn("operation_prequential_status", UI)
        self.assertIn("operationBriers=operationPrequential.agent_brier||{}", UI)
        self.assertIn("Brier operação ", UI)
        self.assertIn("peso operação ", UI)
        auditor = (ROOT / "einstein_auditor.py").read_text(encoding="utf-8")
        self.assertIn("def _score_operation_agents", auditor)
        self.assertIn("def operation_weight_multipliers", auditor)
        self.assertIn("frozen_agent_p_win_vs_settled_contract_outcome", auditor)
        self.assertIn("operation_weight_multipliers", (ROOT / "main.py").read_text(encoding="utf-8"))

    def test_two_second_poll_never_dispatches_a_purchase_by_itself(self):
        polling = source_block(
            UI,
            "async function pollServerRunner(forceNeural=false){",
            "async function restoreServerRunner(){",
        )
        self.assertIn("apiPost('/api/runner/status'", polling)
        self.assertIn("applyNeuralSnapshot(payload.neural_sync)", polling)
        self.assertNotIn("maybeRequestTrade(", polling)
        self.assertIn("setInterval(()=>pollServerRunner(false),2000)", UI)
        # A compra permanece associada a uma previsão nova, não ao temporizador.
        purchase = source_block(
            UI,
            "function maybeRequestTrade(pred){",
            "function handleProposal(data){",
        )
        self.assertIn("predictionSeq<=state.lastTradeTick", purchase)
        self.assertIn("state.activeContract", purchase)
        self.assertIn("state.pendingSettlement", purchase)

    def test_termux_forecast_restore_is_attempted_before_neural_seed(self):
        restore = UI.index('apiPost("/api/neural/restore_client"')
        seed = UI.index('apiPost("/api/neural/seed"')
        self.assertLess(restore, seed)
        self.assertIn("localStorage.setItem(NEURAL_CLIENT_KEY,state.neuralClientId)", UI)
        self.assertIn("archive.forecast_total", UI)

    def test_wait_never_creates_a_purchase_and_diagnostics_do_not_control_the_signal(self):
        request = source_block(
            UI,
            "function maybeRequestTrade(pred){",
            "function handleProposal(data){",
        )
        display = source_block(
            UI,
            "function updatePredictionUI(pred){",
            "function correlationTone(value, percent=false){",
        )
        self.assertIn("['EVEN','ODD'].includes(pred.decision)", request)
        self.assertIn("Sem compra: o resultado atual da previsão é AGUARDAR", display)
        self.assertIn("Brier, EV, Máquina do Tempo e demais análises continuam ativos como diagnósticos", display)
        self.assertNotIn("eligible_for_demo_trade", display)

    def test_browser_keeps_execution_safety_controls_separate_from_prediction(self):
        request = source_block(
            UI,
            "function maybeRequestTrade(pred){",
            "function handleProposal(data){",
        )
        proposal = source_block(
            UI,
            "function handleProposal(data){",
            "function handleBuy(data){",
        )
        for safeguard in (
            "state.mode!=='demo'",
            "state.activeContract",
            "state.pendingProposal",
            "state.tradeOutbox.length",
            "state.session.pl<=-maxLoss",
            "state.balance",
            "state.rateLimitUntil",
        ):
            self.assertIn(safeguard, request)
        for safeguard in (
            "state.mode!=='demo'",
            "state.neuralBlocked",
            "state.tickCount!==pending.marketTickCount",
            "pending.martingaleStep",
            "state.balance",
            "send({buy:p.id,price:ask",
        ):
            self.assertIn(safeguard, proposal)
        self.assertNotIn("EV Gate", proposal)
        self.assertNotIn("evReference?.ready", proposal)

    def test_cloud_worker_does_not_use_statistical_eligibility_or_ev_as_purchase_veto(self):
        tree = ast.parse(RUNNER)
        methods = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "maybe_trade"
        ]
        self.assertEqual(len(methods), 1)
        method = methods[0]
        lines = RUNNER.splitlines()
        body = "\n".join(lines[method.lineno - 1:method.end_lineno])
        self.assertIn('prediction["decision"] not in ("EVEN", "ODD")', body)
        self.assertNotIn("eligible_for_demo_trade", body)
        self.assertNotIn("expected_value_gate", body)
        self.assertIn("if self.active_contract or state.get(\"buyUncertain\")", body)
        self.assertIn("if float(state.get(\"pl\", 0.0)) <= -abs(max_loss)", body)
        self.assertIn("if amount > self.balance", body)
        self.assertIn('contract_type = "DIGITEVEN" if prediction["decision"] == "EVEN" else "DIGITODD"', body)

    def test_cloud_worker_retains_statistical_eligibility_as_diagnostic_metadata(self):
        self.assertIn('"eligible": bool(result.get("eligible_for_demo_trade"))', RUNNER)
        self.assertIn("def _live_ev_reference", (ROOT / "main.py").read_text(encoding="utf-8"))
        self.assertIn("expected_value_reference(", (ROOT / "einstein_intelligence.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
