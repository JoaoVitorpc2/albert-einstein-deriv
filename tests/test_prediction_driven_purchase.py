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
            "async function maybeRequestTradeNow(pred){",
            "async function handleProposal(data){",
        )
        self.assertIn("['EVEN','ODD'].includes(pred.decision)", request)
        self.assertNotIn("eligible_for_demo_trade", request)
        self.assertNotIn("expected_value_gate", request)
        self.assertNotIn("EV Gate", request)

    def test_each_tick_attempts_the_directional_forecast_without_eligibility_veto(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(tick){",
        )
        self.assertIn(
            "maybeRequestTrade(state.lastPrediction)",
            processor,
        )
        self.assertNotIn("&&result.eligible_for_demo_trade", processor)
        self.assertIn("updatePredictionUI(state.lastPrediction,staleSignalMessage)", processor)

    def test_trade_request_is_dispatched_before_heavy_panel_rendering(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(tick){",
        )
        dispatch = processor.index(
            "maybeRequestTrade(state.lastPrediction)"
        )
        forecast_render = processor.index("updatePredictionUI(state.lastPrediction,staleSignalMessage)")
        history_render = processor.index("updateSavedForecastsFromTick(result)", dispatch)
        self.assertLess(dispatch, forecast_render)
        self.assertLess(dispatch, history_render)

    def test_browser_enforces_1700ms_minimum_between_deriv_buys(self):
        request = source_block(
            UI,
            "async function maybeRequestTradeNow(pred){",
            "async function handleProposal(data){",
        )
        proposal = source_block(
            UI,
            "async function handleProposal(data){",
            "function handleBuy(data){",
        )
        self.assertIn("const MIN_BUY_INTERVAL_MS=1700;", UI)
        self.assertIn("const elapsedSinceLastBuyMs=Math.max(0,Date.now()-lastBuyRequestAtMs);", request)
        self.assertIn("remainingBuyIntervalMs>0", request)
        self.assertIn("scheduleTradeAfterBuyInterval(pred,remainingBuyIntervalMs)", request)
        self.assertNotIn("await new Promise(resolve=>setTimeout(resolve,remainingBuyIntervalMs))", request)
        self.assertLess(
            request.index("scheduleTradeAfterBuyInterval(pred,remainingBuyIntervalMs)"),
            request.index("send({proposal:1"),
        )
        self.assertIn("state.lastDerivEpoch)!==Number(pred.derivEpoch)", request)
        self.assertIn("state.lastBuyRequestAtMs=buySentAt", proposal)
        self.assertLess(
            proposal.index("state.lastBuyRequestAtMs=buySentAt"),
            proposal.index("send({buy:"),
        )
        self.assertIn("lastBuyRequestAtMs:state.lastBuyRequestAtMs", UI)
        self.assertIn("localStorage.setItem(state.buyIntervalStorageKey,String(state.lastBuyRequestAtMs||0))", UI)
        self.assertIn("predictionSeq<=state.lastTradeTick", request)
        self.assertNotIn("state.tickCount!==pending.marketTickCount", proposal)

    def test_browser_keeps_processing_ticks_during_1700ms_buy_wait_and_uses_latest_prediction(self):
        scheduler = source_block(
            UI,
            "function scheduleTradeAfterBuyInterval(pred,remainingMs){",
            "async function maybeRequestTradeNow(pred){",
        )
        request = source_block(
            UI,
            "async function maybeRequestTradeNow(pred){",
            "async function handleProposal(data){",
        )
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(tick){",
        )
        self.assertIn("state.buyIntervalTimer=setTimeout(", scheduler)
        self.assertIn("const latest=state.lastPrediction", scheduler)
        self.assertIn("void maybeRequestTrade(latest)", scheduler)
        self.assertNotIn("await new Promise(resolve=>setTimeout(resolve,remainingBuyIntervalMs))", request)
        # The neural queue must never await the separate proposal/buy pipeline:
        # each next Deriv tick must be processed even while a trade request is in flight.
        self.assertIn("void maybeRequestTrade(state.lastPrediction)", processor)
        self.assertNotIn("await maybeRequestTrade(state.lastPrediction)", processor)
        self.assertIn("state.tradePipelinePromise", UI)
        self.assertIn("tradePipelinePromise=task.catch", UI)
        self.assertIn("state.lastDerivEpoch)!==Number(pred.derivEpoch)", request)

    def test_browser_filters_exact_deriv_cadence_before_dispatching_trade(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(tick){",
        )
        self.assertIn("if(result.cadence_valid!==true)", processor)
        self.assertLess(
            processor.index("if(result.cadence_valid!==true)"),
            processor.index("maybeRequestTrade(state.lastPrediction)"),
        )

    def test_worker_processes_ticks_without_logging_predictions_as_events(self):
        tick = source_block(
            RUNNER,
            "async def handle_tick(",
            "def _observe_trade_task",
        )
        self.assertIn('await self.api_post("/api/neural/tick"', tick)
        self.assertIn('state["lastPrediction"] = prediction', tick)
        self.assertIn('"worker_arrival_interval_ms": arrival_interval_ms', tick)
        self.assertIn('"worker_queue_wait_ms": queue_wait_ms', tick)
        self.assertNotIn('"PREDICTION"', tick)
        self.assertNotIn("lastPredictionEventAt", RUNNER)
        self.assertNotIn("MIN_ACTION_INTERVAL_SECONDS", RUNNER)
        self.assertIn("MIN_BUY_INTERVAL_MS = 1_700.0", RUNNER)
        self.assertIn("def _buy_interval_remaining_ms", RUNNER)
        self.assertIn("async with self.buy_send_lock", RUNNER)
        wrapper = source_block(RUNNER, "async def maybe_trade(", "async def _maybe_trade_for_tick(")
        self.assertIn("await self._wait_for_contract_idle(prediction)", wrapper)
        self.assertIn("await self._maybe_trade_for_tick(", wrapper)
        self.assertNotIn("async with lock:", wrapper)
        self.assertNotIn("trade_pipeline_lock", RUNNER)
        self.assertIn('"passthrough": trade_correlation', RUNNER)

    def test_browser_reports_each_silent_trade_gate_without_removing_protections(self):
        request = source_block(
            UI,
            "function reportTradeBlock(reason,key,signal=state.lastPrediction,timingExtra=null){",
            "async function handleProposal(data){",
        )
        self.assertNotIn("motor neural ainda não está sincronizado", request)
        for reason in (
            "fila financeira ainda está inicializando",
            "armazenamento da fila financeira indisponível",
            "resultado(s) financeiro(s) foram rejeitados pelo servidor e exigem revisão",
            "existe uma liquidação pendente de gravação",
            "já existe uma proposta mais recente aguardando resposta da Deriv",
            "já existe um contrato DEMO em acompanhamento",
            "moeda da conta ainda não foi confirmada pela Deriv",
            "somente PAR ou ÍMPAR gera uma proposta",
            "previsão repetida ou fora da sequência atual",
            "limite temporário de chamadas da Deriv ainda está ativo",
            "aguardando saldo confirmado pela Deriv",
        ):
            self.assertIn(reason, request)
        self.assertIn("function reportTradeBlock(reason,key,signal=state.lastPrediction,timingExtra=null)", UI)
        self.assertIn("now-state.lastTradeBlockLogAt>=15000", UI)
        self.assertIn("Entrada DEMO não enviada:", UI)

    def test_local_browser_shows_exact_cadence_rejections_instead_of_silently_discarding(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(tick){",
        )
        self.assertIn("rejectedInterval.toFixed(0)+' ms'", processor)
        self.assertIn("intervalo real entre ticks inválido ou indisponível", processor)
        self.assertIn("Nenhuma compra será deslocada para outro tick", processor)
        self.assertIn("state.lastCadenceNoticeAt", processor)


    def test_cloud_worker_trade_path_has_no_artificial_two_second_cooldown(self):
        trade = source_block(
            RUNNER,
            "async def _maybe_trade_for_tick(",
            "async def _pause_on_server",
        )
        self.assertNotIn("lastTradeAt", trade)
        self.assertNotIn("MIN_ACTION_INTERVAL_SECONDS", trade)
        self.assertIn('result.get("cadence_valid") is not True', trade)
        self.assertIn('prediction.get("decision") not in ("EVEN", "ODD")', trade)
        self.assertNotIn("eligible_for_demo_trade", trade)
        self.assertNotIn('prediction.get("eligible")', trade)
        handle_tick = source_block(
            RUNNER,
            "async def handle_tick(",
            "def _observe_trade_task",
        )
        dispatch_gate = source_block(handle_tick, "dispatch_allowed = (", "\n        )")
        self.assertIn('decision in ("EVEN", "ODD")', dispatch_gate)
        self.assertNotIn("eligible_for_demo_trade", dispatch_gate)
        self.assertNotIn("deriv_trade_is_eligible", handle_tick)
        self.assertIn("result.get(\"new_forecast\")", trade)
        self.assertIn("prediction_seq = int(prediction.get(\"seq\", 0) or 0)", trade)
        self.assertNotIn("self.seq != prediction_seq", trade)
        self.assertIn("int(proposal_spot_time) != int(prediction_epoch or 0)", trade)

    def test_cloud_panel_uses_live_websocket_instead_of_fast_snapshot_polling(self):
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn('@app.websocket("/ws/runner/{runner_id}")', backend)
        tick_route = source_block(
            backend,
            '@app.post("/api/neural/tick")',
            '@app.post("/api/neural/tick_batch")',
        )
        self.assertIn('_broadcast_runner_stream(payload.runner_id, {', tick_route)
        self.assertLess(
            tick_route.index("_broadcast_runner_stream("),
            tick_route.index("NEURAL._write_prediction_events("),
        )
        self.assertIn('"server_compute_ms": round(server_compute_ms, 2)', tick_route)
        self.assertIn("WebSocketDisconnect", backend)
        self.assertIn("worker_arrival_interval_ms", backend)
        self.assertIn("server_processing_ms", backend)
        self.assertIn("persistence_ms", backend)
        self.assertIn("def runner_sync_snapshot(", backend)
        self.assertIn('"forecast_history": forecasts', backend)
        self.assertIn('"last_prediction": previous', backend)
        self.assertIn('"operation_prequential":', backend)
        self.assertIn('setInterval(()=>pollServerRunner(false),4000)', UI)
        self.assertIn("startRunnerLiveStream()", UI)
        self.assertIn("applyLiveRunnerPrediction(payload)", UI)
        self.assertNotIn("setInterval(()=>pollServerRunner(false),250)", UI)
        self.assertIn("function renderTickTelemetry(timing,seq)", UI)
        self.assertIn("include_neural: bool = Field(default=False)", backend)
        self.assertIn("syncCredentials.include_neural=Boolean(forceNeural)", UI)
        self.assertIn("if payload.include_neural else None", backend)
        self.assertIn('"cadence_valid": cadence_valid', tick_route)
        self.assertIn('"cadence_interval_ms": (', tick_route)

    def test_live_prediction_is_pushed_before_database_persistence(self):
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        tick_route = source_block(
            backend,
            '@app.post("/api/neural/tick")',
            '@app.post("/api/neural/tick_batch")',
        )
        self.assertLess(
            tick_route.index("_broadcast_runner_stream("),
            tick_route.index("NEURAL._write_prediction_events("),
        )
        self.assertIn('"persistence_ms": None', tick_route)
        self.assertIn('"server_total_ms": None', tick_route)
        self.assertIn('"server_compute_ms": round(server_compute_ms, 2)', tick_route)
        self.assertIn("persistence_ms = (time.perf_counter() - persistence_started)", tick_route)

    def test_tick_arrival_clock_is_captured_in_the_deriv_websocket_reader(self):
        reader = source_block(
            RUNNER,
            "async def _reader(self)",
            "async def request(self, payload:",
        )
        stream = source_block(
            RUNNER,
            "async def stream_loop(self)",
            "async def handle_tick(",
        )
        self.assertIn("received_at = time.time()", reader)
        self.assertIn("received_monotonic = time.perf_counter()", reader)
        self.assertIn("self.on_tick_received(received_at, received_monotonic)", reader)
        self.assertIn('message["_runner_received_at"] = received_at', reader)
        self.assertIn('message["_runner_receive_counter"] = receive_counter', reader)
        self.assertIn("on_tick_received=self.observe_tick_received", RUNNER)
        self.assertIn('queued_monotonic = finite_number(message.get("_runner_received_monotonic"))', stream)
        self.assertIn("self.latest_received_tick_counter += 1", RUNNER)

    def test_worker_receives_ticks_while_neural_processing_runs_in_order(self):
        stream = source_block(
            RUNNER,
            "async def stream_loop(self)",
            "async def handle_tick(",
        )
        processor = source_block(
            RUNNER,
            "async def _tick_processing_loop(self)",
            "async def stream_loop(self)",
        )
        tick = source_block(
            RUNNER,
            "async def handle_tick(",
            "def _observe_trade_task",
        )
        trade = source_block(
            RUNNER,
            "async def _maybe_trade_for_tick(",
            "async def _pause_on_server",
        )
        self.assertIn("asyncio.create_task(self._tick_processing_loop())", stream)
        self.assertIn("self.tick_queue.put_nowait(", stream)
        self.assertIn("await self.handle_tick(", processor)
        self.assertIn("self.tick_queue.task_done()", processor)
        self.assertIn("await self.api_post(\"/api/neural/tick\"", tick)
        self.assertIn('"deriv_epoch": deriv_epoch', tick)
        self.assertIn('"deriv_tick_id": tick_id', tick)
        self.assertIn('"worker_received_at": received_at', tick)
        self.assertNotIn("self.seq != prediction_seq", trade)
        self.assertIn("int(proposal_spot_time) != int(prediction_epoch or 0)", trade)
        self.assertIn("latest_received_tick_counter", trade)
        self.assertIn('"buy": str(proposal_id)', trade)
        self.assertIn('"proposal": 1', trade)
        self.assertIn('"contract_type": contract_type', trade)
        self.assertIn('"duration": 1', trade)
        self.assertIn('"duration_unit": "t"', trade)
        self.assertNotIn("await self.get_lease()", trade)

    def test_browser_never_reuses_previous_forecast_after_settlement(self):
        settlement = source_block(
            UI,
            "async function finalizeDemoContractSettlement",
            "async function handleContract",
        )
        handle = source_block(
            UI,
            "async function handleContract(c){",
            "function renderAutomationStatus(message=null){",
        )
        self.assertIn("void maybeRequestTrade(latest)", handle)
        self.assertIn("state.lastLiveTickIdentity===String(latest.derivTickId)", handle)
        self.assertIn("Number(state.lastDerivEpoch)===Number(latest.derivEpoch)", handle)
        proposal = source_block(
            UI,
            "async function handleProposal(data){",
            "function handleBuy(data){",
        )
        self.assertNotIn("state.tickCount!==pending.marketTickCount", proposal)
        self.assertNotIn("ageTicks>5", proposal)

    def test_professor_exposes_operation_level_prequential_learning(self):
        self.assertIn("operationPrequential=trades.operation_prequential||{}", UI)
        self.assertIn("Resultados de operações avaliados prequentialmente", UI)
        self.assertIn("Feedback de agentes por liquidação", UI)
        self.assertIn("const operationContracts=Number(operationPrequential.scored_contracts||0)", UI)
        self.assertIn("const operationAgentSamples=Number(operationPrequential.agent_samples||0)", UI)
        self.assertIn("operationBriers=operationPrequential.agent_brier||{}", UI)
        self.assertIn("Brier operação ", UI)
        self.assertIn("peso operação ", UI)
        auditor = (ROOT / "einstein_auditor.py").read_text(encoding="utf-8")
        self.assertIn("def _score_operation_agents", auditor)
        self.assertIn("def operation_weight_multipliers", auditor)
        self.assertIn("frozen_agent_p_win_vs_settled_contract_outcome", auditor)
        self.assertIn("operation_weight_multipliers", (ROOT / "main.py").read_text(encoding="utf-8"))

    def test_purchase_history_contains_only_purchase_events_and_results_are_separate(self):
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn('"TRADE_OPENED"', backend)
        self.assertIn('"ENTRY_REJECTED"', backend)
        self.assertIn('{"TRADE_SETTLED"}', backend)
        self.assertIn('event_type IN ({placeholders})', backend)
        self.assertIn('event_type=\'TRADE_SETTLED\'', backend)
        self.assertIn('session_state["trade_results"] = trade_results', backend)
        self.assertIn("RUNNER_PURCHASE_EVENT_TYPES=new Set([", UI)
        for event_type in ("TICK_AUDIT", "ENTRY_SKIPPED", "PROPOSAL_SUBMITTED", "PROPOSAL_DELAYED", "PROPOSAL_REJECTED", "PROPOSAL_UNCONFIRMED", "TRADE_OPENED", "ENTRY_REJECTED", "ENTRY_UNCONFIRMED"):
            self.assertIn("'" + event_type + "'", UI)
        self.assertIn('id="purchaseHistoryTab"', UI)
        self.assertIn('id="tradeResultsTab"', UI)
        self.assertIn('id="tradeResultsPane"', UI)
        self.assertIn("function addPurchaseLog(", UI)
        self.assertIn("function renderTradeResults(incoming)", UI)
        self.assertIn("loadTradeResults();renderTradeResults(state.tradeResults)", UI)
        add_log = source_block(UI, "function addLog(message,type='info'){", "function renderPurchaseLog(){")
        self.assertIn("state.systemLog.unshift", add_log)
        self.assertNotIn("$('eventLog')", add_log)

    def test_termux_forecast_restore_is_attempted_before_neural_seed(self):
        restore = UI.index('apiPost("/api/neural/restore_client"')
        seed = UI.index('apiPost("/api/neural/seed"')
        self.assertLess(restore, seed)
        self.assertIn("localStorage.setItem(NEURAL_CLIENT_KEY,state.neuralClientId)", UI)
        self.assertIn("archive.forecast_total", UI)

    def test_wait_never_creates_a_purchase_and_diagnostics_do_not_control_the_signal(self):
        request = source_block(
            UI,
            "async function maybeRequestTradeNow(pred){",
            "async function handleProposal(data){",
        )
        display = source_block(
            UI,
            "function updatePredictionUI(pred,waitingMessage=null){",
            "function correlationTone(value, percent=false){",
        )
        self.assertIn("['EVEN','ODD'].includes(pred.decision)", request)
        self.assertIn("Sem compra: o resultado atual da previsão é AGUARDAR", display)
        self.assertIn("Brier, EV, Máquina do Tempo e demais análises continuam ativos como diagnósticos", display)
        self.assertNotIn("eligible_for_demo_trade", display)

    def test_browser_keeps_execution_safety_controls_separate_from_prediction(self):
        request = source_block(
            UI,
            "async function maybeRequestTradeNow(pred){",
            "async function handleProposal(data){",
        )
        proposal = source_block(
            UI,
            "async function handleProposal(data){",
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
            "state.paused",
            "if(proposalSpotEpoch===null)",
            "pending.martingaleStep",
            "state.balance",
            "send({buy:p.id,price:ask",
        ):
            self.assertIn(safeguard, proposal)
        self.assertNotIn("state.neuralBlocked", proposal)
        self.assertNotIn("EV Gate", proposal)
        self.assertNotIn("evReference?.ready", proposal)

    def test_browser_waits_for_new_api_terminal_status_before_recording_a_result(self):
        settlement_gate = source_block(
            UI,
            "function isContractSettled(contract){",
            "function finiteDerivMoney(value){",
        )
        self.assertIn("['won','lost','sold','cancelled'].includes(status)", settlement_gate)
        settlement_code = "\n".join(line.split("//", 1)[0] for line in settlement_gate.splitlines())
        self.assertIn("isApiTrue(contract?.is_expired)", settlement_code)
        self.assertIn("isApiTrue(contract?.is_sold)", settlement_code)
        self.assertNotIn("'expired'", settlement_code)

    def test_browser_requires_authoritative_profit_and_only_falls_back_for_sold_contracts(self):
        settlement = source_block(
            UI,
            "async function handleContract(c){",
            "function pauseBot(reason){",
        )
        self.assertIn("finiteDerivMoney(c.profit)", settlement)
        self.assertIn("String(c.status||'').trim().toLowerCase()==='sold'", settlement)
        self.assertIn("finiteDerivMoney(c.sell_price)", settlement)
        self.assertIn("if(profit===null)", settlement)
        self.assertNotIn("Number(c.profit)", settlement)
        self.assertNotIn("Number(c.sell_price)", settlement)

    def test_browser_persists_settlement_locally_before_background_professor_sync(self):
        record = source_block(
            UI,
            "async function recordDemoTradeOutcome(meta,contractId,profit){",
            "async function finalizeDemoContractSettlement",
        )
        self.assertIn("await enqueueDemoTradeResult(payload)", record)
        self.assertNotIn("apiPost('/api/neural/trade_result'", record)
        self.assertIn("sincronização do Professor Einstein segue em segundo plano", record)
        self.assertLess(
            record.index("await enqueueDemoTradeResult(payload)"),
            record.index("return true"),
        )
        settlement = source_block(
            UI,
            "async function handleContract(c){",
            "function pauseBot(reason){",
        )
        self.assertLess(
            settlement.index("await recordDemoTradeOutcome"),
            settlement.index("await finalizeDemoContractSettlement"),
        )

    def test_browser_requests_deriv_server_time_and_audits_tick_clock_without_changing_source_epoch(self):
        self.assertIn("send({time:1,req_id:requestId})", UI)
        self.assertIn("serverEpoch*1000", UI)
        self.assertIn("local_clock_offset_ms:tickClock.local_clock_offset_ms??null", UI)
        self.assertIn("relógio Deriv−celular", UI)
        self.assertIn("estimateDerivServerTimeMs(performance.now())", UI)
        self.assertIn("neural_queue_delay_ms:neuralQueueDelayMs", UI)
        self.assertIn("forecast_ready_lag_ms:forecastReadyLagMs", UI)
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn('"neural_queue_delay_ms": float(payload.neural_queue_delay_ms)', backend)
        self.assertIn("source_forecast.update({", backend)
        self.assertIn('"tick_clock": dict(tick_clock)', backend)
        self.assertIn('"deriv_tick_id": source_tick_id', backend)
        self.assertIn('"deriv_epoch": source_epoch', backend)
        self.assertIn('source_audit["tick_clock"] = dict(tick_clock)', backend)
        self.assertIn("timeZone:'America/Sao_Paulo'", UI)
        self.assertIn("hourCycle:'h23'", UI)

    def test_browser_audit_does_not_claim_millisecond_precision_from_epoch_seconds(self):
        render = source_block(
            UI,
            "function renderTradeResults(incoming){",
            "function escapeHtml(s){",
        )
        self.assertIn("epoch inteiro; sem precisão de ms", render)
        self.assertNotIn("Math.round(Number(entryToSettlementRaw))+' ms'", render)
        self.assertNotIn("Math.round(Number(purchaseToSettlementRaw))+' ms'", render)

    def test_worker_uses_new_api_terminal_status_and_tick_exit_time(self):
        settlement = source_block(
            RUNNER,
            "async def handle_contract(self, contract:",
            "async def main()",
        )
        self.assertIn("settled = deriv_contract_is_terminal(contract)", settlement)
        self.assertIn('if status == "sold" or finite_number(contract.get("is_sold")) == 1:', settlement)
        self.assertIn('finite_number(contract.get("is_expired"))', RUNNER)
        self.assertIn('finite_number(contract.get("is_sold"))', RUNNER)
        self.assertNotIn('contract.get("date_expiry")', settlement)
        self.assertIn('contract.get("exit_spot_time")', settlement)
        self.assertIn('contract.get("sell_time")', settlement)

    def test_browser_uses_official_buy_receipt_identity_and_per_contract_result_stream(self):
        buy = source_block(
            UI,
            "function handleBuy(data){",
            "function normalizeSettledContractMeta",
        )
        subscription = source_block(
            UI,
            "function subscribeActiveContract(){",
            "function send(obj){",
        )
        self.assertIn("buy.transaction_id", buy)
        self.assertIn("transactionId:buy.transaction_id??null", buy)
        self.assertIn("proposal_open_contract:1", subscription)
        self.assertIn("contract_id:Number(contractId)", subscription)
        self.assertIn("subscribe:1", subscription)

    def test_cloud_worker_does_not_use_statistical_eligibility_or_ev_as_purchase_veto(self):
        tree = ast.parse(RUNNER)
        methods = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "_maybe_trade_for_tick"
        ]
        self.assertEqual(len(methods), 1)
        method = methods[0]
        lines = RUNNER.splitlines()
        body = "\n".join(lines[method.lineno - 1:method.end_lineno])
        self.assertIn('prediction.get("decision") not in ("EVEN", "ODD")', body)
        self.assertNotIn("eligible_for_demo_trade", body)
        self.assertNotIn("prediction.get(\"eligible\")", body)
        self.assertNotIn("deriv_trade_is_eligible", body)
        self.assertIn('result.get("cadence_valid") is not True', body)
        self.assertIn("forecast_id != prediction_forecast_id", body)
        self.assertNotIn("expected_value_gate", body)
        self.assertNotIn("if self.active_contract or", body)
        self.assertIn("state.get(\"buyUncertain\")", body)
        self.assertIn("len(self.active_contracts)", body)
        self.assertIn('pending_requests[str(prediction_seq)] = dict(meta)', body)
        self.assertIn("if float(state.get(\"pl\", 0.0)) <= -abs(max_loss)", body)
        self.assertIn("if amount > self.balance", body)
        self.assertIn('contract_type = "DIGITEVEN" if prediction["decision"] == "EVEN" else "DIGITODD"', body)

        handle_tick = source_block(
            RUNNER,
            "async def handle_tick(",
            "def _observe_trade_task",
        )
        self.assertNotIn("deriv_trade_is_eligible", RUNNER)
        self.assertNotIn("deriv_trade_is_eligible", handle_tick)
        dispatch_gate = source_block(handle_tick, "dispatch_allowed = (", "\n        )")
        self.assertNotIn("eligible_for_demo_trade", dispatch_gate)
        self.assertIn('"eligible": bool(result.get("eligible_for_demo_trade"))', handle_tick)
        self.assertIn('and decision in ("EVEN", "ODD")', dispatch_gate)
        self.assertIn('elif decision not in ("EVEN", "ODD"):', handle_tick)
        self.assertIn("asyncio.create_task(self.maybe_trade(result, prediction))", handle_tick)

    def test_cloud_worker_buys_directly_and_tracks_every_contract_independently(self):
        trade = source_block(
            RUNNER,
            "async def _maybe_trade_for_tick(",
            "async def _pause_on_server",
        )
        settled = source_block(
            RUNNER,
            "async def handle_contract(self, contract:",
            "async def main()",
        )
        dispatch = source_block(
            RUNNER,
            "async def handle_tick(",
            "def _observe_trade_task",
        )
        self.assertIn('"buy": str(proposal_id)', trade)
        self.assertIn('"proposal": 1', trade)
        self.assertIn('"underlying_symbol": self.session["symbol"]', trade)
        self.assertIn('"proposal_open_contract": 1', trade)
        self.assertIn('self.active_contracts[contract_id] = meta', trade)
        self.assertIn('self.active_contracts.pop(contract_id, None)', settled)
        self.assertIn('contract.get("exit_spot_time")', settled)
        self.assertIn('self.settling_contracts', settled)
        self.assertIn('elif len(self.active_contracts) + pending_buy_count >= MAX_ACTIVE_CONTRACTS:', dispatch)
        self.assertIn('entry_reason_code = "open_contract_capacity"', dispatch)
        self.assertIn('elif len(self.trade_tasks) >= MAX_PENDING_TRADE_TASKS:', dispatch)
        self.assertIn('entry_reason_code = "pending_proposal_capacity"', dispatch)
        self.assertNotIn('and not self.active_contract', dispatch)

    def test_cloud_worker_retains_statistical_eligibility_as_diagnostic_metadata(self):
        self.assertIn('"eligible": bool(result.get("eligible_for_demo_trade"))', RUNNER)
        self.assertIn("def _live_ev_reference", (ROOT / "main.py").read_text(encoding="utf-8"))
        self.assertIn("expected_value_reference(", (ROOT / "einstein_intelligence.py").read_text(encoding="utf-8"))


    def test_browser_requests_history_once_then_opens_a_separate_live_ticks_subscription(self):
        request_feed = source_block(UI, "function requestFeed(){", "function connectSocket(url,mode,isReconnect=false){")
        live_subscription = source_block(UI, "function startLiveTickSubscription(){", "function onTick(tick){")
        history = source_block(UI, "function onHistory(data){", "function requestFeed(){")
        self.assertIn("ticks_history:sym,count:1000,end:'latest',style:'ticks',req_id:historyReqId", request_feed)
        self.assertNotIn("ticks_history:sym,count:1000,end:'latest',style:'ticks',subscribe:1", request_feed)
        self.assertIn("ticks:state.symbol,subscribe:1", live_subscription)
        self.assertIn("responseReqId", history)
        self.assertIn("seedNeuralHistory(state.history.slice())", history)
        self.assertIn("startLiveTickSubscription()", history)
        self.assertNotIn("queueNeuralTick", history)

    def test_browser_live_ticks_are_identity_bound_and_historical_ticks_never_enter_trade_queue(self):
        on_tick = source_block(UI, "function onTick(tick){", "function onHistory(data){")
        socket = source_block(UI, "ws.onmessage=(event)=>{", "ws.onerror=()=>")
        queue = source_block(UI, "function processPendingNeuralDigits(){", "function queueNeuralTick(tick){")
        self.assertIn("const tickIdentity=state.symbol+':'+String(tickEpoch)", on_tick)
        self.assertIn("buildTickClockAudit(tickEpoch,receivedAtWallMs,receivedMonotonic)", on_tick)
        self.assertIn("tickSource:'live_subscription'", on_tick)
        self.assertIn("LIVE_WARMUP_TICKS", on_tick)
        self.assertIn("state.tickStreamSubscriptionId", socket)
        self.assertIn("echoedCurrentSymbol", socket)
        self.assertIn("tickSource!=='live_subscription'", queue)
        self.assertIn("deriv_tick_id:tickIdentity", queue)
        self.assertIn("deriv_tick_source:tickSource", queue)

    def test_browser_discards_late_queued_signals_but_preserves_inflight_quote_identity(self):
        current_signal = source_block(UI, "function isValidLiveDerivSignal(signal){", "function maybeRequestTrade(pred){")
        request = source_block(UI, "function maybeRequestTrade(pred){", "async function handleProposal(data){")
        proposal = source_block(UI, "async function handleProposal(data){", "function handleBuy(data){")
        self.assertIn("signal?.tickSource==='live_subscription'", current_signal)
        self.assertIn("signal?.symbol===state.symbol", current_signal)
        freshness = source_block(UI, "function liveSignalFreshness(signal){", "function maybeRequestTrade(pred){")
        self.assertIn("signal?.derivTickId===state.symbol+':'+String(sourceEpoch)", current_signal)
        self.assertNotIn("state.lastLiveTickIdentity", freshness)
        self.assertNotIn("EXECUTABLE_TICK_AGE_RATIO", freshness)
        self.assertIn("MAX_EXECUTABLE_TICK_AGE_MS", freshness)
        self.assertIn("performance.now()", freshness)
        self.assertIn("liveSignalCurrentness(pred)", request)
        self.assertIn("!freshness.fresh", request)
        self.assertIn("pred.derivTickId!==state.symbol+':'+String(pred.derivEpoch)", request)
        self.assertIn("pending.derivTickId!==pending.symbol+':'+String(pending.derivEpoch)", proposal)
        self.assertNotIn("liveSignalFreshness(pending)", proposal)
        self.assertIn("state.lastLiveTickIdentity!==String(pending.derivTickId)", proposal)
        self.assertIn("echoedProposalCorrelation", proposal)
        self.assertIn("if(proposalSpotEpoch===null)", proposal)
        self.assertIn("responseReqId=data?.req_id??data?.echo_req?.req_id", proposal)
        self.assertIn("String(responseReqId)!==String(pending.proposalReqId)", proposal)
        self.assertLess(proposal.index("String(responseReqId)!==String(pending.proposalReqId)"), proposal.index("state.pendingProposal=null"))
        self.assertIn("const proposalMatchesPrediction=proposalSpotEpoch===positiveDerivEpoch(pending.derivEpoch)", proposal)
        mismatch_audit = proposal[
            proposal.index("if(!proposalMatchesPrediction)"):
            proposal.index("const ask=")
        ]
        self.assertIn("return;", mismatch_audit)
        self.assertIn("Nenhuma compra será enviada com horário ou tick diferente da previsão", proposal)

    def test_browser_binds_purchase_to_quote_spot_time_and_keeps_real_purchase_epoch(self):
        buy = source_block(UI, "function handleBuy(data){", "function normalizeSettledContractMeta")
        self.assertIn("positiveDerivEpoch(buy.purchase_time)", buy)
        self.assertNotIn("buy.purchase_time??buy.start_time", buy)
        self.assertIn("positiveDerivEpoch(pendingMeta.proposalSpotEpoch)===predictionEpoch", buy)
        self.assertNotIn("if(!state.activeContractMeta.purchaseMatchesPrediction)", buy)
        self.assertNotIn("purchaseEpoch===predictionEpoch", buy)

    def test_purchase_time_is_actual_receipt_time_and_normal_latency_does_not_pause_automation(self):
        buy = source_block(UI, "function handleBuy(data){", "function normalizeSettledContractMeta")
        self.assertIn("const purchaseEpoch=positiveDerivEpoch(buy.purchase_time)", buy)
        self.assertIn("proposalMatchesPrediction:", buy)
        self.assertIn("if(purchaseEpoch===null)", buy)
        self.assertNotIn("purchaseEpoch!==predictionEpoch", buy)
        self.assertNotIn("purchaseEpoch===predictionEpoch", buy)

    def test_settlement_payload_preserves_prediction_purchase_epoch_and_live_tick_id(self):
        payload = source_block(UI, "function buildDemoTradeOutcomePayload", "async function recordDemoTradeOutcome")
        settlement = source_block(UI, "async function finalizeDemoContractSettlement", "async function handleContract")
        self.assertIn("prediction_epoch:positiveDerivEpoch(meta.predictionEpoch??meta.derivEpoch)", payload)
        self.assertIn("purchase_epoch:positiveDerivEpoch(meta.purchaseEpoch)", payload)
        self.assertIn("deriv_tick_id:meta.derivTickId", payload)
        self.assertIn("tick_source:meta.tickSource", payload)
        self.assertIn("prediction_tick_id:settledMeta.derivTickId", settlement)
        self.assertIn("proposal_matches_prediction:settledMeta.proposalMatchesPrediction===true", settlement)
        self.assertIn("proposal_spot_epoch:positiveDerivEpoch(settledMeta.proposalSpotEpoch)", settlement)
        self.assertIn("settledEpoch!==null?'deriv':'missing_deriv'", settlement)

    def test_backend_rejects_unidentified_browser_ticks_and_persists_live_epoch_and_identity(self):
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        tick_route = source_block(backend, '@app.post("/api/neural/tick")', '@app.post("/api/neural/tick_batch")')
        self.assertIn("payload.deriv_tick_source == 'live_subscription'", tick_route)
        self.assertIn("source_tick_id == expected_tick_id", tick_route)
        self.assertIn("if not live_source_valid:", tick_route)
        self.assertIn("source_forecast.update({", tick_route)
        self.assertIn('"deriv_tick_id": source_tick_id', tick_route)
        self.assertIn('"tick_source": tick_source', tick_route)
        self.assertIn('"timestamp_source": "DERIV_LIVE_TICK"', tick_route)
        self.assertIn("source_audit.update(origin_audit)", tick_route)
        self.assertIn("result[\"timestamp_source\"] = 'DERIV_LIVE_TICK'", tick_route)

    def test_backend_scores_operation_feedback_only_when_result_matches_the_same_saved_forecast_tick(self):
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        trade = source_block(backend, "def record_trade_outcome(", "def _hydrate_ev_evidence")
        route = source_block(backend, '@app.post("/api/neural/trade_result")', '@app.post("/api/neural/audit")')
        self.assertIn("stored_epoch == float(prediction_epoch)", trade)
        self.assertIn('str(stored_tick_id or "") == str(deriv_tick_id)', trade)
        self.assertIn('source_tick_identity_status == "LIVE_TICK_IDENTITY_CONFIRMED"', trade)
        self.assertIn('proposal_epoch_status == "PROPOSAL_SPOT_MATCHES_PREDICTION"', trade)
        self.assertIn('"proposal_spot_epoch": float(proposal_spot_epoch)', trade)
        self.assertIn('"source_tick_identity_status": source_tick_identity_status', trade)
        self.assertIn("payload.prediction_epoch, payload.purchase_epoch, payload.deriv_tick_id, payload.tick_source", route)
        self.assertIn("payload.proposal_spot_epoch", route)


    def test_local_queue_processes_every_tick_and_preserves_but_never_buys_stale_forecasts(self):
        processor = source_block(
            UI,
            "function processPendingNeuralDigits(){",
            "function queueNeuralTick(tick){",
        )
        self.assertIn("while(state.neuralPendingDigits.length)", processor)
        self.assertIn("state.neuralPendingDigits.shift()", processor)
        self.assertIn("const freshness=liveSignalCurrentness(candidatePrediction)", processor)
        self.assertIn("if(freshness.fresh)", processor)
        self.assertIn("DISCARDED_LATE_SIGNAL", processor)
        self.assertNotIn("state.forecastVisualHiddenKeys.add(forecastVisualKey(latestCreatedForecast))", processor)
        self.assertIn("event.forecast.execution_status='DISCARDED_LATE_SIGNAL'", processor)
        self.assertIn("event.forecast.execution_reason=freshness.reason", processor)
        self.assertIn("updateSavedForecastsFromTick(result)", processor)
        saved_view = source_block(UI, "function renderSavedForecasts(items,total,persistence){", "function applyNeuralSnapshot(")
        self.assertIn("executionNote=item.execution_status==='DISCARDED_LATE_SIGNAL'", saved_view)
        self.assertIn("NÃO OPERÁVEL", saved_view)
        fresh_branch = processor[
            processor.index("if(freshness.fresh)"):
            processor.index("}else{", processor.index("if(freshness.fresh)"))
        ]
        self.assertIn("maybeRequestTrade(state.lastPrediction)", fresh_branch)
        stale_branch = processor[
            processor.index("}else{", processor.index("if(freshness.fresh)")):
            processor.index("updateSavedForecastsFromTick(result)")
        ]
        self.assertNotIn("maybeRequestTrade(", stale_branch)

    def test_purchase_and_result_views_expose_the_same_forecast_id_and_both_deriv_times(self):
        buy = source_block(
            UI,
            "function handleBuy(data){",
            "function normalizeSettledContractMeta(",
        )
        results = source_block(
            UI,
            "function renderTradeResults(incoming){",
            "function escapeHtml(s){",
        )
        settlement = source_block(
            UI,
            "async function finalizeDemoContractSettlement(",
            "async function handleContract(",
        )
        forecasts = source_block(
            UI,
            "function renderSavedForecasts(items,total,persistence){",
            "function applyNeuralSnapshot(",
        )
        self.assertIn("pendingMeta.forecastId", buy)
        self.assertIn("forecastIdLabel", buy)
        self.assertIn("purchaseLabel", buy)
        self.assertIn("forecast_id:settledMeta.forecastId||null", settlement)
        self.assertIn("details.forecast_id", results)
        self.assertIn("details.purchase_epoch", results)
        self.assertIn("forecast_id '+forecastId", results)
        self.assertIn("forecast_id '+(forecastId||'—')", forecasts)

    def test_saved_forecasts_mark_legacy_timestamps_as_unverified(self):
        browser = source_block(UI, "function renderSavedForecasts(items,total,persistence){", "function persistBrierPolicy(){")
        backend = (ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("'ORIGEM ANTIGA NÃO VERIFICADA'", browser)
        self.assertIn("const liveSource=item.timestamp_source==='DERIV_LIVE_TICK'", browser)
        self.assertNotIn("item.tick_source||item.audit?.tick_source", browser)
        self.assertIn('"LEGACY_UNVERIFIED"', backend)
        self.assertIn('"DERIV_LIVE_TICK"', backend)

if __name__ == "__main__":
    unittest.main()
