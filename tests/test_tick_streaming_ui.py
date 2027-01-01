import unittest
from pathlib import Path


class TickStreamingUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        start = cls.html.index("function processPendingNeuralDigits(){")
        end = cls.html.index("function queueNeuralTick(tick){", start)
        cls.queue_processor = cls.html[start:end]

    def test_only_one_browser_tab_can_own_the_live_neural_session(self):
        self.assertIn("navigator.locks.request", self.html)
        self.assertIn("LIVE_SESSION_LOCK_NAME", self.html)
        self.assertIn("ifAvailable:true", self.html)
        self.assertIn("acquireFallbackLiveSessionLease()", self.html)
        connect = self.html[
            self.html.index("async function connectSocket(url,mode,isReconnect=false){"):
            self.html.index("async function connectPublic(){")
        ]
        self.assertIn("const ownsLiveSession=await acquireLiveSessionLease()", connect)
        self.assertIn("return false;", connect)
        disconnect = self.html[
            self.html.index("function disconnectNow(){"):
            self.html.index("async function switchSymbol(){")
        ]
        self.assertIn("releaseLiveSessionLease()", disconnect)
        self.assertIn("releaseLiveSessionLease()", self.html[self.html.index("window.addEventListener('beforeunload'"):])
        self.assertIn("Outra aba deste painel já controla a sessão ao vivo", self.html)

    def test_live_queue_processes_every_tick_individually_without_batch_dropping_forecasts(self):
        self.assertNotIn("if(state.neuralPendingDigits.length>1)", self.queue_processor)
        self.assertNotIn("apiPost('/api/neural/tick_batch'", self.queue_processor)
        self.assertIn("apiPostNeuralTickWithRetry(neuralTickPayload)", self.queue_processor)
        self.assertIn("const tick=state.neuralPendingDigits.shift()", self.queue_processor)
        self.assertIn("while(state.neuralPendingDigits.length)", self.queue_processor)
        self.assertIn("state.neuralSeq=seq;", self.queue_processor)
        self.assertIn("updateSavedForecastsFromTick(result)", self.queue_processor)
        self.assertIn("Cada tick ao vivo passa pelo endpoint completo", self.queue_processor)

    def test_each_completed_tick_updates_prediction_and_forecast_history(self):
        self.assertIn("updateSavedForecastsFromTick(result)", self.queue_processor)
        self.assertIn("updatePredictionUI(state.lastPrediction,staleSignalMessage)", self.queue_processor)
        self.assertIn("renderNeuralStats(result)", self.queue_processor)
        self.assertIn("renderNeuralModules(result)", self.queue_processor)

    def test_live_predictions_keep_deriv_cadence_and_show_stale_forecasts_as_non_executable(self):
        self.assertIn("deriv_epoch:derivEpoch", self.queue_processor)
        self.assertIn("deriv_tick_interval_ms:derivTickIntervalMs", self.queue_processor)
        self.assertIn("if(result.cadence_valid!==true)", self.queue_processor)
        self.assertIn("renderNeuralModules(null)", self.queue_processor)
        self.assertIn("state.neuralResult=null", self.queue_processor)
        self.assertIn("tickIdentity,tickSource:'live_subscription'", self.html)
        self.assertIn("tickSource!=='live_subscription'", self.queue_processor)
        self.assertIn("latestCreatedForecast.execution_status='DISCARDED_LATE_SIGNAL'", self.queue_processor)
        self.assertNotIn("state.forecastVisualHiddenKeys.add(forecastVisualKey(latestCreatedForecast))", self.queue_processor)
        render = self.html[self.html.index("function renderSavedForecasts(items,total,persistence){"):self.html.index("function applyNeuralSnapshot(")]
        self.assertIn("executionNote=item.execution_status==='DISCARDED_LATE_SIGNAL'", render)
        self.assertIn("NÃO OPERÁVEL", render)
        self.assertIn("const historyEpoch=Number(times[times.length-1])", self.html)
        self.assertIn("state.lastDerivEpoch=Number.isSafeInteger(historyEpoch)&&historyEpoch>0?historyEpoch:null", self.html)
        self.assertIn("state.lastDerivEpoch=null", self.html)

    def test_execution_keeps_original_tick_identity_without_discarding_on_newer_ticks(self):
        on_tick = self.html[
            self.html.index("function onTick(tick){"):
            self.html.index("function onHistory(data){")
        ]
        freshness = self.html[
            self.html.index("function isValidLiveDerivSignal(signal){"):
            self.html.index("function maybeRequestTrade(pred){")
        ]
        request = self.html[
            self.html.index("async function maybeRequestTradeNow(pred){"):
            self.html.index("async function handleProposal(data){")
        ]
        proposal = self.html[
            self.html.index("async function handleProposal(data){"):
            self.html.index("function handleBuy(data){")
        ]
        self.assertIn("if(intervalMs<=0)return", on_tick)
        self.assertIn("state.lastDerivEpoch=tickEpoch", on_tick)
        self.assertIn("receivedMonotonic", on_tick)
        self.assertIn("signal?.derivTickId===state.symbol+':'+String(sourceEpoch)", freshness)
        self.assertIn("Number.isFinite(intervalMs)&&intervalMs>0", freshness)
        self.assertIn("MAX_EXECUTABLE_TICK_AGE_MS", freshness)
        self.assertNotIn("EXECUTABLE_TICK_AGE_RATIO", freshness)
        self.assertNotIn("state.lastDerivEpoch", freshness)
        self.assertIn("!isValidLiveDerivSignal(pred)", request)
        self.assertIn("state.tradedForecastIds.has(forecastId)", request)
        self.assertIn("pending.derivTickId!==pending.symbol+':'+String(pending.derivEpoch)", proposal)
        self.assertNotIn("state.lastDerivEpoch!==pending.derivEpoch", proposal)
        self.assertIn("responseReqId=data?.req_id??data?.echo_req?.req_id", proposal)
        self.assertIn("String(responseReqId)!==String(pending.proposalReqId)", proposal)
        self.assertLess(proposal.index("String(responseReqId)!==String(pending.proposalReqId)"), proposal.index("state.pendingProposal=null"))
        self.assertIn("positiveDerivEpoch(p.spot_time)", proposal)
        self.assertNotIn("state.tickCount!==pending.marketTickCount", proposal)
        self.assertIn("if(proposalSpotEpoch===null)", proposal)
        self.assertIn("const proposalMatchesPrediction=proposalSpotEpoch===positiveDerivEpoch(pending.derivEpoch)", proposal)
        mismatch_audit = proposal[
            proposal.index("if(!proposalMatchesPrediction)"):
            proposal.index("const ask=")
        ]
        self.assertIn("return;", mismatch_audit)
        self.assertIn("Nenhuma compra será enviada com horário ou tick diferente da previsão", proposal)

    def test_buy_and_settlement_logs_use_deriv_timestamps_and_contract_idempotency(self):
        buy = self.html[
            self.html.index("function handleBuy(data){"):
            self.html.index("function normalizeSettledContractMeta(")
        ]
        outcome = self.html[
            self.html.index("function buildDemoTradeOutcomePayload("):
            self.html.index("async function recordDemoTradeOutcome(")
        ]
        settlement = self.html[
            self.html.index("async function finalizeDemoContractSettlement("):
            self.html.index("async function handleContract(")
        ]
        handle_contract = self.html[
            self.html.index("async function handleContract("):
            self.html.index("function pauseBot(")
        ]
        self.assertIn("state.openedContractIds.has(contractId)", buy)
        self.assertIn("positiveDerivEpoch(buy.purchase_time)", buy)
        self.assertNotIn("buy.purchase_time??buy.start_time", buy)
        self.assertIn("proposalMatchesPrediction:", buy)
        self.assertIn("positiveDerivEpoch(pendingMeta.proposalSpotEpoch)===predictionEpoch", buy)
        self.assertNotIn("purchaseEpoch===predictionEpoch", buy)
        self.assertNotIn("purchaseEpoch!==predictionEpoch", buy)
        self.assertIn("positiveDerivEpoch(buy.purchase_time)", buy)
        self.assertIn("'local-buy:'+contractId", buy)
        self.assertIn("at:displayEpoch", settlement)
        self.assertIn("settled_epoch:settledEpoch", settlement)
        self.assertIn("tickToPurchaseRaw!==null&&tickToPurchaseRaw!==undefined", settlement)
        self.assertIn("contract?.exit_spot_time", settlement)
        self.assertIn("timestamp_source:settledEpoch!==null?'deriv':'missing_deriv'", settlement)
        self.assertIn("const displayEpoch=settledEpoch;", settlement)
        self.assertIn("const timestampNote=at>0?' · encerramento Deriv':' · aguardando exit_spot_time da Deriv'", self.html)
        self.assertIn("purchaseToSettlementMs=purchaseEpoch!==null&&settledEpoch!==null", settlement)
        self.assertIn("source.entryEpoch", self.html)
        self.assertIn("purchaseToSettlementRaw", self.html)
        self.assertIn("entry_epoch:positiveDerivEpoch(meta.entryEpoch)", outcome)
        self.assertIn("settled_epoch:positiveDerivEpoch(meta.settledEpoch)", outcome)
        self.assertIn("finalizeDemoContractSettlement(contractId,profit,c)", handle_contract)
        retry = self.html[
            self.html.index("async function retryBlockedTradeResults(){"):
            self.html.index("loadTradeResultOutbox();")
        ]
        self.assertIn("...(pending.meta||{})", retry)
        self.assertIn("pending.contractTiming||{}", retry)
        self.assertIn("state.activeContractMeta={...(state.activeContractMeta||{}),...settledMeta}", handle_contract)
        self.assertIn("contractTiming:{", handle_contract)

    def test_uncertain_buy_is_persisted_and_blocks_duplicate_entries_until_statement_reconciliation(self):
        persistence = self.html[
            self.html.index("async function persistMartingaleState(){"):
            self.html.index("async function loadMartingaleState(")
        ]
        restore = self.html[
            self.html.index("async function loadMartingaleState("):
            self.html.index("function isApiTrue(")
        ]
        gate = self.html[
            self.html.index("async function maybeRequestTradeNow(pred){"):
            self.html.index("async function handleProposal(data){")
        ]
        proposal = self.html[
            self.html.index("async function handleProposal(data){"):
            self.html.index("function handleBuy(data){")
        ]
        handle_buy = self.html[
            self.html.index("function handleBuy(data){"):
            self.html.index("function normalizeSettledContractMeta(")
        ]
        statement = self.html[
            self.html.index("function reconcilePendingBuyStatement("):
            self.html.index("function maybeResumeAutoAfterNeuralSync(")
        ]
        self.assertIn("pendingBuyMeta:state.pendingBuyMeta", persistence)
        self.assertIn("saved.pendingBuyMeta", restore)
        self.assertIn("uncertain:true", restore)
        self.assertIn("legacyCreatedAt=Number(restoredPending.createdAt)", restore)
        self.assertIn("restoredPending.buySentAtEpoch=Math.floor(legacyCreatedAt/1000)", restore)
        self.assertIn("restoredPending.buyReqId=nextId()", restore)
        self.assertIn("restoredPending.accountId=String(restoredPending.accountId||accountId||'')", restore)
        self.assertIn("state.pendingBuyMeta)return reportTradeBlock", gate)
        self.assertIn("buyReqId", proposal)
        self.assertIn("data?.req_id??data?.echo_req?.req_id", handle_buy)
        self.assertIn("buySentAtEpoch", proposal)
        durable_save = proposal.index("const buyStatePersisted=await persistMartingaleState();")
        buy_send = proposal.index("send({buy:p.id,price:ask,passthrough:pending.tradeCorrelation,req_id:buyReqId})")
        self.assertLess(durable_save, buy_send)
        self.assertIn("if(!buyStatePersisted)", proposal[durable_save:buy_send])
        self.assertNotIn("state.tickCount!==pending.marketTickCount", proposal[durable_save:buy_send])
        self.assertIn("if(!state.auto||state.paused||state.mode!=='demo')", proposal[durable_save:buy_send])
        self.assertNotIn("state.neuralBlocked", proposal)
        self.assertIn("action_type:\"buy\"", statement)
        self.assertIn("statement:1", statement)
        self.assertIn("if(!data.statement||!Array.isArray(data.statement.transactions))", statement)
        self.assertIn("Extrato incompleto", statement)
        self.assertIn("sameApp(tx)", statement)
        self.assertIn("sameAmount(tx)", statement)
        self.assertIn("appIdMatchesOrUnknown(tx)", statement)
        self.assertIn("amountMatchesOrUnknown(tx)", statement)
        self.assertIn("shortcode.includes(expectedSymbol)", statement)
        self.assertIn("shortcode.includes(expectedDirection)", statement)
        self.assertIn("const predictionEpoch=positiveDerivEpoch(pending.derivEpoch)", statement)
        self.assertIn("const sourceWindowMs=Number(pending.derivTickIntervalMs)", statement)
        self.assertIn("deltaMs!==null&&deltaMs>=0&&Number.isFinite(sourceWindowMs)", statement)
        self.assertIn("sourceWindowMs>0&&deltaMs<sourceWindowMs", statement)
        self.assertIn("derivTickIntervalMs:pred.derivTickIntervalMs", gate)
        self.assertIn("state.pendingBuyMeta={...pending", proposal)
        self.assertIn("matchesSourceTick(tx)", statement)
        self.assertIn("nearRequestTime(tx)", statement)
        self.assertIn("date_from:Math.max(0,Math.floor(sourceEpoch)-10)", statement)
        self.assertIn("at<=predictionEpoch+90", statement)
        self.assertIn("strictMatches.length===1", statement)
        self.assertIn("handleBuy({", statement)
        self.assertIn("strictMatches.length>1||buyRows.length>0", statement)
        self.assertIn("reconciliationAttempts", statement)
        self.assertIn("pending.statementReqId=null", statement)
        buy = self.html[
            self.html.index("function handleBuy(data){"):
            self.html.index("function normalizeSettledContractMeta(")
        ]
        self.assertIn("proposalMatchesPrediction:positiveDerivEpoch(pendingMeta.proposalSpotEpoch)!==null", buy)
        self.assertIn("if(purchaseEpoch===null)", buy)
        purchase_time_missing_start = buy.index("if(purchaseEpoch===null)")
        purchase_time_missing_end = buy.index("subscribeActiveContract();", purchase_time_missing_start)
        purchase_time_missing = buy[purchase_time_missing_start:purchase_time_missing_end]
        self.assertNotIn("pauseBot(reason)", purchase_time_missing)
        self.assertIn("sem purchase_time", purchase_time_missing)
        self.assertIn("sem pausar novas previsões", purchase_time_missing)
        self.assertIn("else if(!state.activeContractMeta.proposalMatchesPrediction)", purchase_time_missing)
        self.assertIn("a automação permanece ativa", purchase_time_missing)
        self.assertNotIn("pauseBot(reason)", purchase_time_missing[purchase_time_missing.index("else if(!state.activeContractMeta.proposalMatchesPrediction)"):])
        self.assertNotIn("tickToPurchaseMs>=DERIV_TICK_INTERVAL_MS", self.html)

    def test_unrelated_deriv_errors_cannot_clear_pending_buy_and_reconnect_reconciles_it(self):
        on_message = self.html[
            self.html.index("ws.onmessage=(event)=>{"):
            self.html.index("ws.onerror=()=>{")
        ]
        on_close = self.html[
            self.html.index("ws.onclose=()=>{"):
            self.html.index("async function connectPublic(")
        ]
        on_open = self.html[
            self.html.index("ws.onopen=()=>{"):
            self.html.index("ws.onmessage=(event)=>{")
        ]
        switch = self.html[
            self.html.index("async function switchSymbol(){"):
            self.html.index("$('connectMarket').addEventListener")
        ]
        self.assertIn("matchesBuyError", on_message)
        handle_buy = self.html[
            self.html.index("function handleBuy(data){"):
            self.html.index("function normalizeSettledContractMeta(")
        ]
        self.assertIn("String(responseReqId)!==String(pendingBuy.buyReqId)", handle_buy)
        self.assertIn("pendingBuy.uncertain=true", handle_buy)
        self.assertIn("setTimeout(()=>reconcilePendingBuyStatement(),500)", handle_buy)
        self.assertIn("String(errorReqId)===String(state.pendingBuyMeta.buyReqId)", on_message)
        self.assertIn("matchesStatementError", on_message)
        self.assertIn("state.pendingBuyMeta.uncertain=true", on_close)
        self.assertIn("reconcilePendingBuyStatement(ws)", on_open)
        self.assertIn("data.msg_type==='statement'", on_message)
        self.assertIn("String(data.req_id??data.echo_req?.req_id)", on_message)
        self.assertIn("handleProposal(data).catch(error=>", on_message)
        proposal_wrapper = self.html[
            self.html.index("async function handleProposal(data){"):
            self.html.index("async function handleProposalResponse(data){")
        ]
        proposal_response = self.html[
            self.html.index("async function handleProposalResponse(data){"):
            self.html.index("function handleBuy(data){")
        ]
        self.assertIn("responseMatchesCurrentProposal", proposal_wrapper)
        self.assertIn("if(responseMatchesCurrentProposal", proposal_wrapper)
        self.assertIn("responseReqId=data?.req_id??data?.echo_req?.req_id", proposal_response)
        self.assertIn("String(responseReqId)!==String(pending.proposalReqId)", proposal_response)
        self.assertIn("data.msg_type==='proposal'", on_message)
        self.assertIn("data.msg_type==='buy'", on_message)
        self.assertIn("data.msg_type==='buy'){handleBuy(data);return;", on_message)
        self.assertIn("state.pendingBuyMeta", switch)
        connect_demo = self.html[
            self.html.index("async function connectDemo(){"):
        ]
        self.assertIn("allowSameAccountRecovery", connect_demo)
        self.assertIn("pendingAccountId===String(accountId)", connect_demo)
        self.assertIn("accountId:String(state.demoAuth?.accountId||state.demoAccountId||'')", self.html)
        auto_resume = self.html[
            self.html.index("function maybeResumeAutoAfterNeuralSync(){"):
            self.html.index("function beginNeuralRecovery(")
        ]
        self.assertIn("state.pendingBuyMeta||state.activeContract", auto_resume)

    def test_worker_reconciliation_preserves_neural_sequence_and_replays_event_history(self):
        self.assertIn("if(state.cloudRunner){", self.html)
        self.assertIn("state.neuralSeq=Math.max(", self.html)
        self.assertIn("applyRunnerEventJournal(session.events,payload.runner_id,payload.event_seq)", self.html)
        self.assertIn("state.lastRunnerEventSeq=0;", self.html)
        self.assertIn("state.log=[];", self.html)
        self.assertNotIn("albertEinsteinRunnerEventSeq:", self.html)
        self.assertIn("applyNeuralSnapshot(payload.neural_sync)", self.html)
        self.assertIn("setInterval(()=>pollServerRunner(false),4000)", self.html)

    def test_received_tick_audit_uses_identity_until_neural_sequence_is_known(self):
        audit = self.html[self.html.index("function updateLocalTickAudit("):self.html.index("function tradeResultsStorageKey(")]
        self.assertIn("const seq=Number(signal.seq);", audit)
        self.assertIn("const seqLabel=Number.isSafeInteger(seq)&&seq>0?'#'+seq:identity;", audit)
        self.assertNotIn("signal.seq||state.neuralSeq", audit)
        self.assertIn("updateLocalTickAudit(candidatePrediction,'PREVISÃO PRONTA'", self.queue_processor)

    def test_terminal_contract_result_is_visible_before_local_protection_and_confirmed_totals_exclude_pending(self):
        handle = self.html[self.html.index("async function handleContract(c){"):self.html.index("function renderAutomationStatus(")]
        provisional = handle.index("protection_status:'PENDING_LOCAL_SAVE'")
        durable_write = handle.index("await recordDemoTradeOutcome(settledMeta,contractId,profit)")
        self.assertLess(provisional, durable_write)
        self.assertIn("renderTradeResults([...state.tradeResults", handle[:durable_write])
        self.assertIn("at:immediateSettledEpoch", handle[:durable_write])
        finalizer = self.html[self.html.index("async function finalizeDemoContractSettlement("):self.html.index("async function handleContract(")]
        self.assertIn("protection_status:'CONFIRMED'", finalizer)
        results = self.html[self.html.index("function renderTradeResults(incoming){"):self.html.index("function escapeHtml(")]
        self.assertIn("const confirmedRows=state.tradeResults.filter", results)
        self.assertIn("PENDING_LOCAL_SAVE", results)
        self.assertIn("Resultado recebido da Deriv", results)


    def test_neural_fetch_retries_the_same_tick_and_only_accepts_an_exact_server_replay(self):
        retry = self.html[
            self.html.index("function isRetryableNeuralTransportError("):
            self.html.index("async function loadDemoAccounts(")
        ]
        processor = self.queue_processor
        self.assertIn("apiPost('/api/neural/tick',payload)", retry)
        self.assertIn("await new Promise(resolve=>setTimeout(resolve,delays[attempt]))", retry)
        self.assertIn("function isExactNeuralTickReplay(result,payload)", retry)
        self.assertIn("const forecastMatches=!forecast||Boolean(forecast.forecast_id", retry)
        for field in ("client_id", "symbol", "seq", "digit", "deriv_epoch", "deriv_tick_id", "deriv_tick_source"):
            self.assertIn("identity." + field, retry)
        self.assertIn("apiPostNeuralTickWithRetry(neuralTickPayload)", processor)
        self.assertIn("isExactNeuralTickReplay(result,neuralTickPayload)", processor)
        self.assertIn("result={...result,duplicate:false,transport_replay:true}", processor)
        self.assertIn("Resposta duplicada sem identidade idempotente correspondente", processor)

    def test_contract_stream_errors_trigger_retry_and_portfolio_reconciliation(self):
        helpers = self.html[
            self.html.index("function resetContractSubscriptionRetry("):
            self.html.index("function send(obj){")
        ]
        message_start = self.html.index("ws.onmessage=(event)=>{")
        message_end = self.html.index("\n    };\n    ws.onerror=()=>{", message_start)
        on_message = self.html[message_start:message_end]
        portfolio = on_message[
            on_message.index("if(data.msg_type==='portfolio')"):
            on_message.index("if(data.msg_type==='statement'")
        ]
        contract_updates = on_message[
            on_message.index("if(data.msg_type==='proposal_open_contract'"):
        ]
        self.assertIn("scheduleContractSubscriptionRetry(retryDelay||5000)", on_message)
        self.assertIn("scheduleContractReconciliation(retryDelay||2000)", on_message)
        self.assertIn("Math.min(60000,3000*Math.pow(2", helpers)
        self.assertIn("subscribe:1", helpers)
        self.assertIn("send({portfolio:1,req_id:requestId})", helpers)
        self.assertIn("requestContractStatusSnapshot(contractId)", portfolio)
        self.assertIn("data.portfolio?.contracts", portfolio)
        status_snapshot = helpers[
            helpers.index("function requestContractStatusSnapshot("):
            helpers.index("function subscribeActiveContract(")
        ]
        self.assertIn("contract_id:Number(id)", status_snapshot)
        self.assertNotIn("subscribe:1", status_snapshot)
        self.assertIn("contractStatusReqId", contract_updates)
        self.assertIn("const subscriptionConfirmed=Boolean(data.subscription?.id)", contract_updates)
        self.assertIn("if(subscriptionConfirmed){", contract_updates)
        self.assertIn("String(responseReqId)===String(state.contractSubscribeReqId)", contract_updates)
        self.assertIn("isStatusSnapshotResponse", contract_updates)
        self.assertIn("String(data.proposal_open_contract.contract_id||'')", contract_updates)
        self.assertNotIn("String(data.proposal_open_contract.contract_id||state.activeContract", contract_updates)
        self.assertIn("scheduleContractReconciliation(isStatusSnapshotResponse||data.subscription?.id?15000:3000)", contract_updates)
        settlement_review = self.html[
            self.html.index("async function handleContract(c){"):
            self.html.index("function renderAutomationStatus(")
        ]
        self.assertIn("settlementReviewPending:true", settlement_review)
        self.assertIn("LIQUIDAÇÃO EM REVISÃO", settlement_review)
        trade_gate = self.html[
            self.html.index("async function maybeRequestTradeNow(pred){"):
            self.html.index("async function handleProposal(data){")
        ]
        self.assertIn("settlement-status-review", trade_gate)
        self.assertIn("a Deriv já informou o encerramento do contrato", trade_gate)
        self.assertIn("DEMO PROTEGIDA · a Deriv informou encerramento", self.html)
        self.assertIn("contractReconcileTimer", self.html[self.html.index("function clearConnectionTimers"):self.html.index("async function requestScreenWakeLock")])

    def test_contract_lifecycle_uses_proposal_buy_and_independent_portfolio_verified_stream(self):
        proposal = self.html[
            self.html.index("async function handleProposal(data){"):
            self.html.index("function handleBuy(data){")
        ]
        buy_send = proposal[proposal.index("const buyReqId=nextId();"):]
        self.assertIn("send({buy:p.id,price:ask,passthrough:pending.tradeCorrelation,req_id:buyReqId})", buy_send)
        self.assertNotIn("subscribe:1", buy_send)

        buy = self.html[
            self.html.index("function handleBuy(data){"):
            self.html.index("function normalizeSettledContractMeta(")
        ]
        self.assertNotIn("data?.subscription?.id", buy)
        self.assertIn("state.contractSubscriptionId=null", buy)
        self.assertIn("subscribeActiveContract()", buy)

        subscription = self.html[
            self.html.index("function subscribeActiveContract(){"):
            self.html.index("function send(obj){")
        ]
        self.assertIn("send({proposal_open_contract:1,contract_id:Number(contractId),subscribe:1,req_id:requestId})", subscription)
        self.assertIn("state.contractSubscribeReqId", subscription)

        socket = self.html[
            self.html.index("function connectSocket(url,mode,isReconnect=false){"):
            self.html.index("async function connectPublic(")
        ]
        on_open = socket[socket.index("ws.onopen=()=>{"):socket.index("ws.onmessage=(event)=>{")]
        self.assertIn("requestActiveContractReconciliation()", on_open)
        self.assertNotIn("subscribeActiveContract()", on_open)

        message_start = socket.index("ws.onmessage=(event)=>{")
        portfolio_start = socket.index("if(data.msg_type==='portfolio')", message_start)
        statement_start = socket.index("if(data.msg_type==='statement'", portfolio_start)
        portfolio = socket[portfolio_start:statement_start]
        self.assertIn("portfolioReviewPending:true", portfolio)
        self.assertIn("portfolioReviewStatus:'NOT_IN_PORTFOLIO'", portfolio)
        self.assertIn("requestContractStatusSnapshot(contractId,{allowSubscriptionRetry:false})", portfolio)
        self.assertIn("portfolioReviewPending:false", portfolio)
        self.assertIn("LIQUIDAÇÃO EM REVISÃO", portfolio)

        contract_updates = socket[socket.index("if(data.msg_type==='proposal_open_contract'", statement_start):]
        self.assertIn("const subscriptionConfirmed=Boolean(data.subscription?.id)", contract_updates)
        self.assertIn("String(responseReqId)===String(state.contractSubscribeReqId)", contract_updates)
        self.assertIn("state.contractSubscriptionId=data.subscription.id", contract_updates)

        gate = self.html[
            self.html.index("async function maybeRequestTradeNow(pred){"):
            self.html.index("async function handleProposal(data){")
        ]
        self.assertIn("portfolioReviewPending", gate)
        self.assertIn("portfolio-status-review", gate)
        finalizer = self.html[
            self.html.index("async function finalizeDemoContractSettlement("):
            self.html.index("async function handleContract(c){")
        ]
        self.assertIn("send({forget:state.contractSubscriptionId", finalizer)
        self.assertIn("state.contractSubscriptionId=null", finalizer)
        self.assertIn("portfolioReviewPending", self.html[
            self.html.index("function renderAutomationStatus("):
            self.html.index("function pauseBot(")
        ])

    def test_original_tick_quote_is_discarded_if_successor_tick_arrives_before_buy(self):
        freshness = self.html[
            self.html.index("function liveSignalFreshness("):
            self.html.index("function liveSignalCurrentness(")
        ]
        proposal = self.html[
            self.html.index("async function handleProposal(data){"):
            self.html.index("function handleBuy(data){")
        ]
        self.assertNotIn("state.lastLiveTickIdentity", freshness)
        self.assertIn("MAX_EXECUTABLE_TICK_AGE_MS", freshness)
        self.assertNotIn("EXECUTABLE_TICK_AGE_RATIO", freshness)
        self.assertIn("responseReqId===undefined", proposal)
        self.assertIn("String(responseReqId)!==String(pending.proposalReqId)", proposal)
        self.assertIn("proposalSpotEpoch===positiveDerivEpoch(pending.derivEpoch)", proposal)
        self.assertIn("state.lastLiveTickIdentity!==String(pending.derivTickId)", proposal)
        self.assertLess(
            proposal.index("state.lastLiveTickIdentity!==String(pending.derivTickId)"),
            proposal.index("send({buy:p.id"),
        )
        self.assertIn("echoedProposalCorrelation", proposal)
        self.assertIn("proposalId:p.id", proposal)
        self.assertIn("send({buy:p.id,price:ask,passthrough:pending.tradeCorrelation,req_id:buyReqId})", proposal)
        self.assertIn("if(!state.auto||state.paused||state.mode!=='demo')", proposal)

    def test_deriv_expired_and_sold_flags_finalize_only_with_numeric_pl(self):
        terminal = self.html[
            self.html.index("function isContractSettled(contract){"):
            self.html.index("function finiteDerivMoney(value){")
        ]
        self.assertIn("isApiTrue(contract?.is_expired)", terminal)
        self.assertIn("isApiTrue(contract?.is_sold)", terminal)
        handler = self.html[
            self.html.index("async function handleContract(c){"):
            self.html.index("function renderAutomationStatus(")
        ]
        self.assertIn("if(profit===null)", handler)
        self.assertIn("settlementReviewPending:true", handler)
        self.assertIn("if(String(c.status||'').trim().toLowerCase()==='sold'||isApiTrue(c.is_sold))", handler)
        self.assertIn("if(profit===null)", handler)
        self.assertIn("if(!protectedLocally)", handler)
        self.assertLess(
            handler.index("if(profit===null)"),
            handler.index("await recordDemoTradeOutcome(settledMeta,contractId,profit)")
        )
        self.assertIn("await finalizeDemoContractSettlement(contractId,profit,c)", handler)

    def test_restored_contract_review_is_visible_during_socket_startup(self):
        socket = self.html[
            self.html.index("function connectSocket(url,mode,isReconnect=false){"):
            self.html.index("async function connectPublic(")
        ]
        self.assertIn("DEMO PROTEGIDA · contrato restaurado aguardando conferência da carteira da Deriv.", socket)
        self.assertIn("DEMO PROTEGIDA · liquidação anterior aguardando confirmação financeira da Deriv.", socket)
        self.assertIn("requestActiveContractReconciliation()", socket)
        automation = self.html[
            self.html.index("function renderAutomationStatus("):
            self.html.index("function pauseBot(")
        ]
        self.assertIn("portfolioReviewPending", automation)
        self.assertIn("DEMO PROTEGIDA · contrato restaurado aguardando confirmação na carteira da Deriv.", automation)

    def test_pending_tick_backlog_is_visible_without_dropping_ticks(self):
        self.assertIn("fila pendente: '+queueDepth", self.queue_processor)
        self.assertIn("while(state.neuralPendingDigits.length)", self.queue_processor)
        self.assertIn("state.neuralPendingDigits.shift()", self.queue_processor)



    def test_forecast_log_clear_is_visual_only_and_live_rows_reappear(self):
        clear = self.html[
            self.html.index("function clearForecastLogsVisually(){"):
            self.html.index("function updateSavedForecastsFromTick(result){")
        ]
        render_start = self.html.index("function renderSavedForecasts(items,total,persistence){")
        render_end = self.html.index("function applyNeuralSnapshot(", render_start)
        render = self.html[render_start:render_end]
        self.assertIn('id="clearForecastLogs"', self.html)
        self.assertIn("clearForecastLogs').addEventListener", self.html)
        self.assertIn("state.savedForecasts", clear)
        self.assertIn("state.forecastVisualHiddenKeys.add(forecastVisualKey(item))", clear)
        self.assertIn("renderSavedForecasts(state.savedForecasts,state.forecastTotal,state.persistenceStatus)", clear)
        self.assertNotIn("state.savedForecasts=[]", clear)
        self.assertNotIn("localStorage.removeItem", clear)
        self.assertIn("forecastVisualHiddenKeys.has(forecastVisualKey(item))", render)
        self.assertIn("function forecastVisualKey(item)", self.html)
        self.assertIn("item?.forecast_id", self.html)
        self.assertNotIn("forecastVisualClearThroughSeq", self.html)
        self.assertIn("state.savedForecasts.unshift(liveForecast)", self.html)
        self.assertIn("message.deriv_epoch", self.html)

    def test_visual_clear_uses_forecast_identity_not_resettable_tick_sequence(self):
        clear = self.html[
            self.html.index("function clearForecastLogsVisually(){"):
            self.html.index("function updateSavedForecastsFromTick(result){")
        ]
        key = self.html[
            self.html.index("function forecastVisualKey(item){"):
            self.html.index("function renderSavedForecasts(items,total,persistence){")
        ]
        self.assertIn("forecastVisualHiddenKeys:new Set()", self.html)
        self.assertIn("state.forecastVisualHiddenKeys=new Set()", self.html)
        self.assertIn("forecastId", key)
        self.assertIn("return `id:${forecastId}`", key)
        self.assertNotIn("state.neuralSeq", clear)
        self.assertNotIn("forecastVisualClearThroughSeq", self.html)


    def test_forecasts_and_operation_results_use_deriv_source_epochs(self):
        self.assertIn("function forecastSourceEpoch(item)", self.html)
        self.assertIn("item?.deriv_epoch", self.html)
        self.assertIn("formatSaoPauloDateTime(forecastSourceEpoch(item))", self.html)
        self.assertIn("const when=at>0?formatSaoPauloDateTime(at):'Horário oficial de encerramento ausente';", self.html)
        self.assertIn("const timestampNote=at>0?' · encerramento Deriv':' · aguardando exit_spot_time da Deriv'", self.html)
        self.assertNotIn("details.settled_epoch||item.at", self.html)
        self.assertIn("state.log.sort((a,b)=>Number(b.at||0)-Number(a.at||0))", self.html)
        self.assertIn("timeZone:'America/Sao_Paulo'", self.html)

    def test_live_and_historical_views_render_real_per_forecast_telemetry(self):
        self.assertIn("function telemetryValue(value)", self.html)
        self.assertIn("function telemetrySummary(timing)", self.html)
        self.assertIn("worker→servidor", self.html)
        self.assertIn("function applyRunnerTelemetryHistory(rows)", self.html)
        self.assertIn("session.tick_telemetry_history", self.html)
        self.assertIn('class="forecast-telemetry"', self.html)
        self.assertIn('class="log-telemetry"', self.html)


    def test_local_pending_proposal_is_replaced_only_by_a_newer_real_tick(self):
        self.assertIn("const previousProposal=state.pendingProposal", self.html)
        self.assertIn("incomingSeq>previousSeq", self.html)
        self.assertIn("Number(state.lastDerivEpoch)===Number(pred?.derivEpoch)", self.html)
        self.assertIn("state.lastLiveTickIdentity===String(pred?.derivTickId||'')", self.html)
        self.assertIn("'PROPOSTA SUBSTITUÍDA'", self.html)
        self.assertIn("releaseDerivTradeReservation()", self.html)
        self.assertIn("String(responseReqId)!==String(pending.proposalReqId)", self.html)
        self.assertIn("if(data.msg_type==='proposal'){", self.html)
        self.assertIn("handleProposal(data).catch", self.html)
        self.assertIn("responseMatchesCurrentProposal", self.html)
        self.assertIn("if(responseMatchesCurrentProposal", self.html)

    def test_tick_latency_diagnostics_expose_each_execution_stage(self):
        self.assertIn("websocket_dispatch_wait_ms", self.html)
        self.assertIn("processor_queue_wait_ms", self.html)
        self.assertIn("prediction_to_trade_start_ms", self.html)
        self.assertIn("buy_send_lock_wait_ms", self.html)
        self.assertIn("contract_idle_wait_ms", self.html)
        self.assertIn("proposal_request_ms", self.html)
        self.assertIn("proposal_response_to_buy_send_ms", self.html)
        self.assertIn("tick_received_to_buy_send_ms", self.html)
        self.assertIn("prediction_ready_to_buy_send_ms", self.html)
        self.assertIn("buy_request_ms", self.html)
        self.assertIn("contract_subscribe_request_ms", self.html)
        self.assertIn("contract_open_duration_ms", self.html)

    def test_neural_prediction_queue_does_not_wait_for_the_proposal_and_buy_pipeline(self):
        self.assertIn("void maybeRequestTrade(state.lastPrediction)", self.queue_processor)
        self.assertNotIn("await maybeRequestTrade(state.lastPrediction)", self.queue_processor)
        self.assertIn("state.tradePipelinePromise", self.html)
        self.assertIn("tradePipelinePromise=task.catch", self.html)

    def test_forecast_latency_is_compared_with_the_actual_live_tick_interval(self):
        self.assertIn("const cadenceWindowMs=Number(derivTickIntervalMs)", self.queue_processor)
        self.assertIn("const forecastReadyLagMs=tickReceivedMonotonic!==null", self.queue_processor)
        self.assertIn("forecast_ready_lag_ms:forecastReadyLagMs", self.queue_processor)
        self.assertIn("forecastReadyLagMs<cadenceWindowMs", self.queue_processor)
        self.assertIn("ATRASO SOBRE O INTERVALO", self.queue_processor)
        self.assertIn("deriv_tick_interval_ms:derivTickIntervalMs", self.queue_processor)

    def test_operation_feed_can_freeze_visually_without_pausing_trading(self):
        self.assertIn('id="toggleOperationFeedPause"', self.html)
        self.assertIn('id="operationFeedStatus"', self.html)
        render = self.html[
            self.html.index("function renderPurchaseLog(){"):
            self.html.index("function addPurchaseLog(", self.html.index("function renderPurchaseLog(){"))
        ]
        add_log = self.html[
            self.html.index("function addPurchaseLog("):
            self.html.index("function updateLocalTickAudit(", self.html.index("function addPurchaseLog("))
        ]
        results = self.html[
            self.html.index("function renderTradeResults(incoming){"):
            self.html.index("function escapeHtml(", self.html.index("function renderTradeResults(incoming){"))
        ]
        pause = self.html[
            self.html.index("function setOperationFeedPaused("):
            self.html.index("function setOperationHistoryTab(", self.html.index("function setOperationFeedPaused("))
        ]
        self.assertIn("if(state.operationFeedPaused)return", render)
        self.assertIn("state.operationFeedPending=Number(state.operationFeedPending||0)+1", add_log)
        self.assertIn("state.tradeResults=Array.from(merged.values())", results)
        self.assertIn("if(state.operationFeedPaused)", results)
        self.assertIn("localStorage.setItem(tradeResultsStorageKey()", results)
        self.assertIn("state.operationFeedPaused=next", pause)
        self.assertIn("renderPurchaseLog()", pause)
        self.assertIn("renderTradeResults([])", pause)
        self.assertNotIn("pauseBot(", pause)
        self.assertNotIn("state.paused=", pause)
        self.assertIn("CONGELAR TELA", self.html)
        self.assertIn("RETOMAR ATUALIZAÇÃO AO VIVO", self.html)
        self.assertIn("BOT CONTINUA ATIVO", self.html)
        self.assertIn("result-card-details", self.html) if "result-card-details" in self.html else self.assertIn("Ver detalhes técnicos, horários e auditoria", self.html)



if __name__ == "__main__":
    unittest.main()
