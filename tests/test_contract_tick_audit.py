import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UI = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def source_block(start, end):
    first = UI.index(start)
    last = UI.index(end, first)
    return UI[first:last]


class OneTickContractAuditIntegrationTests(unittest.TestCase):
    def test_observed_tick_capture_covers_pending_proposal_buy_and_open_contract(self):
        on_tick = source_block("function onTick(tick){", "function onHistory(data){")
        self.assertIn("recordContractTickObservation", on_tick)
        self.assertIn("[state.pendingProposal,state.pendingBuyMeta,state.activeContractMeta]", on_tick)
        self.assertIn("previousIdentity:previousLiveTick?.identity??null", on_tick)
        self.assertIn("meta.observedContractTicks=observed", UI)
        self.assertIn("meta.contractTickObservationStatus", UI)
        self.assertIn("if(contractAuditNeedsPersistence)persistMartingaleState();", on_tick)

    def test_one_tick_audit_uses_actual_entry_exit_and_deriv_tick_stream_fields(self):
        audit = source_block("function buildContractTickAudit(meta,contract){", "function normalizeSettledContractMeta(")
        for field in (
            "contract?.entry_spot_time",
            "contract?.exit_spot_time",
            "contract?.tick_count",
            "contract?.is_expired",
            "contract?.is_sold",
            "contract?.status",
            "contract?.tick_stream",
            "contract?.audit_details?.all_ticks",
            "observed_expiry_candidate_epoch",
            "api_tick_stream_matches_requested_duration",
        ):
            self.assertIn(field, audit)
        self.assertIn("sequence_valid===true", audit)
        self.assertIn("const apiMarketTicks=apiTicks.filter(row=>row.tick!==null)", audit)
        self.assertIn("const apiStreamMatchCount=spotMatchCount(apiStreamTicks)", audit)
        self.assertIn("const apiAuditMatchCount=spotMatchCount(apiAuditTicks)", audit)
        self.assertIn("const apiTicks=useTickStream?apiStreamTicks:useAuditTicks?apiAuditTicks:apiStreamTicks", audit)
        self.assertIn("contract_tick_audit:contractTickAudit", UI)

    def test_incomplete_local_tick_sequence_never_gets_a_projected_expiry_target(self):
        audit = source_block("function buildContractTickAudit(meta,contract){", "function normalizeSettledContractMeta(")
        self.assertIn("const observedExpiryCandidateEpoch=observedSequenceComplete", audit)
        self.assertIn("?expiryObservedTick.epoch:null", audit)
        self.assertIn("const expectedSettlementEpoch=positiveDerivEpoch(contractTickAudit.observed_expiry_candidate_epoch)", UI)
        self.assertNotIn("const expectedSettlementEpoch=nextTickEpoch", UI)

    def test_sem_previsao_still_cannot_create_a_deriv_proposal(self):
        request = source_block("function maybeRequestTrade(pred){", "async function handleProposal(data){")
        self.assertIn("!['EVEN','ODD'].includes(pred.decision)", request)
        self.assertIn("somente PAR ou ÍMPAR gera uma proposta", request)
        self.assertIn("durationTicks:1,durationUnit:'t',observedContractTicks:[]", request)
        self.assertIn("proposal:1", request)
        self.assertNotIn("is_expired", request)
        self.assertNotIn("is_sold", request)

    def test_active_contract_and_pending_states_still_block_overlapping_buys(self):
        request = source_block("function maybeRequestTrade(pred){", "async function handleProposal(data){")
        for guard in (
            "state.pendingSettlement",
            "state.pendingProposal",
            "state.pendingBuyMeta",
            "state.activeContract",
        ):
            self.assertIn(guard, request)
        self.assertIn("if(state.activeContract){", request)
        self.assertIn("return reportTradeBlock(", request)
        self.assertIn("contract_open_duration_ms", request)
        self.assertIn("reserveDerivTradeCalls(3)", request)

    def test_terminal_status_and_financial_protection_still_control_release(self):
        terminal = source_block("function isContractSettled(contract){", "function finiteDerivMoney(value){")
        self.assertIn("['won','lost','sold','cancelled'].includes(status)", terminal)
        terminal_code = "\\n".join(line.split("//", 1)[0] for line in terminal.splitlines())
        self.assertIn("isApiTrue(contract?.is_expired)", terminal_code)
        self.assertIn("isApiTrue(contract?.is_sold)", terminal_code)

        handler = source_block("async function handleContract(c){", "function renderAutomationStatus(message=null){")
        self.assertIn("const terminalStatus=isContractSettled(c)", handler)
        self.assertIn("if(!terminalStatus)return", handler)
        self.assertLess(handler.index("const terminalStatus=isContractSettled(c)"), handler.index("if(!terminalStatus)return"))
        self.assertLess(handler.index("if(!terminalStatus)return"), handler.index("const contractId=String(c.contract_id)"))
        self.assertIn("if(profit===null)", handler)
        self.assertIn("settlementReviewPending:true", handler)
        self.assertIn("await recordDemoTradeOutcome(settledMeta,contractId,profit)", handler)
        self.assertIn("await finalizeDemoContractSettlement(contractId,profit,c)", handler)
        self.assertLess(
            handler.index("await recordDemoTradeOutcome(settledMeta,contractId,profit)"),
            handler.index("await finalizeDemoContractSettlement(contractId,profit,c)"),
        )

    def test_stream_reconnect_resets_old_ids_and_contract_updates_keep_latest_response_ids(self):
        request_feed = source_block("function requestFeed(){", "function connectSocket(")
        connect_socket = source_block("function connectSocket(url,mode,isReconnect=false){", "function isRetryableNeuralTransportError(")
        contract_updates = source_block(
            "if(data.msg_type==='proposal_open_contract'&&data.proposal_open_contract){",
            "      }\n    };",
        )
        self.assertIn("state.tickStreamRequestedReqId=null", request_feed)
        self.assertIn("state.tickStreamAcceptedReqId=null", request_feed)
        self.assertIn("state.tickStreamRequestedReqId=null", connect_socket)
        self.assertIn("state.tickStreamAcceptedReqId=null", connect_socket)
        self.assertIn("currentMeta.lastContractUpdateReqId=responseReqId", contract_updates)
        self.assertIn("currentMeta.lastContractUpdateSubscriptionId=String(updateSubscriptionId)", contract_updates)
        self.assertIn("currentMeta.proposalOpenContractDataId=String(contractDataId)", contract_updates)
        self.assertIn("if(traceChanged)persistMartingaleState()", contract_updates)
        self.assertIn("proposalResponseReqId:errorReqId", UI)
        self.assertIn("proposalResponseErrorCode:errorCode||null", UI)
        self.assertIn("buyResponseReqId=errorReqId??null", UI)
        self.assertIn("buyResponseErrorCode=errorCode||null", UI)
        self.assertIn("proposalOpenContractErrorCode=errorCode||null", UI)
        self.assertIn("lastContractUpdateErrorCode=errorCode||null", UI)
        self.assertIn("'CONTRACT_STREAM_ERROR'", UI)
        self.assertIn("'CONTRACT_TRACKING_RETRY'", UI)

    def test_instrumentation_does_not_add_requests_and_buy_uses_separate_contract_subscription(self):
        recorder = source_block("function recordContractTickObservation(meta,observation){", "function onTick(tick){")
        builder = source_block("function buildContractTickAudit(meta,contract){", "function normalizeSettledContractMeta(")
        self.assertNotIn("send(", recorder)
        self.assertNotIn("apiPost(", recorder)
        self.assertNotIn("send(", builder)
        self.assertNotIn("apiPost(", builder)
        proposal = source_block("async function handleProposal(data){", "function handleBuy(data){")
        handle_buy = source_block("function handleBuy(data){", "function normalizeSettledContractMeta(")
        self.assertIn("send({buy:p.id,price:ask,passthrough:pending.tradeCorrelation,req_id:buyReqId})", proposal)
        self.assertIn("pending.tradeCorrelation", proposal)
        self.assertIn("echoedBuyCorrelation", handle_buy)
        self.assertNotIn("subscribe:1", proposal[proposal.index("send({buy:p.id"):])
        subscription = source_block("function subscribeActiveContract(){", "function send(obj){")
        self.assertIn("send({proposal_open_contract:1,contract_id:Number(contractId),subscribe:1,req_id:requestId})", subscription)

    def test_settlement_audit_is_carried_through_local_result_retry_and_reconnect(self):
        handler = source_block("async function handleContract(c){", "function renderAutomationStatus(message=null){")
        retry = source_block("async function retryBlockedTradeResults(){", "loadTradeResultOutbox();")
        persistence = source_block("async function persistMartingaleState(){", "async function loadMartingaleState(")
        restore = source_block("async function loadMartingaleState(", "function isApiTrue(")
        self.assertIn("settledMeta.contractTickAudit=buildContractTickAudit(settledMeta,c)", handler)
        self.assertIn("contractTickAudit:settledMeta.contractTickAudit", handler)
        self.assertIn("pending.contractTiming||{}", retry)
        self.assertIn("state.activeContractMeta={...(state.activeContractMeta||{}),...(pending.meta||{})}", retry)
        self.assertIn("activeContractMeta:state.activeContractMeta", persistence)
        self.assertIn("saved.activeContractMeta", restore)
        self.assertIn("state.activeContractMeta={...saved.activeContractMeta}", restore)
        self.assertIn("observedContractTicks", UI)


    def test_contract_lifecycle_transitions_are_deduplicated_and_persisted_before_terminal_release(self):
        lifecycle = source_block("function recordContractLifecycleUpdate(meta,contract){", "function normalizeSettledContractMeta(")
        handler = source_block("async function handleContract(c){", "function renderAutomationStatus(message=null){")
        persistence = source_block("async function persistMartingaleState(){", "async function loadMartingaleState(")
        self.assertIn("meta.contractLifecycleUpdates=updates.slice(-8)", lifecycle)
        self.assertIn("if(updates.length&&String(updates[updates.length-1]?.signature||'')===signature)return false", lifecycle)
        self.assertIn("current_market_tick_epoch:currentTick", lifecycle)
        self.assertIn("String(state.lastLiveTickMeta.symbol||'')===contractSymbol", lifecycle)
        self.assertIn("lifecycle_updates:Array.isArray(meta?.contractLifecycleUpdates)", UI)
        self.assertIn("lifecycleChanged=recordContractLifecycleUpdate(state.activeContractMeta,c)", handler)
        self.assertLess(handler.index("recordContractLifecycleUpdate(state.activeContractMeta,c)"), handler.index("const terminalStatus=isContractSettled(c)"))
        self.assertIn("const terminalStatus=isContractSettled(c)", handler)
        self.assertIn("if(lifecycleChanged&&!terminalStatus)persistMartingaleState()", handler)
        self.assertLess(
            handler.index("if(lifecycleChanged&&!terminalStatus)persistMartingaleState()"),
            handler.index("if(!terminalStatus)return"),
        )
        self.assertIn("activeContractMeta:state.activeContractMeta", persistence)
        self.assertNotIn("send(", lifecycle)
        self.assertNotIn("apiPost(", lifecycle)

if __name__ == "__main__":
    unittest.main()
