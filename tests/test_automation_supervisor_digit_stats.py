import unittest
from pathlib import Path


class AutomationSupervisorAndDigitStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")

    def block(self, start, end):
        first = self.html.index(start)
        last = self.html.index(end, first)
        return self.html[first:last]

    def test_websocket_drop_preserves_requested_automation(self):
        close = self.block("ws.onclose=()=>{", "state.ws=null;clearConnectionTimers();")
        self.assertIn("state.autoResumeAfterNeuralRecovery=true;", close)
        self.assertIn("if(closedMode==='demo'&&state.auto&&!state.paused){", close)
        self.assertNotIn("autoTrade", close)
        self.assertNotIn("state.auto=false;", close)
        self.assertIn("AUTOMÁTICO DEMO MANTIDO", close)

    def test_neural_recovery_blocks_entries_without_erasing_auto_intent(self):
        recovery = self.block("function beginNeuralRecovery(", "function processPendingNeuralDigits()")
        self.assertIn("state.neuralBlocked=true;", recovery)
        self.assertIn("state.auto=true;", recovery)
        self.assertNotIn("state.auto=false;", recovery)
        self.assertIn("state.autoResumeAfterNeuralRecovery", recovery)

    def test_pending_digits_are_drained_after_regular_history_seed(self):
        on_history = self.block("function onHistory(data){", "function requestFeed(){")
        self.assertIn("await processPendingNeuralDigits();", on_history)
        self.assertIn("state.neuralPendingDigits.length===0", on_history)
        self.assertIn("maybeResumeAutoAfterNeuralSync();", on_history)

    def test_recovery_flushes_pending_digits_before_auto_resume(self):
        recovery = self.block("function beginNeuralRecovery(", "function processPendingNeuralDigits()")
        self.assertIn("await processPendingNeuralDigits();", recovery)
        self.assertIn("state.neuralPendingDigits.length", recovery)
        resume = self.block("function maybeResumeAutoAfterNeuralSync(){", "function beginNeuralRecovery(")
        self.assertIn("state.neuralPendingDigits.length", resume)

    def test_protective_pause_has_visible_cause_and_clears_resume_intent(self):
        pause = self.block("function pauseBot(reason){", "function disconnectNow(){")
        self.assertIn("state.paused=true;", pause)
        self.assertIn("state.auto=false;", pause)
        self.assertIn("state.autoResumeAfterNeuralRecovery=false;", pause)
        self.assertIn("BOT PAUSADO POR PROTEÇÃO:", pause)

    def test_user_stop_remains_explicit_and_manual(self):
        stop = self.block("$('stopBot').addEventListener('click',()=>{", "const marketNames={")
        self.assertIn("state.auto=false;", stop)
        self.assertIn("state.paused=true;", stop)
        self.assertIn("state.autoResumeAfterNeuralRecovery=false;", stop)

    def test_foreground_supervisor_checks_closed_and_stale_streams(self):
        supervisor = self.block("function superviseDemoConnectionOnReturn(){", 'window.addEventListener("error"')
        self.assertIn("document.visibilityState!==\"visible\"", supervisor)
        self.assertIn("tickAge>65000", supervisor)
        self.assertIn("scheduleReconnect(\"demo\")", supervisor)
        self.assertIn("state.demoAuth", supervisor)

    def test_background_lifecycle_emits_warning_and_rechecks_on_return(self):
        lifecycle = self.block('document.addEventListener("visibilitychange",()=>{', "window.addEventListener('focus'")
        self.assertIn("Painel em segundo plano", lifecycle)
        self.assertIn("superviseDemoConnectionOnReturn();", lifecycle)

    def test_digit_statistics_are_under_last_digits_and_use_selected_asset_history(self):
        strip = self.html.index('id="digitStrip"')
        stats = self.html.index('id="digitStatsChart"')
        self.assertLess(strip, stats)
        self.assertIn('id="digitStatsAsset"', self.html)
        self.assertIn('id="digitStatsTotal"', self.html)
        renderer = self.block("function renderDigitStats(){", "function renderDigits(){")
        self.assertIn("state.history.slice(-windowSize)", renderer)
        self.assertIn("state.digitStatsWindow", renderer)
        self.assertIn("Array(10).fill(0)", renderer)
        self.assertIn("state.symbol", renderer)
        self.assertIn("counts.map((count,digit)", renderer)

    def test_six_user_selectable_stat_windows_are_present(self):
        self.assertIn("const DIGIT_STATS_WINDOWS=[25,50,75,100,250,1000];", self.html)
        for size in (25, 50, 75, 100, 250, 1000):
            self.assertIn(f'data-digit-window="{size}"', self.html)
        self.assertIn('id="digitStatsWindowOptions"', self.html)

    def test_selected_window_is_persisted_and_restored(self):
        self.assertIn("const DIGIT_STATS_WINDOW_KEY=", self.html)
        self.assertIn("localStorage.getItem(DIGIT_STATS_WINDOW_KEY)", self.html)
        self.assertIn("localStorage.setItem(DIGIT_STATS_WINDOW_KEY,String(selected))", self.html)
        self.assertIn("DIGIT_STATS_WINDOWS.includes(savedDigitWindow)", self.html)

    def test_window_selector_updates_aria_state_and_redraws_selected_sample(self):
        setter = self.block("function setDigitStatsWindow(windowSize){", "function renderDigitStats(){")
        self.assertIn("updateDigitStatsWindowControls();", setter)
        self.assertIn("renderDigitStats();", setter)
        self.assertIn('button.setAttribute("aria-pressed",selected?"true":"false")', self.html)
        renderer = self.block("function renderDigitStats(){", "function renderDigits(){")
        self.assertIn("state.history.slice(-windowSize)", renderer)
        self.assertIn('windowSize.toLocaleString("pt-BR")', renderer)
    def test_digit_bars_have_ten_color_palette_and_refresh_with_digit_strip(self):
        self.assertIn("const DIGIT_STAT_COLORS=[", self.html)
        self.assertIn(".digit-stat-fill", self.html)
        self.assertIn("renderDigitStats();", self.block("function renderDigits(){", "function renderStats(){"))
        self.assertIn("transition:width", self.html)

    def test_statistical_analyst_panel_covers_all_four_analyses(self):
        self.assertIn('id="digitAnalystPanel"', self.html)
        self.assertIn('id="digitAnalystMetrics"', self.html)
        self.assertIn('id="digitAnalystWindows"', self.html)
        self.assertIn('id="digitAnalystDetails"', self.html)
        self.assertIn('id="digitAnalystNote"', self.html)
        self.assertIn('id="digitAnalystDistributionTable"', self.html)
        self.assertIn('id="digitTransitionMatrix"', self.html)
        self.assertIn("function renderDigitAnalyst(report){", self.html)
        renderer = self.block("function renderNeuralModules(result){", "function renderTimeMachine(report){")
        self.assertIn("renderDigitAnalyst(result?.digit_analyst||state.neuralResult?.digit_analyst);", renderer)
        self.assertIn("total_variation", self.html)
        self.assertIn("normalized_entropy", self.html)
        self.assertIn("transitions.digit_counts", self.html)
        self.assertIn("renderMatrix(", self.html)
        self.assertIn("transitions.matrix", self.html)
        self.assertIn("item.percentages", self.html)
        self.assertIn("Number(item.samples||0)>0", self.html)
        self.assertIn("AQUECIMENTO", self.html)
        self.assertIn("5%", self.html)
        self.assertIn("amostra insuficiente (menos de 30)", self.html)
        self.assertIn("H = entropia normalizada", self.html)


    def test_time_machine_ui_is_diagnostic_and_has_no_statistical_trade_gate(self):
        renderer = self.block("function renderTimeMachine(report){", "function renderEinsteinCouncil(council, ensemble){")
        self.assertIn("validates_active_model", renderer)
        self.assertIn("MONITORANDO MODELO ATIVO", renderer)
        self.assertIn("A Máquina do Tempo não bloqueia entradas DEMO", renderer)
        self.assertNotIn("REPLAY HISTÓRICO · NÃO LIBERA ENTRADAS", renderer)
        self.assertNotIn("Brier de teste", renderer)
        self.assertNotIn("Wilson 95%", renderer)

    def test_financial_outbox_prefers_indexeddb_and_keeps_localstorage_migration(self):
        outbox = self.block("const TRADE_OUTBOX_KEY=", "function roundStake(value){")
        self.assertIn("window.indexedDB.open(TRADE_OUTBOX_DB_NAME", outbox)
        self.assertIn("createObjectStore(TRADE_OUTBOX_DB_STORE,{keyPath:'id'})", outbox)
        save = self.block("async function saveTradeResultOutbox(){", "function renderTradeOutboxStatus(){")
        self.assertLess(save.index("await writeTradeOutboxRecord(record)"), save.index("localStorage.setItem"))
        loader = self.block("function loadTradeResultOutbox(){", "function scheduleTradeOutboxRetry(delayOverride){")
        self.assertIn("await readTradeOutboxRecord()", loader)
        self.assertIn("localStorage.removeItem(tradeOutboxStorageKey())", loader)
        self.assertIn("state.tradeOutboxReady=true", loader)
        self.assertIn("state.tradeOutboxStorage='unavailable'", loader)
        self.assertIn("state.tradeOutboxStorage==='unavailable'", outbox)
        self.assertIn("state.tradeOutboxStorage='unavailable'", loader)
        self.assertIn("state.tradeOutboxStorage==='unavailable'", outbox)

    def test_failed_local_storage_does_not_mark_a_settlement_as_saved(self):
        settlement = self.block("async function handleContract(c){", "function pauseBot(reason){")
        self.assertIn("state.pendingSettlement={", settlement)
        self.assertIn("contractId,meta:settledMeta,profit,", settlement)
        self.assertIn("contractTiming:{", settlement)
        self.assertIn("entry_spot_time:positiveDerivEpoch(c.entry_spot_time)", settlement)
        self.assertIn("exit_spot_time:positiveDerivEpoch(c.exit_spot_time)", settlement)
        self.assertIn("const protectedLocally=await recordDemoTradeOutcome", settlement)
        failure = settlement.index("if(!protectedLocally){")
        early_return = settlement.index("return;", failure)
        finalization = settlement.index("await finalizeDemoContractSettlement(contractId,profit,c)")
        self.assertLess(failure, early_return)
        self.assertLess(early_return, finalization)
        self.assertIn("P/L e martingale não foram alterados", settlement)
        self.assertNotIn("state.settledContractIds.add(contractId)", settlement)

    def test_pending_financial_records_block_new_demo_entries(self):
        request = self.block("function maybeRequestTrade(pred){", "async function handleProposal(data){")
        self.assertIn("!state.tradeOutboxReady", request)
        self.assertIn("state.tradeOutbox.length", request)
        self.assertIn("state.pendingSettlement", request)
        self.assertIn("state.tradeOutboxStorage==='unavailable'", request)
        self.assertIn("state.martingalePersistenceBlocked", request)
        self.assertIn("state.martingalePersistenceBlocked", request)

    def test_network_failure_keeps_financial_outbox_item_retryable(self):
        flush = self.block("async function flushTradeResultOutbox(){", "async function retryBlockedTradeResults(){")
        self.assertIn("const httpStatus=Number(error&&error.status)||0;", flush)
        self.assertIn("const retryable=!httpStatus||httpStatus>=500", flush)
        self.assertIn("TRADE_OUTBOX_BASE_DELAY_MS*Math.pow(2", flush)
        self.assertIn("await saveTradeResultOutbox()", flush)

    def test_martingale_state_is_backed_up_and_restored_from_indexeddb(self):
        persist = self.block("async function persistMartingaleState(){", "function isApiTrue(value){")
        self.assertIn("await writeTradeOutboxRecord({id:'martingale:'", persist)
        self.assertIn("await readFinancialIndexedRecord('martingale:'", persist)
        self.assertIn("indexedSaved.savedAt", persist)
        self.assertIn("await loadMartingaleState(state.demoAccountId,state.symbol)", self.html)
        self.assertIn("async function switchSymbol()", self.html)
        self.assertIn("state.martingalePersistenceBlocked=true", persist)
        self.assertIn("state.martingalePersistenceBlocked=false", persist)
        self.assertIn("state.martingalePersistenceBlocked=true", persist)
        self.assertIn("state.martingalePersistenceBlocked=false", persist)
        self.assertIn("await persistMartingaleState()", persist)


    def test_cloud_runner_restores_server_owned_session_without_local_martingale_load(self):
        self.assertIn("async function restoreServerRunner()", self.html)
        self.assertIn("const syncCredentials=runnerCredentials();", self.html)
        self.assertIn("syncCredentials.include_neural=Boolean(forceNeural);", self.html)
        self.assertIn("syncCredentials.since_event_seq=runnerEventCursor;", self.html)
        self.assertIn("apiPost('/api/runner/status',syncCredentials)", self.html)
        self.assertIn("apiPost('/api/runner/start'", self.html)
        self.assertIn("state.cloudRunner={runnerId:data.runner_id,controlToken:data.control_token}", self.html)
        self.assertIn("restoreServerRunner();", self.html)

    def test_retry_button_can_save_a_settlement_that_was_not_yet_protected(self):
        retry = self.block("async function retryBlockedTradeResults(){", "loadTradeResultOutbox();")
        self.assertIn("if(state.pendingSettlement)", retry)
        self.assertIn("await recordDemoTradeOutcome", retry)
        self.assertIn("await finalizeDemoContractSettlement", retry)
        self.assertIn("Tentar salvar o resultado pendente", self.html)

    def test_indexeddb_failure_stops_retry_loop_until_user_retries(self):
        schedule = self.block("function scheduleTradeOutboxRetry(delayOverride){", "async function enqueueDemoTradeResult(payload){")
        flush = self.block("async function flushTradeResultOutbox(){", "async function retryBlockedTradeResults(){")
        self.assertIn("state.tradeOutboxStorage==='unavailable'", schedule)
        self.assertIn("state.tradeOutboxStorage==='unavailable'", flush)
        self.assertIn("pauseBot('A fila financeira não pôde ser atualizada", flush)

    def test_martingale_restoration_prefers_newest_local_or_indexeddb_snapshot(self):
        restore = self.block("async function loadMartingaleState(accountId,symbol){", "function isApiTrue(value){")
        self.assertIn("readFinancialIndexedRecord('martingale:'", restore)
        self.assertIn("indexedSaved.savedAt", restore)
        self.assertIn("localSaved.savedAt", restore)
        self.assertIn("await persistMartingaleState()", restore)

    def test_indexeddb_failure_stops_retry_loop_until_user_retries(self):
        schedule = self.block("function scheduleTradeOutboxRetry(delayOverride){", "async function enqueueDemoTradeResult(payload){")
        flush = self.block("async function flushTradeResultOutbox(){", "async function retryBlockedTradeResults(){")
        self.assertIn("state.tradeOutboxStorage==='unavailable'", schedule)
        self.assertIn("state.tradeOutboxStorage==='unavailable'", flush)
        self.assertIn("pauseBot('A fila financeira não pôde ser atualizada", flush)

    def test_retry_ui_can_recover_empty_storage_and_martingale_failures(self):
        renderer = self.block("function renderTradeOutboxStatus(){", "function loadTradeResultOutbox(){")
        retry = self.block("async function retryBlockedTradeResults(){", "loadTradeResultOutbox();")
        self.assertIn("Tentar reativar armazenamento", renderer)
        self.assertIn("Tentar salvar o martingale", renderer)
        self.assertIn("if(state.martingalePersistenceBlocked)", retry)
        self.assertIn("await persistMartingaleState()", retry)

if __name__ == "__main__":
    unittest.main()
