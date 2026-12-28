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

    def test_live_queue_sends_one_deriv_tick_per_neural_request(self):
        self.assertIn("state.neuralPendingDigits.shift()", self.queue_processor)
        self.assertIn('apiPost("/api/neural/tick"', self.queue_processor)
        self.assertNotIn("/api/neural/tick_batch", self.queue_processor)
        self.assertNotIn("splice(0,30)", self.queue_processor)
        self.assertIn("state.neuralSeq=seq;", self.queue_processor)

    def test_each_completed_tick_updates_prediction_and_forecast_history(self):
        self.assertIn("updateSavedForecastsFromTick(result)", self.queue_processor)
        self.assertIn("updatePredictionUI(state.lastPrediction)", self.queue_processor)
        self.assertIn("renderNeuralStats(result)", self.queue_processor)
        self.assertIn("renderNeuralModules(result)", self.queue_processor)

    def test_live_predictions_require_exact_deriv_epoch_spacing_and_discarded_ticks_stay_hidden(self):
        self.assertIn("deriv_epoch:derivEpoch", self.queue_processor)
        self.assertIn("deriv_tick_interval_ms:derivTickIntervalMs", self.queue_processor)
        self.assertIn("if(result.cadence_valid!==true)", self.queue_processor)
        self.assertIn("renderNeuralModules(null)", self.queue_processor)
        self.assertIn("state.neuralResult=null", self.queue_processor)
        self.assertIn("queueNeuralTick({digit,epoch:tickEpoch,intervalMs})", self.html)
        self.assertIn("state.lastDerivEpoch=historyEpoch", self.html)
        self.assertIn("state.lastDerivEpoch=null", self.html)

    def test_worker_reconciliation_preserves_neural_sequence_and_replays_event_history(self):
        self.assertIn("if(state.cloudRunner){", self.html)
        self.assertIn("state.neuralSeq=Math.max(", self.html)
        self.assertIn("applyRunnerEventJournal(session.events,payload.runner_id,payload.event_seq)", self.html)
        self.assertIn("state.lastRunnerEventSeq=0;", self.html)
        self.assertIn("state.log=[];", self.html)
        self.assertNotIn("albertEinsteinRunnerEventSeq:", self.html)
        self.assertIn("applyNeuralSnapshot(payload.neural_sync)", self.html)
        self.assertIn("setInterval(()=>pollServerRunner(false),5000)", self.html)

    def test_pending_tick_backlog_is_visible_without_dropping_ticks(self):
        self.assertIn('fila pendente: "+queueDepth', self.queue_processor)
        self.assertIn("while(state.neuralPendingDigits.length)", self.queue_processor)
        self.assertIn("state.neuralPendingDigits.shift()", self.queue_processor)



    def test_forecast_log_clear_is_visual_only_and_live_rows_reappear(self):
        clear = self.html[
            self.html.index("function clearForecastLogsVisually(){"):
            self.html.index("function updateSavedForecastsFromTick(result){")
        ]
        render = self.html[
            self.html.index("function renderSavedForecasts(items,total,persistence){"):
            self.html.index("function correlationTone(", self.html.index("function renderSavedForecasts(items,total,persistence){"))
        ]
        self.assertIn('id="clearForecastLogs"', self.html)
        self.assertIn("clearForecastLogs').addEventListener", self.html)
        self.assertIn("state.forecastVisualClearThroughSeq", clear)
        self.assertIn("renderSavedForecasts(state.savedForecasts,state.forecastTotal,state.persistenceStatus)", clear)
        self.assertNotIn("state.savedForecasts=[]", clear)
        self.assertNotIn("localStorage.removeItem", clear)
        self.assertIn("state.savedForecasts", render)
        self.assertIn("forecastVisualClearThroughSeq", render)
        self.assertIn("state.savedForecasts.unshift(liveForecast)", self.html)
        self.assertIn("message.deriv_epoch", self.html)

    def test_forecasts_and_operation_results_use_deriv_source_epochs(self):
        self.assertIn("function forecastSourceEpoch(item)", self.html)
        self.assertIn("item?.deriv_epoch", self.html)
        self.assertIn("formatSaoPauloDateTime(forecastSourceEpoch(item))", self.html)
        self.assertIn("details.settled_epoch||item.at", self.html)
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


if __name__ == "__main__":
    unittest.main()
