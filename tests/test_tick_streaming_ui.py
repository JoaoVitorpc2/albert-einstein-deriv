import unittest
from pathlib import Path


class TickStreamingUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (
            Path(__file__).resolve().parents[1] / "static" / "index.html"
        ).read_text(encoding="utf-8")
        start = cls.html.index("function processPendingNeuralDigits(){")
        end = cls.html.index("function queueNeuralTick(digit){", start)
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

    def test_local_predictions_and_seed_use_only_exact_two_second_deriv_ticks(self):
        on_tick_start = self.html.index("function onTick(tick){")
        on_tick_end = self.html.index("function onHistory(data){", on_tick_start)
        on_tick = self.html[on_tick_start:on_tick_end]
        self.assertIn("function filterDerivHistoryByCadence(prices,times,pipSize)", self.html)
        self.assertIn("const cadenceHistory=filterDerivHistoryByCadence(prices,h.times,state.pipSize);", self.html)
        self.assertIn("state.neuralHistory=cadenceHistory.digits;", self.html)
        self.assertIn("const epoch=derivEpochSeconds(tick.epoch);", on_tick)
        self.assertIn("cadenceAccepted=intervalSeconds===2;", on_tick)
        self.assertIn("if(cadenceAccepted){", on_tick)
        self.assertIn("queueNeuralTick(digit);", on_tick)
        self.assertIn("state.neuralHistory.slice(-1000)", self.html)
        self.assertIn("seedNeuralHistory(state.neuralHistory.slice())", self.html)
        self.assertIn("Tick descartado sem previsão", on_tick)
        self.assertNotIn("queueNeuralTick(digit);", on_tick.split("}else{", 1)[1])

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
