import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class TermuxFinancialPersistenceTests(unittest.TestCase):
    def test_private_termux_sqlite_is_reported_as_persistent(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            data_dir = home / ".local" / "share" / "albert-einstein-ai"
            database_path = data_dir / "predictions.sqlite3"
            state_path = data_dir / "neural_state.json"
            with patch.dict(
                os.environ,
                {
                    "PREFIX": "/data/data/com.termux/files/usr",
                    "HOME": str(home),
                },
            ), patch.object(main, "STATE_FILE", state_path):
                registry = main.NeuralRegistry(
                    database_url="",
                    sqlite_path=database_path,
                    legacy_state_paths=[],
                )
                try:
                    registry.model_state_saved = True
                    registry.prediction_db_saved = True
                    status = registry.persistence_status()
                    self.assertEqual(registry.db_backend, "sqlite")
                    self.assertTrue(status["database_connected"])
                    self.assertTrue(status["termux_local_storage"])
                    self.assertTrue(status["durable_across_redeploys"])
                    self.assertFalse(status["needs_postgres"])
                    self.assertIn("Termux", status["message"])
                finally:
                    if registry.db is not None:
                        registry.db.close()

    def test_browser_persists_settlement_locally_before_background_server_sync(self):
        html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        record_start = html.index("async function recordDemoTradeOutcome")
        record_end = html.index("async function finalizeDemoContractSettlement", record_start)
        record_source = html[record_start:record_end]
        self.assertIn("await enqueueDemoTradeResult(payload)", record_source)
        self.assertNotIn("apiPost('/api/neural/trade_result'", record_source)

        enqueue_start = html.index("async function enqueueDemoTradeResult")
        flush_start = html.index("async function flushTradeResultOutbox", enqueue_start)
        enqueue_source = html[enqueue_start:flush_start]
        self.assertLess(
            enqueue_source.index("await saveTradeResultOutbox()"),
            enqueue_source.index("scheduleTradeOutboxRetry(100)"),
        )

        flush_end = html.index("async function retryBlockedTradeResults", flush_start)
        flush_source = html[flush_start:flush_end]
        self.assertIn("apiPost('/api/neural/trade_result',entry.payload)", flush_source)

    def test_dashboard_recognizes_termux_persistent_storage(self):
        html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("st.termux_local_storage", html)
        self.assertIn("armazenamento privado do Termux", html)


    def test_settlement_recovers_direction_and_stake_from_deriv_contract(self):
        html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        start = html.index("function normalizeSettledContractMeta")
        end = html.index("async function recordDemoTradeOutcome", start)
        source = html[start:end]
        self.assertIn("contract?.contract_type", source)
        self.assertIn("contract?.buy_price", source)
        self.assertIn("source.symbol||state.symbol", source)
        self.assertIn("meta.direction||meta.type", source)

    def test_failed_settlement_displays_local_persistence_and_retry_reasons(self):
        html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("state.lastFinancialError", html)
        self.assertIn("Não foi possível salvar o resultado na fila financeira local", html)
        self.assertIn("Falha ao proteger a liquidação localmente", html)
        self.assertIn("IndexedDB e armazenamento local recusaram a gravação do resultado", html)
        self.assertIn("Liquidação ainda pendente:", html)

    def test_backend_includes_safe_database_error_in_settlement_response(self):
        source = (Path(__file__).resolve().parents[1] / "main.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("Falha ao confirmar o resultado financeiro DEMO no banco:", source)
        self.assertIn("O contrato continua pendente e pode ser reenviado.", source)


if __name__ == "__main__":
    unittest.main()
