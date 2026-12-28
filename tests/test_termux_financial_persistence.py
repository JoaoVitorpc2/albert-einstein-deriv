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

    def test_browser_sends_settlement_to_server_before_local_fallback(self):
        html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        start = html.index("async function recordDemoTradeOutcome")
        end = html.index("async function finalizeDemoContractSettlement", start)
        function_source = html[start:end]
        server_write = function_source.index("apiPost('/api/neural/trade_result'")
        local_fallback = function_source.index("enqueueDemoTradeResult(payload)")
        self.assertLess(server_write, local_fallback)
        self.assertIn("catch(serverError)", function_source)
        self.assertIn("result.ok!==true", function_source)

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

    def test_failed_settlement_displays_server_and_local_storage_reasons(self):
        html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("state.lastFinancialError", html)
        self.assertIn("serverStatus?'HTTP '+serverStatus", html)
        self.assertIn("fila local também recusou a gravação", html)
        self.assertIn("Liquidação ainda pendente:", html)

    def test_backend_includes_safe_database_error_in_settlement_response(self):
        source = (Path(__file__).resolve().parents[1] / "main.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("Falha ao confirmar o resultado financeiro DEMO no banco:", source)
        self.assertIn("O contrato continua pendente e pode ser reenviado.", source)


if __name__ == "__main__":
    unittest.main()
