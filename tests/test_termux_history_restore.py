import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main

IMPORTER_PATH = ROOT / "scripts" / "import_render_history_to_termux.py"
SPEC = importlib.util.spec_from_file_location("termux_history_importer", IMPORTER_PATH)
IMPORTER = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(IMPORTER)


class TermuxHistoryRestoreTests(unittest.TestCase):
    def test_archive_session_restore_selects_client_with_most_forecasts(self):
        with tempfile.TemporaryDirectory() as temporary:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(temporary) / "predictions.sqlite3",
                legacy_state_paths=[],
            )
            try:
                for client_id, count in (
                    ("current-client-id-001", 3),
                    ("render-client-id-001", 12),
                ):
                    for index in range(count):
                        registry.db.execute(
                            """INSERT INTO forecasts
                               (forecast_id, client_id, symbol, seq, created_at, p_even, p_odd,
                                prediction, modules_json, status)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')""",
                            (
                                f"{client_id}-{index}",
                                client_id,
                                "R_10",
                                index + 1,
                                1000.0 + index,
                                0.5,
                                0.5,
                                "WAIT",
                                "[]",
                            ),
                        )
                registry.db.commit()
                with patch.object(main, "NEURAL", registry):
                    response = main.neural_restore_client(
                        main.NeuralStateRequest(
                            client_id="current-client-id-001",
                            symbol="R_10",
                        )
                    )
                payload = json.loads(response.body)
                self.assertTrue(payload["restored"])
                self.assertEqual(payload["client_id"], "render-client-id-001")
                self.assertEqual(payload["forecast_total"], 12)
            finally:
                if registry.db:
                    registry.db.close()

    def test_restore_keeps_current_client_when_it_already_has_the_largest_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(temporary) / "predictions.sqlite3",
                legacy_state_paths=[],
            )
            try:
                for index in range(5):
                    registry.db.execute(
                        """INSERT INTO forecasts
                           (forecast_id, client_id, symbol, seq, created_at, p_even, p_odd,
                            prediction, modules_json, status)
                           VALUES (?, ?, 'R_25', ?, ?, 0.5, 0.5, 'WAIT', '[]', 'PENDING')""",
                        (f"current-{index}", "current-client-id-002", index + 1, 2000.0 + index),
                    )
                registry.db.execute(
                    """INSERT INTO forecasts
                       (forecast_id, client_id, symbol, seq, created_at, p_even, p_odd,
                        prediction, modules_json, status)
                       VALUES ('older-1', 'older-client-id-002', 'R_25', 1, 1000, 0.5, 0.5, 'WAIT', '[]', 'PENDING')"""
                )
                registry.db.commit()
                with patch.object(main, "NEURAL", registry):
                    response = main.neural_restore_client(
                        main.NeuralStateRequest(
                            client_id="current-client-id-002",
                            symbol="R_25",
                        )
                    )
                payload = json.loads(response.body)
                self.assertFalse(payload["restored"])
                self.assertEqual(payload["client_id"], "current-client-id-002")
                self.assertEqual(payload["forecast_total"], 5)
            finally:
                if registry.db:
                    registry.db.close()

    def test_importer_adds_repository_root_before_importing_main(self):
        self.assertEqual(IMPORTER.PROJECT_ROOT, ROOT)
        self.assertIn(str(ROOT), IMPORTER.sys.path)

    def test_importer_uses_the_same_persistent_termux_paths_as_the_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(IMPORTER, "DATA_DIR", Path(temporary)), patch.dict(
                os.environ,
                {"NEURAL_STATE_PATH": "", "NEURAL_DB_PATH": ""},
            ):
                IMPORTER.configure_termux_paths()
                self.assertEqual(
                    os.environ["NEURAL_STATE_PATH"],
                    str(Path(temporary) / "neural_state.json"),
                )
                self.assertEqual(
                    os.environ["NEURAL_DB_PATH"],
                    str(Path(temporary) / "predictions.sqlite3"),
                )

    def test_postgres_url_credentials_are_decoded_and_ssl_defaults_to_require(self):
        env = IMPORTER.postgres_environment(
            "postgresql://user%40tenant:p%40ss@ep-old.neon.tech:5432/albert?application_name=test"
        )
        self.assertEqual(env["PGHOST"], "ep-old.neon.tech")
        self.assertEqual(env["PGDATABASE"], "albert")
        self.assertEqual(env["PGUSER"], "user@tenant")
        self.assertEqual(env["PGPASSWORD"], "p@ss")
        self.assertEqual(env["PGSSLMODE"], "require")

    def test_copy_json_line_round_trips_quotes_backslashes_and_unicode(self):
        import base64

        expected = {
            "state_json": '{"weights":[0.1,0.2],"note":"aspas \\" e barra \\\\ e acento"}',
            "symbol": "R_10",
        }
        encoded = base64.b64encode(
            json.dumps(expected, ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        self.assertEqual(IMPORTER.decode_copy_json_line(encoded), expected)

    def test_importer_filters_the_selected_client_id_safely(self):
        self.assertEqual(IMPORTER.sql_text_literal("client'with-quote"), "'client''with-quote'")
        source = IMPORTER.stream_source_rows.__code__.co_consts
        self.assertTrue(any("source_row.client_id=" in str(item) for item in source))

    def test_importer_merges_forecasts_and_replaces_old_neural_state(self):
        forecast_sql = IMPORTER.insert_sql(
            "forecasts",
            ["forecast_id", "client_id", "symbol"],
        )
        state_sql = IMPORTER.insert_sql(
            "neural_states",
            ["client_id", "symbol", "state_json", "updated_at"],
        )
        self.assertIn("INSERT OR IGNORE", forecast_sql)
        self.assertIn("ON CONFLICT(client_id, symbol) DO UPDATE SET", state_sql)
        self.assertIn('"state_json"=excluded."state_json"', state_sql)
        self.assertEqual(
            [item[0] for item in IMPORTER.TABLES],
            ["neural_states", "forecasts", "trade_outcomes"],
        )

    def test_dashboard_restores_archive_identity_before_seeding(self):
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        restore = html.index('apiPost("/api/neural/restore_client"')
        seed = html.index('apiPost("/api/neural/seed"')
        self.assertLess(restore, seed)
        self.assertIn("localStorage.setItem(NEURAL_CLIENT_KEY,state.neuralClientId)", html)
        self.assertIn("archive.forecast_total", html)


if __name__ == "__main__":
    unittest.main()
