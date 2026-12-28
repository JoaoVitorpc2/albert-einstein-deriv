import json
import tempfile
import unittest
from pathlib import Path

import main


class RunnerTelemetryPersistenceTests(unittest.TestCase):
    def test_telemetry_is_upserted_by_forecast_id_and_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(folder) / "telemetry.sqlite3",
                legacy_state_paths=[],
            )
            try:
                first = {
                    "forecast_id": "forecast-persist-1",
                    "seq": 12,
                    "created_at": 1800000000.0,
                    "timing": {
                        "queue_wait_ms": 2.4,
                        "model_ms": 18.7,
                        "persistence_ms": 3.1,
                        "api_round_trip_ms": 55.0,
                    },
                }
                self.assertEqual(
                    registry._persist_runner_tick_telemetry("runner-1", [first]), 12
                )
                updated = {
                    **first,
                    "timing": {**first["timing"], "api_round_trip_ms": 61.5},
                }
                self.assertEqual(
                    registry._persist_runner_tick_telemetry("runner-1", [updated]), 12
                )
                rows = registry.db.execute(
                    "SELECT forecast_id,seq,timing_json FROM runner_tick_telemetry WHERE runner_id=?",
                    ("runner-1",),
                ).fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], "forecast-persist-1")
                self.assertEqual(rows[0][1], 12)
                self.assertEqual(json.loads(rows[0][2])["api_round_trip_ms"], 61.5)
            finally:
                registry.db.close()


if __name__ == "__main__":
    unittest.main()
