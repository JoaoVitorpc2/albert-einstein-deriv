import inspect
import json
from types import SimpleNamespace
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class ApiResilienceTests(unittest.TestCase):
    def test_neural_cpu_and_database_routes_use_sync_threadpool_handlers(self):
        routes = {
            route.path: route.endpoint
            for route in main.app.routes
            if hasattr(route, "path") and hasattr(route, "endpoint")
        }
        heavy_routes = (
            "/api/neural/seed",
            "/api/neural/tick",
            "/api/neural/tick_batch",
            "/api/neural/state",
            "/api/neural/restore_client",
            "/api/neural/settings",
            "/api/neural/forecasts",
            "/api/neural/trade_result",
            "/api/neural/audit",
            "/api/neural/reset",
        )
        for path in heavy_routes:
            with self.subTest(path=path):
                self.assertIn(path, routes)
                self.assertFalse(
                    inspect.iscoroutinefunction(routes[path]),
                    msg=f"{path} deve ser despachada no thread pool do FastAPI.",
                )

    def test_tick_batch_cannot_create_forecasts_without_per_tick_epochs(self):
        source = inspect.getsource(main.neural_tick_batch)
        self.assertIn("allow_forecast=False", source)
        self.assertIn("tick_result.get(\"new_forecast\")", source)

    def test_neural_tick_route_caches_an_immutable_request_identity_for_transport_replay(self):
        source = inspect.getsource(main.neural_tick)
        self.assertIn('"request_identity"', source)
        self.assertIn('"deriv_tick_id": source_tick_id', source)
        self.assertIn('"deriv_tick_source": tick_source', source)
        self.assertIn('session.last_response = copy.deepcopy(result)', source)
        self.assertIn('"duplicate": bool(result.get("duplicate"))', source)
        self.assertIn('"request_identity": result.get("request_identity")', source)

    def test_registry_uses_independent_reentrant_locks_per_client_and_symbol(self):
        registry = main.NeuralRegistry(sqlite_path=Path(":memory:"), legacy_state_paths=[])
        try:
            first = registry.session_lock("client-alpha", "R_10")
            same = registry.session_lock("client-alpha", "R_10")
            other_symbol = registry.session_lock("client-alpha", "R_25")
            other_client = registry.session_lock("client-beta", "R_10")
            self.assertIs(first, same)
            self.assertIsNot(first, other_symbol)
            self.assertIsNot(first, other_client)
            with first:
                with same:
                    pass
        finally:
            if registry.db is not None:
                registry.db.close()

    def test_seed_replay_is_prepared_outside_global_lock_and_committed_under_session_lock(self):
        source = inspect.getsource(main.neural_seed)
        replay = source.index("prepared_trainer._run_time_machine(")
        commit = source.index("with NEURAL.lock:", replay)
        self.assertLess(replay, commit)
        self.assertIn("with NEURAL.session_lock(payload.client_id, payload.symbol):", source)
        self.assertIn("if int(session.last_seq) != expected_last_seq:", source)
        self.assertIn("A sessão neural mudou durante a preparação", source)
        self.assertIn("A sessão ativa foi preservada", source)

    def test_initial_walk_forward_model_adoption_preserves_prequential_state(self):
        active = main.NeuralSession("client-active", "R_10")
        prepared = main.NeuralSession("client-prepared", "R_10")
        prepared.ensemble_n = 7
        prepared.ensemble_correct = 4
        prepared.ensemble_rolling.append({
            "decision": "EVEN",
            "p_even": 0.7,
            "actual_parity": "EVEN",
            "decision_probability": 0.7,
            "brier": 0.09,
        })
        active._adopt_initial_training(prepared, [1, 2, 3, 4] * 25)
        self.assertIs(active.models, prepared.models)
        self.assertIs(active.shadow_models, prepared.shadow_models)
        self.assertEqual(active.ensemble_n, 7)
        self.assertEqual(active.ensemble_correct, 4)
        self.assertEqual(len(active.history), 100)
        self.assertEqual(active.ev_evidence_source, "walk_forward_prequential_seed")
        self.assertEqual(len(active.ev_evidence_rows), 1)

    def test_health_check_remains_async_and_lightweight(self):
        routes = {
            route.path: route.endpoint
            for route in main.app.routes
            if hasattr(route, "path") and hasattr(route, "endpoint")
        }
        self.assertIn("/api/health", routes)
        self.assertTrue(inspect.iscoroutinefunction(routes["/api/health"]))


    def test_local_diagnostics_route_is_read_only_and_registered_as_get(self):
        route = next(
            route for route in main.app.routes
            if getattr(route, "path", None) == "/api/local-diagnostics"
        )
        self.assertIn("GET", route.methods)
        self.assertFalse(inspect.iscoroutinefunction(route.endpoint))

    def test_local_diagnostics_report_uses_allowlist_and_omits_session_identifiers(self):
        registry = main.NeuralRegistry(
            sqlite_path=Path(":memory:"),
            legacy_state_paths=[],
        )
        private_client_id = "private-session-identifier-123"
        try:
            session = main.NeuralSession(private_client_id, "R_10")
            session.updated_at = 1234.0
            session.last_response = {
                "seq": 42,
                "digit": 8,
                "parity": "EVEN",
                "tick_source": "live_subscription",
                "timestamp_source": "DERIV_LIVE_TICK",
                "deriv_epoch": 1700000000,
                "cadence_valid": True,
                "cadence_interval_ms": 2000,
                "tick_timing": {
                    "lock_wait_ms": 1.25,
                    "model_ms": 3.5,
                    "server_total_ms": 7.0,
                },
                "eligible_for_demo_trade": False,
                "trade_block_reason": "Previsão aguardando consenso.",
                "ensemble": {
                    "decision": "WAIT",
                    "p_even": 0.573,
                    "p_odd": 0.427,
                    "votes_even": 0,
                    "votes_odd": 0,
                    "votes_neutral": 6,
                    "votes_required": 4,
                    "full_ensemble": True,
                },
                "request_identity": {
                    "client_id": private_client_id,
                    "token": "MUST_NEVER_BE_EXPORTED",
                },
            }
            registry.sessions[(private_client_id, "R_10")] = session
            report = main._build_local_diagnostics_report(registry)
            encoded = json.dumps(report, ensure_ascii=False)

            self.assertTrue(report["available"])
            self.assertEqual(report["symbol"], "R_10")
            self.assertEqual(report["latest_tick"]["digit"], 8)
            self.assertEqual(report["ensemble"]["decision"], "WAIT")
            self.assertEqual(report["ensemble"]["votes_neutral"], 6)
            self.assertNotIn(private_client_id, encoded)
            self.assertNotIn("MUST_NEVER_BE_EXPORTED", encoded)
            self.assertNotIn('"client_id"', encoded)
            self.assertNotIn('"token"', encoded)
            self.assertFalse(report["safety"]["can_place_trades"])
        finally:
            if registry.db is not None:
                registry.db.close()

    def test_local_diagnostics_rejects_non_loopback_request(self):
        request = SimpleNamespace(client=SimpleNamespace(host="192.0.2.20"))
        with self.assertRaises(main.HTTPException) as raised:
            main._require_loopback_diagnostics_request(request)
        self.assertEqual(raised.exception.status_code, 403)

    def test_local_diagnostics_accepts_loopback_and_test_client(self):
        for host in ("127.0.0.1", "::1", "testclient"):
            with self.subTest(host=host):
                request = SimpleNamespace(client=SimpleNamespace(host=host))
                main._require_loopback_diagnostics_request(request)


    def test_termux_diagnostics_exporter_compiles(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "export_termux_diagnostics.py"
        source = script.read_text(encoding="utf-8")
        compile(source, str(script), "exec")


    def test_local_diagnostics_prefers_live_tick_progress_over_recent_empty_state_poll(self):
        registry = main.NeuralRegistry(
            sqlite_path=Path(":memory:"),
            legacy_state_paths=[],
        )
        try:
            empty_recent = main.NeuralSession("client-empty-poll", "R_10")
            empty_recent.updated_at = 999999.0

            progressed = main.NeuralSession("client-live-session", "R_10")
            progressed.updated_at = 1000.0
            progressed.last_seq = 7
            progressed.history.extend([1, 2, 3, 4, 5, 6, 7])
            progressed.last_response = {
                "seq": 7,
                "digit": 8,
                "parity": "EVEN",
                "tick_source": "live_subscription",
                "timestamp_source": "DERIV_LIVE_TICK",
                "deriv_epoch": 1700000007,
                "ensemble": {
                    "decision": "WAIT",
                    "p_even": 0.52,
                    "p_odd": 0.48,
                    "votes_even": 2,
                    "votes_odd": 1,
                    "votes_neutral": 3,
                },
            }
            registry.sessions[("client-empty-poll", "R_10")] = empty_recent
            registry.sessions[("client-live-session", "R_10")] = progressed

            report = main._build_local_diagnostics_report(registry)

            self.assertEqual(report["session"]["last_seq"], 7)
            self.assertEqual(report["latest_tick"]["digit"], 8)
            self.assertEqual(report["progress"]["state"], "LIVE_TICK_PROCESSED")
            self.assertEqual(report["session_selection"]["candidate_sessions"], 2)
            self.assertEqual(report["session_selection"]["sessions_with_live_ticks"], 1)
            self.assertEqual(report["session_selection"]["candidates"][0]["last_seq"], 7)
            self.assertNotIn("client-live-session", json.dumps(report))
            self.assertNotIn("client-empty-poll", json.dumps(report))
        finally:
            if registry.db is not None:
                registry.db.close()

    def test_local_diagnostics_explains_seeded_history_waiting_for_first_live_tick(self):
        registry = main.NeuralRegistry(
            sqlite_path=Path(":memory:"),
            legacy_state_paths=[],
        )
        try:
            seeded = main.NeuralSession("client-seeded-session", "R_10")
            seeded.history.extend([0, 1, 2, 3, 4] * 20)
            seeded.ensemble_n = 270
            seeded.last_seq = 0
            seeded.updated_at = 1000.0
            registry.sessions[("client-seeded-session", "R_10")] = seeded

            report = main._build_local_diagnostics_report(registry)

            self.assertEqual(report["session"]["last_seq"], 0)
            self.assertEqual(report["session"]["history_size"], 100)
            self.assertEqual(report["session"]["forecast_count"], 270)
            self.assertEqual(
                report["progress"]["state"],
                "HISTORY_LOADED_AWAITING_LIVE_TICK",
            )
            self.assertEqual(report["session_selection"]["sessions_with_live_ticks"], 0)
        finally:
            if registry.db is not None:
                registry.db.close()


if __name__ == "__main__":
    unittest.main()
