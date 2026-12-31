import inspect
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


if __name__ == "__main__":
    unittest.main()
