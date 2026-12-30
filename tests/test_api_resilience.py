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
