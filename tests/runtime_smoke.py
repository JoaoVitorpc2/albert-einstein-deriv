"""End-to-end ASGI smoke test for the demo-only neural API.

Runs the FastAPI application in-process with synthetic digits. It does not
connect to Deriv, submit proposals, buy contracts, or use account credentials.
"""
from __future__ import annotations

import random
import sys
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run() -> None:
    client_id = "smoke" + uuid.uuid4().hex[:24]
    symbol = "R_10"
    rng = random.Random(20261223)
    history = [rng.randrange(10) for _ in range(360)]

    with TestClient(main.app) as client:
        health_response = client.get("/api/health")
        require(health_response.status_code == 200, "Health endpoint did not return HTTP 200")
        health = health_response.json()
        require(health.get("status") == "ok", "Health endpoint status is not ok")
        require(health.get("mode") == "demo-only", "Application is not locked to demo mode")
        require(health.get("majority_votes_required") == 4, "Main 4/6 quorum changed")
        require(
            "conservative-expected-value-diagnostics" in health.get("intelligence_modules", []),
            "Expected-value module missing from health report",
        )

        seed_response = client.post(
            "/api/neural/seed",
            json={"client_id": client_id, "symbol": symbol, "digits": history},
        )
        require(seed_response.status_code == 200, f"Seed failed: {seed_response.text[:500]}")
        seed = seed_response.json()
        require(seed.get("history_size") == len(history), "Seed did not load the full synthetic history")
        time_machine = seed.get("time_machine") or {}
        require(time_machine.get("test_forecasts", 0) > 0, "Walk-forward replay produced no OOS forecasts")
        intelligence = seed.get("intelligence") or {}
        replay = intelligence.get("historical_replay") or {}
        require(bool(replay), "Historical replay diagnostics were not restored in the initial API response")
        contribution = replay.get("contribution") or {}
        require(
            contribution.get("reconstruction_status") == "MATCHED",
            "OOS ablation did not exactly reconstruct the historical ensemble: "
            + str(contribution.get("reconstruction_status")),
        )
        require(
            contribution.get("reconstruction_max_abs_error", 1.0) <= 1e-6,
            "Historical ensemble reconstruction error exceeded 1e-6",
        )

        latest = None
        live_digits = [rng.randrange(10) for _ in range(16)]
        for seq, digit in enumerate(live_digits, start=1):
            response = client.post(
                "/api/neural/tick",
                json={
                    "client_id": client_id, "symbol": symbol, "seq": seq, "digit": digit,
                    "deriv_epoch": 1_800_000_000 + (seq * 2),
                    "deriv_tick_id": f"{symbol}:{1_800_000_000 + (seq * 2)}",
                    "deriv_tick_source": "live_subscription",
                    "deriv_tick_interval_ms": 2000.0,
                },
            )
            require(response.status_code == 200, f"Tick {seq} failed: {response.text[:500]}")
            latest = response.json()
            ensemble = latest.get("ensemble") or {}
            p_even = ensemble.get("p_even")
            p_odd = ensemble.get("p_odd")
            require(isinstance(p_even, (int, float)), f"Tick {seq} has no numeric p_even")
            require(isinstance(p_odd, (int, float)), f"Tick {seq} has no numeric p_odd")
            require(0.0 <= p_even <= 1.0 and 0.0 <= p_odd <= 1.0, f"Tick {seq} probability out of bounds")
            require(abs((p_even + p_odd) - 1.0) <= 1e-9, f"Tick {seq} probabilities do not sum to 1")
            require(ensemble.get("decision") in ("EVEN", "ODD", "WAIT"), f"Tick {seq} returned an invalid decision")
            require(ensemble.get("votes_required") == 4, f"Tick {seq} changed the 4/6 quorum")
            require("intelligence" in latest, f"Tick {seq} omitted Supervisor Einstein diagnostics")

        require(latest is not None, "No live synthetic ticks were processed")
        state_response = client.post(
            "/api/neural/state",
            json={"client_id": client_id, "symbol": symbol},
        )
        require(state_response.status_code == 200, f"State endpoint failed: {state_response.text[:500]}")
        state = state_response.json()
        require(state.get("history_size") >= len(history), "Live tick history was not retained")
        require("intelligence" in state, "Restored state omitted Supervisor Einstein")

        audit_response = client.post(
            "/api/neural/audit",
            json={"client_id": client_id, "symbol": symbol},
        )
        require(audit_response.status_code == 200, f"Audit endpoint failed: {audit_response.text[:500]}")
        require("intelligence" in audit_response.json(), "Audit endpoint omitted Supervisor Einstein")

        duplicate_response = client.post(
            "/api/neural/tick",
            json={
                "client_id": client_id,
                "symbol": symbol,
                "seq": len(live_digits),
                "digit": live_digits[-1],
                "deriv_epoch": 1_800_000_000 + (len(live_digits) * 2),
                "deriv_tick_id": f"{symbol}:{1_800_000_000 + (len(live_digits) * 2)}",
                "deriv_tick_source": "live_subscription",
                "deriv_tick_interval_ms": 2000.0,
            },
        )
        require(duplicate_response.status_code == 200, "Duplicate tick retry failed")
        require(duplicate_response.json().get("duplicate") is True, "Duplicate tick was not idempotent")

        invalid_response = client.post(
            "/api/neural/tick",
            json={"client_id": client_id, "symbol": symbol, "seq": 999, "digit": 10},
        )
        require(invalid_response.status_code == 422, "Invalid digit was not rejected by request validation")

        print("RUNTIME_SMOKE=PASS")
        print("mode=demo-only")
        print(f"history_ticks={len(history)}")
        print(f"oos_forecasts={time_machine.get('test_forecasts')}")
        print(f"oos_ablation_reconstruction={contribution.get('reconstruction_status')}")
        print(f"live_synthetic_ticks={len(live_digits)}")
        print(f"last_decision={(latest.get('ensemble') or {}).get('decision')}")
        print(f"last_probability_even={(latest.get('ensemble') or {}).get('p_even'):.6f}")
        print(f"history_after_live={state.get('history_size')}")
        print("duplicate_tick=IDEMPOTENT")
        print("invalid_digit=REJECTED")
        print("deriv_connection=NOT_USED")
        print("orders_submitted=0")


if __name__ == "__main__":
    run()
