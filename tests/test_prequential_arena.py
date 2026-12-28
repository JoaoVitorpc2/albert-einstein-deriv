import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prequential_arena import PrequentialArena


WINDOWS = (10, 25, 50, 75, 100, 1000)


def _agents_18(p_even=0.7):
    return [
        {
            "agent_id": f"{group}:{window}",
            "group": group,
            "window": window,
            "p_even": p_even,
            "vote": "EVEN" if p_even >= 0.5 else "ODD",
        }
        for group in ("core", "direction", "counter")
        for window in WINDOWS
    ]


def _forecast(forecast_id="f-1", seq=1, agents=None, context="R_10|balanced"):
    return {
        "forecast_id": forecast_id,
        "seq": seq,
        "created_at": float(seq),
        "context_key": context,
        "agent_predictions": _agents_18() if agents is None else agents,
    }


class PrequentialArenaTests(unittest.TestCase):
    def test_snapshot_is_frozen_and_not_scored_before_successor(self):
        arena = PrequentialArena()
        agents = _agents_18(0.8)
        original_first = dict(agents[0])
        arena.stage_forecast(_forecast(agents=agents))

        agents[0]["p_even"] = 0.0
        agents.clear()
        agents.append({"agent_id": "injected", "group": "core", "window": 10, "p_even": 1.0})

        before = arena.snapshot()
        self.assertEqual(before["total_resolved"], 0)
        self.assertEqual(before["evaluated_agent_count"], 0)
        self.assertEqual(arena.pending["agents"][0]["p_even"], original_first["p_even"])
        self.assertEqual(arena.pending["agent_count"], 18)

        result = arena.resolve(observed_seq=2, actual_digit=8)
        self.assertEqual(result["status"], "EVALUATED")
        self.assertEqual(result["agent_count"], 18)
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(arena.snapshot()["total_resolved"], 1)

    def test_only_exact_next_tick_can_resolve_a_forecast(self):
        arena = PrequentialArena()
        arena.stage_forecast(_forecast(seq=40))
        result = arena.resolve(observed_seq=42, actual_digit=2)
        self.assertEqual(result["status"], "UNPAIRED")
        self.assertIsNone(arena.pending)
        self.assertEqual(arena.total_resolved, 0)
        self.assertEqual(arena.total_unpaired, 1)
        self.assertEqual(arena.agent_stats, {})

    def test_duplicate_or_non_monotonic_stage_does_not_drop_pending_forecast(self):
        arena = PrequentialArena()
        arena.stage_forecast(_forecast("original", 10))
        duplicate = arena.stage_forecast(_forecast("original", 11))
        self.assertEqual(duplicate["status"], "DUPLICATE")
        rejected = arena.stage_forecast(_forecast("older", 9))
        self.assertEqual(rejected["reason"], "NON_MONOTONIC_FORECAST_SEQUENCE")
        self.assertEqual(arena.pending["forecast_id"], "original")
        self.assertEqual(arena.total_unpaired, 0)

    def test_second_forecast_without_resolving_previous_is_marked_unpaired(self):
        arena = PrequentialArena()
        arena.stage_forecast(_forecast("first", 1))
        arena.stage_forecast(_forecast("second", 3))
        self.assertEqual(arena.total_unpaired, 1)
        self.assertEqual(arena.pending["forecast_id"], "second")

    def test_resolution_is_idempotent_and_resolved_forecast_cannot_be_replayed(self):
        arena = PrequentialArena()
        arena.stage_forecast(_forecast("once", 1))
        first = arena.resolve(observed_seq=2, actual_digit=4)
        self.assertEqual(first["status"], "EVALUATED")
        self.assertIsNone(arena.resolve(observed_seq=2, actual_digit=4))
        repeated = arena.stage_forecast(_forecast("once", 3))
        self.assertEqual(repeated["status"], "DUPLICATE")
        self.assertEqual(arena.total_resolved, 1)
        self.assertEqual(arena.agent_stats["core:10"]["n"], 1)

    def test_gap_discard_does_not_score_the_pending_forecast(self):
        arena = PrequentialArena()
        arena.stage_forecast(_forecast("gap", 5))
        abandoned = arena.discard_pending("SEQUENCE_GAP")
        self.assertEqual(abandoned["reason"], "SEQUENCE_GAP")
        self.assertEqual(arena.total_unpaired, 1)
        self.assertEqual(arena.total_resolved, 0)
        self.assertEqual(arena.agent_stats, {})

    def test_duplicate_agent_ids_and_empty_snapshots_are_rejected(self):
        arena = PrequentialArena()
        duplicated = _agents_18()
        duplicated.append(dict(duplicated[0]))
        result = arena.stage_forecast(_forecast("duplicate-agent", 1, duplicated))
        self.assertEqual(result["reason"], "INVALID_AGENT_SNAPSHOT")
        empty = arena.stage_forecast(_forecast("empty", 2, []))
        self.assertEqual(empty["reason"], "EMPTY_AGENT_SNAPSHOT")
        self.assertEqual(arena.total_staged, 0)

    def test_independent_chronological_scores_qualify_only_after_250_samples(self):
        records = []
        for index in range(250):
            seq = index * 2 + 1
            actual_digit = 2 if index % 2 == 0 else 3
            actual_even = actual_digit % 2 == 0
            good_probability = 0.9 if actual_even else 0.1
            bad_probability = 1.0 - good_probability
            records.append({
                "forecast_id": f"walk-forward-{index:04d}",
                "seq": seq,
                "target_seq": seq + 1,
                "actual_digit": actual_digit,
                "context_key": "R_10|synthetic-regime-A",
                "agent_predictions": [
                    {"agent_id": "core:10", "group": "core", "window": 10, "p_even": good_probability},
                    {"agent_id": "direction:10", "group": "direction", "window": 10, "p_even": bad_probability},
                ],
            })

        report = PrequentialArena.replay(
            records, expected_agent_count=2, qualification_samples=250
        )
        agents = {row["agent_id"]: row for row in report["agents"]}
        good = agents["core:10"]
        bad = agents["direction:10"]

        self.assertEqual(report["total_resolved"], 250)
        self.assertEqual(report["total_unpaired"], 0)
        self.assertEqual(good["samples"], 250)
        self.assertEqual(bad["samples"], 250)
        self.assertAlmostEqual(good["accuracy"], 1.0)
        self.assertAlmostEqual(bad["accuracy"], 0.0)
        self.assertAlmostEqual(good["brier"], 0.01)
        self.assertAlmostEqual(bad["brier"], 0.81)
        self.assertEqual(good["evidence_status"], "INDEPENDENTLY_EVALUATED")
        self.assertEqual(bad["evidence_status"], "INDEPENDENTLY_EVALUATED")
        self.assertEqual(good["influence"], "NOT_GRANTED")
        self.assertFalse(report["influence_enabled"])
        self.assertEqual(report["decision_effect"], "DIAGNOSTIC_ONLY")
        self.assertEqual(report["evaluation_method"], "strict_next_tick_prequential")
        self.assertEqual(report["contexts"][0]["samples"], 250)
        self.assertTrue(all(item["high_confidence_error"] for item in report["error_memory"]))

    def test_replay_digest_is_deterministic_and_out_of_order_input_is_rejected(self):
        records = []
        for index in range(12):
            seq = index * 2 + 1
            digit = 2 if index % 2 == 0 else 3
            probability = 0.9 if digit % 2 == 0 else 0.1
            records.append({
                "forecast_id": f"fixed-id-{index}",
                "seq": seq,
                "target_seq": seq + 1,
                "actual_digit": digit,
                "context_key": "same-context",
                "agent_predictions": [
                    {"agent_id": "core:10", "group": "core", "window": 10, "p_even": probability}
                ],
            })
        first = PrequentialArena.replay(records, expected_agent_count=1)
        second = PrequentialArena.replay(records, expected_agent_count=1)
        self.assertEqual(first["event_digest"], second["event_digest"])
        with self.assertRaises(ValueError):
            PrequentialArena.replay(list(reversed(records)), expected_agent_count=1)

    def test_state_round_trip_preserves_pending_metrics_digest_and_error_order(self):
        arena = PrequentialArena(expected_agent_count=2, qualification_samples=2)
        agent_rows = [
            {"agent_id": "core:10", "group": "core", "window": 10, "p_even": 0.9},
            {"agent_id": "direction:10", "group": "direction", "window": 10, "p_even": 0.1},
        ]
        arena.stage_forecast(_forecast("bad-1", 1, agent_rows))
        arena.resolve(2, 2)
        arena.stage_forecast(_forecast("bad-2", 3, agent_rows))
        arena.resolve(4, 2)
        arena.stage_forecast(_forecast("pending", 5, agent_rows))

        saved = arena.to_dict()
        restored = PrequentialArena()
        restored.load_dict(saved)

        self.assertEqual(restored.snapshot()["pending_forecast"]["forecast_id"], "pending")
        self.assertEqual(restored.event_digest, arena.event_digest)
        self.assertEqual(
            [row["forecast_id"] for row in restored.error_memory],
            [row["forecast_id"] for row in arena.error_memory],
        )
        self.assertEqual(restored.agent_stats["direction:10"]["n"], 2)
        self.assertEqual(restored.context_stats["R_10|balanced|direction:10"]["n"], 2)

    def test_report_never_grants_authority_or_changes_entry_policy(self):
        arena = PrequentialArena()
        report = arena.snapshot()
        self.assertEqual(report["decision_effect"], "DIAGNOSTIC_ONLY")
        self.assertFalse(report["influence_enabled"])
        self.assertEqual(report["expected_agent_count"], 18)
        self.assertEqual(report["qualification_samples"], 250)
        self.assertIn("nao modifica o quorum 4/6", report["note"])


if __name__ == "__main__":
    unittest.main()
