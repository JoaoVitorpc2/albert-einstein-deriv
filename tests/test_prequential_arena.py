import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prequential_arena import PrequentialArena
import main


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


def deepcopy_agents(rows):
    return [dict(row) for row in rows]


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

    def test_median_vs_mean_comparison_is_paired_and_stays_diagnostic(self):
        arena = PrequentialArena(expected_agent_count=18, qualification_samples=250)
        agents = _agents_18(0.7)
        core_values = [0.51, 0.52, 0.53, 0.54, 0.05, 0.06]
        for index, row in enumerate(item for item in agents if item["group"] == "core"):
            row["p_even"] = core_values[index]
            row["vote"] = "EVEN" if core_values[index] > 0.5 else "ODD"

        arena.stage_forecast(_forecast("median-vs-mean", 1, agents))
        before = arena.snapshot()["core_aggregation_comparison"]
        self.assertEqual(before["samples"], 0)
        self.assertEqual(before["evidence_status"], "INSUFFICIENT_EVIDENCE")

        arena.resolve(observed_seq=2, actual_digit=2)
        after = arena.snapshot()["core_aggregation_comparison"]

        self.assertEqual(after["samples"], 1)
        self.assertAlmostEqual(after["median_brier"], (0.515 - 1.0) ** 2)
        self.assertAlmostEqual(after["mean_brier"], (sum(core_values) / 6.0 - 1.0) ** 2)
        self.assertGreater(after["mean_brier_minus_median_brier"], 0.0)
        self.assertEqual(after["comparison"], "PAIRED_ON_IDENTICAL_TICKS")
        self.assertEqual(after["decision_effect"], "DIAGNOSTIC_ONLY")
        self.assertFalse(after["influence_enabled"])

    def test_median_vs_mean_comparison_reaches_250_paired_oos_samples(self):
        even_patterns = [
            [0.55, 0.56, 0.57, 0.58, 0.01, 0.02],
            [0.70, 0.71, 0.72, 0.73, 0.05, 0.06],
            [0.62, 0.63, 0.64, 0.65, 0.00, 0.01],
            [0.58, 0.59, 0.60, 0.61, 0.02, 0.03],
            [0.68, 0.69, 0.70, 0.71, 0.03, 0.04],
        ]
        odd_patterns = [
            [0.45, 0.44, 0.43, 0.42, 0.99, 0.98],
            [0.30, 0.31, 0.32, 0.33, 0.99, 0.98],
            [0.38, 0.37, 0.36, 0.35, 1.00, 0.99],
            [0.42, 0.41, 0.40, 0.39, 0.98, 0.99],
            [0.32, 0.33, 0.34, 0.35, 0.99, 0.98],
        ]
        records = []
        for index in range(250):
            seq = index * 2 + 1
            is_even = index % 2 == 0
            pattern = (index // 2) % 5
            core_values = (even_patterns if is_even else odd_patterns)[pattern]
            agents = _agents_18(0.7)
            for agent_index, row in enumerate(item for item in agents if item["group"] == "core"):
                row["p_even"] = core_values[agent_index]
                row["vote"] = "EVEN" if core_values[agent_index] > 0.5 else "ODD"
            records.append({
                "forecast_id": f"median-control-{index:04d}",
                "seq": seq,
                "target_seq": seq + 1,
                "actual_digit": 2 if is_even else 3,
                "context_key": "synthetic-paired-control",
                "agent_predictions": deepcopy_agents(agents),
            })
        report = PrequentialArena.replay(records, expected_agent_count=18)
        comparison = report["core_aggregation_comparison"]

        self.assertEqual(comparison["samples"], 250)
        self.assertEqual(comparison["evidence_status"], "MINIMUM_SAMPLES_REACHED")
        self.assertAlmostEqual(comparison["median_accuracy"], 1.0)
        self.assertAlmostEqual(comparison["mean_accuracy"], 0.0)
        self.assertGreater(comparison["mean_brier_minus_median_brier"], 0.0)
        self.assertEqual(comparison["paired_hac_scope"], "latest_250_paired_ticks")
        self.assertEqual(comparison["paired_hac_95_recent"]["method"], "Newey-West HAC (Bartlett)")
        self.assertGreater(comparison["paired_hac_95_recent"]["lower_95"], 0.0)
        self.assertEqual(comparison["paired_evidence_status"], "MEDIAN_LOWER_BRIER_SUPPORTED")
        self.assertFalse(comparison["influence_enabled"])
        self.assertEqual(comparison["decision_effect"], "DIAGNOSTIC_ONLY")

    def test_hac_interval_does_not_claim_evidence_for_zero_variance_differences(self):
        from prequential_arena import _newey_west_mean_interval

        interval = _newey_west_mean_interval([0.125] * 250, max_lag=10)
        self.assertTrue(interval["degenerate_variance"])
        self.assertIsNone(interval["standard_error"])
        self.assertIsNone(interval["lower_95"])
        self.assertIsNone(interval["upper_95"])

    def test_median_vs_mean_comparison_survives_arena_state_round_trip(self):
        arena = PrequentialArena(expected_agent_count=18)
        agents = _agents_18(0.7)
        arena.stage_forecast(_forecast("persist-aggregation", 1, agents))
        arena.resolve(2, 8)
        expected = arena.core_aggregation_report()

        restored = PrequentialArena()
        restored.load_dict(arena.to_dict())

        self.assertEqual(restored.core_aggregation_report(), expected)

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

    def test_begin_sequence_epoch_discards_pending_and_preserves_evidence(self):
        arena = PrequentialArena(expected_agent_count=18)
        arena.stage_forecast(_forecast("epoch-one", 80))
        arena.resolve(observed_seq=81, actual_digit=2)
        arena.stage_forecast(_forecast("epoch-one-pending", 82))

        epoch = arena.begin_sequence_epoch("HISTORICAL_RESYNC")
        self.assertEqual(epoch["sequence_epoch"], 1)
        self.assertEqual(epoch["abandoned_forecast"]["forecast_id"], "epoch-one-pending")
        self.assertEqual(arena.last_forecast_seq, 0)
        self.assertEqual(arena.last_resolved_seq, 0)
        self.assertIsNone(arena.pending)
        self.assertEqual(arena.total_resolved, 1)
        self.assertEqual(arena.total_unpaired, 1)

        restarted = arena.stage_forecast(_forecast("epoch-two", 1))
        self.assertEqual(restarted["status"], "STAGED")
        self.assertEqual(arena.snapshot()["sequence_epoch"], 1)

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



class PrequentialArenaEngineIntegrationTests(unittest.TestCase):
    def test_neural_session_persists_and_restores_arena_pending_forecast(self):
        session = main.NeuralSession(
            "testclient123",
            "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        staged = session.prequential_arena.stage_forecast(_forecast("persist-me", 12))
        self.assertEqual(staged["status"], "STAGED")

        restored = main.NeuralSession.from_state_dict(session.state_dict())
        self.assertEqual(
            restored.prequential_arena.snapshot()["pending_forecast"]["forecast_id"],
            "persist-me",
        )

    def test_neural_session_resync_restarts_arena_sequence_without_erasing_metrics(self):
        session = main.NeuralSession(
            "testclient123", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        session.prequential_arena.stage_forecast(_forecast("before-resync", 77))
        session.prequential_arena.resolve(78, 2)
        session.prequential_arena.stage_forecast(_forecast("interrupted-resync", 79))
        session.last_seq = 79

        session.seed([index % 10 for index in range(30)])

        self.assertEqual(session.last_seq, 0)
        self.assertEqual(session.prequential_arena.last_forecast_seq, 0)
        self.assertEqual(session.prequential_arena.snapshot()["sequence_epoch"], 1)
        self.assertIsNone(session.prequential_arena.pending)
        self.assertEqual(session.prequential_arena.total_resolved, 1)
        self.assertEqual(session.prequential_arena.total_unpaired, 1)

        live = session.process_tick(1, 4)
        self.assertEqual(live["new_forecast"]["prequential_arena_stage"]["status"], "STAGED")
        self.assertEqual(live["prequential_arena"]["pending_forecast"]["seq"], 1)

    def test_registry_rebuilds_chronological_arena_from_persisted_forecasts(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "arena-replay.sqlite3"
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=db_path,
                legacy_state_paths=[],
            )
            columns = (
                "forecast_id, client_id, symbol, seq, created_at, p_even, p_odd, "
                "prediction, modules_json, status, actual_digit, actual_parity, "
                "hit, brier, resolved_at, architecture_version, audit_json, resolved_seq"
            )
            insert = (
                f"INSERT INTO forecasts ({columns}) "
                f"VALUES ({','.join(['?'] * 18)})"
            )
            source_sequences = [1, 2, 1, 2, 3]
            for index, seq in enumerate(source_sequences):
                actual_digit = 2 if index % 2 == 0 else 3
                audit = {
                    "context_key": "R_10|replay-context",
                    "agent_predictions": _agents_18(0.7),
                }
                created_at = float(index + 1)
                row = (
                    f"stored-{index}", "testclient123", "R_10", seq, created_at,
                    0.7, 0.3, "EVEN", "[]", "EVALUATED", actual_digit,
                    "EVEN" if actual_digit % 2 == 0 else "ODD",
                    int(actual_digit % 2 == 0), 0.09, created_at + 0.1,
                    main.ARCHITECTURE_VERSION, json.dumps(audit), seq + 1,
                )
                registry.db.execute(insert, row)
            registry.db.commit()

            first = registry.prequential_arena_replay("testclient123", "R_10", 50)
            second = registry.prequential_arena_replay("testclient123", "R_10", 50)

            self.assertEqual(first["total_resolved"], 5)
            self.assertEqual(first["replay"]["rows_available"], 5)
            self.assertEqual(first["replay"]["valid_snapshots"], 5)
            self.assertEqual(first["replay"]["replay_source"], "persisted_forecasts")
            self.assertEqual(first["replay"]["chronology"], "created_at_ascending_with_source_successor_validation")
            self.assertEqual(first["event_digest"], second["event_digest"])
            self.assertEqual(first["complete_coverage_forecasts"], 5)
            self.assertEqual(first["decision_effect"], "DIAGNOSTIC_ONLY")
            self.assertFalse(first["influence_enabled"])
            registry.db.close()

    def test_arena_staging_failure_cannot_change_the_live_signal(self):
        from unittest.mock import patch

        control = main.NeuralSession(
            "testclient123", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        candidate = main.NeuralSession(
            "testclient123", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        seed_history = [2, 3] * 12 + [2]
        for session in (control, candidate):
            session.history.extend(seed_history)
            session.last_seq = len(seed_history)

        control_result = control.process_tick(26, 4)
        with patch.object(
            candidate.prequential_arena,
            "stage_forecast",
            side_effect=RuntimeError("simulated arena failure"),
        ):
            candidate_result = candidate.process_tick(26, 4)

        self.assertIsNotNone(control_result["new_forecast"])
        self.assertEqual(
            candidate_result["ensemble"]["decision"],
            control_result["ensemble"]["decision"],
        )
        self.assertAlmostEqual(
            candidate_result["ensemble"]["p_even"],
            control_result["ensemble"]["p_even"],
            places=12,
        )
        self.assertEqual(candidate_result["ensemble"]["votes_required"], 4)
        self.assertEqual(
            candidate_result["new_forecast"]["prequential_arena_stage"]["status"],
            "ERROR",
        )
        self.assertEqual(
            candidate_result["prequential_arena"]["decision_effect"],
            "DIAGNOSTIC_ONLY",
        )


if __name__ == "__main__":
    unittest.main()
