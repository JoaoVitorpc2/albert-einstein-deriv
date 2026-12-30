import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class EinsteinEngineTests(unittest.TestCase):
    def setUp(self):
        self.client_id = "testclient123"
        self.symbol = "R_10"


    def test_baseline_agent_weights_stay_equal_despite_recent_skill_streaks(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": 0.8 - index * 0.1,
                "brier": 0.01 if index == 0 else 0.90,
                "recent_n": 250,
            }
            for index, window in enumerate(main.WINDOWS)
        ]
        weights = session._ensemble_weights(modules)
        self.assertEqual(len(weights), 6)
        for weight in weights:
            self.assertAlmostEqual(weight, 1.0 / 6.0, places=12)

    def test_model_baseline_uses_median_even_when_two_extremes_pull_the_mean_opposite(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        probabilities = [0.51, 0.52, 0.53, 0.54, 0.05, 0.06]
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": probability,
                "vote": "EVEN" if probability > 0.5 else "ODD",
                "brier": None,
                "recent_n": 0,
            }
            for window, probability in zip(main.WINDOWS, probabilities)
        ]
        shadow = {
            "direction": {"active": 0, "votes_even": 0, "votes_odd": 0, "mean_p_even": 0.5, "agents": []},
            "counter": {"active": 0, "votes_even": 0, "votes_odd": 0, "mean_p_even": 0.5, "agents": []},
        }

        result = session._predict_ensemble(modules, shadow)

        self.assertAlmostEqual(result["base_mean_probability_even"], sum(probabilities) / 6.0)
        self.assertAlmostEqual(result["core_median_probability_even"], 0.515)
        self.assertAlmostEqual(result["professor"]["baseline_p_even"], 0.515)
        self.assertEqual(result["decision"], "EVEN")
        self.assertLess(result["base_mean_probability_even"], 0.5)
        self.assertGreater(result["core_median_probability_even"], 0.5)

    def test_challenger_cannot_reverse_probability_side_of_approved_quorum(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        probabilities = [0.51, 0.52, 0.53, 0.54, 0.05, 0.06]
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": probability,
                "vote": "EVEN" if probability > 0.5 else "ODD",
                "brier": None,
                "recent_n": 0,
            }
            for window, probability in zip(main.WINDOWS, probabilities)
        ]
        direction_agents = [
            {"window": window, "ready": True, "p_even": 0.10, "vote": "ODD"}
            for window in main.WINDOWS
        ]
        counter_agents = [
            {"window": window, "ready": True, "p_even": 0.10, "vote": "ODD"}
            for window in main.WINDOWS
        ]
        shadow = {
            "direction": {"active": 6, "votes_even": 0, "votes_odd": 6, "mean_p_even": 0.10, "agents": direction_agents},
            "counter": {"active": 6, "votes_even": 0, "votes_odd": 6, "mean_p_even": 0.10, "agents": counter_agents},
        }

        result = session._predict_ensemble(modules, shadow)

        self.assertEqual(result["quorum"]["decision"], "EVEN")
        self.assertLess(result["challenger_raw_p_even"], 0.5)
        self.assertTrue(result["challenger_alignment_guard"])
        self.assertAlmostEqual(result["professor"]["challenger_p_even"], 0.515)
        self.assertAlmostEqual(
            result["regime_adaptation"]["base_probability"], 0.515
        )
        self.assertAlmostEqual(
            result["p_even"], result["regime_adaptation"]["adjusted_probability"]
        )
        self.assertGreater(result["p_even"], 0.5)
        self.assertEqual(result["decision"], "EVEN")

    def test_quorum_signal_uses_equal_votes_and_robust_median_not_extreme_probability(self):
        probabilities = [0.10, 0.20, 0.65, 0.66, 0.72, 0.99]
        rows = [
            {
                "ready": True,
                "p_even": probability,
                "vote": "EVEN" if index >= 2 else "ODD",
            }
            for index, probability in enumerate(probabilities)
        ]
        report = main.NeuralSession._quorum_signal(rows)

        self.assertEqual(report["decision"], "EVEN")
        self.assertEqual(report["votes_even"], 4)
        self.assertEqual(report["votes_odd"], 2)
        self.assertEqual(report["votes_required"], 4)
        self.assertEqual(report["expected_core_agents"], 6)
        self.assertAlmostEqual(report["median_p_even"], (0.65 + 0.66) / 2.0)
        self.assertAlmostEqual(report["vote_share_of_six"], 4.0 / 6.0)
        self.assertGreater(report["median_absolute_deviation"], 0.0)
        self.assertGreater(report["consensus_index"], 0.0)
        self.assertLess(report["consensus_index"], 100.0)
        self.assertFalse(report["index_is_probability"])

        # Uma probabilidade extrema isolada nao toma o lugar da mediana.
        rows[-1]["p_even"] = 1.0
        repeated = main.NeuralSession._quorum_signal(rows)
        self.assertAlmostEqual(repeated["median_p_even"], report["median_p_even"])
        self.assertEqual(repeated["decision"], "EVEN")

    def test_quorum_requires_four_of_six_and_median_direction_confirmation(self):
        split = [
            {"ready": True, "p_even": 0.7 if index < 3 else 0.3,
             "vote": "EVEN" if index < 3 else "ODD"}
            for index in range(6)
        ]
        no_quorum = main.NeuralSession._quorum_signal(split)
        self.assertEqual(no_quorum["decision"], "WAIT")
        self.assertEqual(no_quorum["consensus_level"], "NO_QUORUM")

        inconsistent = [
            {"ready": True, "p_even": 0.3, "vote": "EVEN"}
            for _ in range(4)
        ] + [
            {"ready": True, "p_even": 0.8, "vote": "ODD"}
            for _ in range(2)
        ]
        confirmation = main.NeuralSession._quorum_signal(inconsistent)
        self.assertEqual(confirmation["decision"], "WAIT")
        self.assertEqual(confirmation["votes_even"], 4)

    def test_contextual_bandit_is_diagnostic_and_cannot_veto_approved_quorum(self):
        from unittest.mock import patch

        session = main.NeuralSession(self.client_id, self.symbol)
        session.contextual_bandit.n = main.ContextualBandit.MIN_SAMPLES + 10
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": 0.68 if index < 4 else 0.32,
                "vote": "EVEN" if index < 4 else "ODD",
                "brier": None,
                "recent_n": 0,
            }
            for index, window in enumerate(main.WINDOWS)
        ]
        shadow = {
            "direction": {"active": 6, "votes_even": 3, "votes_odd": 3,
                          "mean_p_even": 0.5, "agents": []},
            "counter": {"active": 6, "votes_even": 3, "votes_odd": 3,
                        "mean_p_even": 0.5, "agents": []},
        }
        adverse_bandit_values = {"EVEN": -1.0, "ODD": 2.0, "WAIT": 3.0}
        with patch.object(
            session.contextual_bandit, "values", return_value=adverse_bandit_values
        ):
            result = session._predict_ensemble(modules, shadow)

        self.assertEqual(result["decision"], "EVEN")
        self.assertEqual(result["quorum"]["decision"], "EVEN")
        self.assertEqual(result["votes_even"], 4)
        self.assertEqual(result["votes_odd"], 2)
        self.assertEqual(result["bandit"]["diagnostic_recommendation"], "WAIT")
        self.assertFalse(result["bandit"]["can_override_quorum"])
        self.assertIsNone(result["bandit"]["veto_reason"])

    def test_ev_reference_cache_reuses_same_confidence_bucket_and_refreshes_after_five_results(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        session.ev_evidence_loaded = True
        for index in range(120):
            session.ev_evidence_rows.append({
                "decision": "EVEN",
                "prediction": "EVEN",
                "decision_probability": 0.75,
                "p_even": 0.75,
                "actual_parity": "EVEN" if index % 5 else "ODD",
                "brier": 0.0625 if index % 5 else 0.5625,
            })
        session.ev_evidence_revision = len(session.ev_evidence_rows)
        original = main.expected_value_reference
        from unittest.mock import patch
        with patch("main.expected_value_reference", wraps=original) as mocked:
            first = session._live_ev_reference(0.750, "EVEN")
            second = session._live_ev_reference(0.752, "EVEN")
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(second["cache_status"], "HIT")
            self.assertEqual(first["samples"], second["samples"])
            session.ev_evidence_revision += main.EV_REFERENCE_REFRESH_EVERY
            third = session._live_ev_reference(0.752, "EVEN")
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(third["cache_status"], "REFRESHED")

    def test_registry_hydrates_only_current_architecture_resolved_directional_forecasts(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(directory) / "ev-evidence.sqlite3",
                legacy_state_paths=[],
            )
            columns = (
                "forecast_id, client_id, symbol, seq, created_at, p_even, p_odd, "
                "prediction, modules_json, audit_json, status, actual_digit, "
                "actual_parity, hit, brier, resolved_at, architecture_version"
            )
            insert = f"INSERT INTO forecasts ({columns}) VALUES ({','.join(['?'] * 17)})"
            rows = [
                ("good-even", self.client_id, self.symbol, 1, 1.0, 0.8, 0.2, "EVEN", "[]", "{}", "EVALUATED", 2, "EVEN", 1, 0.04, 2.0, main.ARCHITECTURE_VERSION),
                ("good-odd", self.client_id, self.symbol, 2, 2.0, 0.2, 0.8, "ODD", "[]", "{}", "EVALUATED", 3, "ODD", 1, 0.04, 3.0, main.ARCHITECTURE_VERSION),
                ("wait-row", self.client_id, self.symbol, 3, 3.0, 0.5, 0.5, "WAIT", "[]", "{}", "EVALUATED", 4, "EVEN", 0, 0.25, 4.0, main.ARCHITECTURE_VERSION),
                ("old-arch", self.client_id, self.symbol, 4, 4.0, 0.8, 0.2, "EVEN", "[]", "{}", "EVALUATED", 2, "EVEN", 1, 0.04, 5.0, main.ARCHITECTURE_VERSION - 1),
                ("other-symbol", self.client_id, "R_25", 5, 5.0, 0.8, 0.2, "EVEN", "[]", "{}", "EVALUATED", 2, "EVEN", 1, 0.04, 6.0, main.ARCHITECTURE_VERSION),
            ]
            for row in rows:
                registry.db.execute(insert, row)
            registry.db.commit()
            session = registry.get(self.client_id, self.symbol)
            self.assertEqual(len(session.ev_evidence_rows), 2)
            self.assertEqual(session.ev_evidence_source, "sqlite_prequential_archive")
            self.assertAlmostEqual(session.ev_evidence_rows[0]["decision_probability"], 0.8)
            self.assertAlmostEqual(session.ev_evidence_rows[1]["decision_probability"], 0.8)
            registry.db.close()

    def test_seeded_walk_forward_feedback_initializes_ev_archive_for_new_session(self):
        digits = [((index % 2) * 2) for index in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        seed_result = session.seed(digits)
        self.assertTrue(session.ev_evidence_loaded)
        self.assertGreater(len(session.ev_evidence_rows), 0)
        self.assertEqual(session.ev_evidence_source, "walk_forward_prequential_seed")
        self.assertEqual(session.ev_evidence_revision, len(session.ev_evidence_rows))
        self.assertEqual(seed_result["digit_statistician"]["history_samples"], 600)
        self.assertEqual(len(seed_result["digit_statistician"]["windows"]), 6)
        self.assertEqual(session.digit_statistician_report["history_samples"], 600)
        self.assertEqual(
            session.auditor.snapshot()["digit_statistician"]["history_samples"],
            600,
        )

    def test_replay_defers_full_supervisor_until_oos_block_is_complete(self):
        session = main.NeuralSession(
            self.client_id, self.symbol,
            enable_shadow=True,
            enable_intelligence_monitor=False,
        )
        result = session.process_tick(1, 2)
        self.assertEqual(result["intelligence"]["status"], "DEFERRED_REPLAY_DIAGNOSTIC")
        self.assertFalse(session.enable_intelligence_monitor)

    def test_time_machine_is_diagnostic_only_and_never_blocks_entries(self):
        self.assertTrue(main._time_machine_trade_gate(None)[0])
        self.assertTrue(main._time_machine_trade_gate({})[0])
        poor_report = {
            "passed": False,
            "validates_active_model": False,
            "test_forecasts": 0,
            "test_brier": 1.0,
            "wilson_lower_95": 0.0,
        }
        allowed, reason = main._time_machine_trade_gate(poor_report)
        self.assertTrue(allowed)
        self.assertIn("diagnóstico", reason)

    def test_time_machine_replay_does_not_use_brier_wilson_or_250_sample_gate(self):
        digits = [
            (index % 2) * 2 + (0 if index % 2 == 0 else 1)
            for index in range(600)
        ]
        session = main.NeuralSession(self.client_id, self.symbol)
        report = session.seed(digits)["time_machine"]
        self.assertTrue(report["passed"])
        self.assertGreater(report["test_forecasts"], 0)
        self.assertGreater(report["intelligence"]["contribution"]["reconstruction_samples"], 0)
        self.assertEqual(report["intelligence"]["contribution"]["reconstruction_status"], "MATCHED")
        self.assertLessEqual(report["intelligence"]["contribution"]["reconstruction_max_abs_error"], 1e-6)
        self.assertNotIn("test_brier", report)
        self.assertNotIn("wilson_lower_95", report)
        self.assertNotIn("minimum_test_forecasts", report)
        self.assertNotIn("minimum_decisive_forecasts", report)

    def test_live_time_machine_reports_from_first_resolved_forecast(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        session.ensemble_rolling.append({
            "hit": 1.0,
            "brier": 0.09,
            "p_even": 0.70,
            "actual_parity": "EVEN",
            "decision": "EVEN",
            "decision_hit": 1.0,
        })
        session._refresh_live_validation()

        report = session.time_machine_report
        self.assertEqual(report["method"], "live_prequential_monitor")
        self.assertEqual(report["test_forecasts"], 1)
        self.assertAlmostEqual(report["test_accuracy"], 1.0)
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "MONITORING")
        self.assertNotIn("test_brier", report)
        self.assertNotIn("wilson_lower_95", report)
        self.assertTrue(main._time_machine_trade_gate(report)[0])

    def test_reseeded_existing_weights_keep_live_model_and_time_machine_is_diagnostic(self):
        digits = [
            (index % 2) * 2 + (0 if index % 2 == 0 else 1)
            for index in range(600)
        ]
        session = main.NeuralSession(self.client_id, self.symbol)
        first_seed = session.seed(digits)
        self.assertTrue(first_seed["time_machine"]["passed"])
        self.assertTrue(first_seed["time_machine"]["validates_active_model"])

        second_seed = session.seed(digits)
        self.assertTrue(second_seed["time_machine"]["passed"])
        self.assertFalse(second_seed["time_machine"]["validates_active_model"])
        preserved_oos_samples = len(session.ensemble_rolling)
        self.assertGreater(preserved_oos_samples, 0)

        result = session.process_tick(1, 0)
        self.assertEqual(len(session.ensemble_rolling), preserved_oos_samples)
        self.assertTrue(result["eligible_for_demo_trade"])
        self.assertNotIn("EV Gate", result["trade_block_reason"])
        self.assertIn("diagnósticos, não vetos", result["trade_block_reason"])
        self.assertFalse(result["statistical_diagnostics_can_veto"])
        self.assertEqual(
            result["ev_evidence_ready"],
            result["intelligence"].get("ev_reference", {}).get("ready") is True,
        )
        self.assertTrue(main._time_machine_trade_gate(second_seed["time_machine"])[0])

    def test_short_history_does_not_relabel_training_rows_as_live_oos(self):
        rng = random.Random(811)
        digits = [rng.randrange(10) for _ in range(500)]
        session = main.NeuralSession(self.client_id, self.symbol)
        seed_info = session.seed(digits)
        self.assertTrue(seed_info["time_machine"]["passed"])
        self.assertGreater(seed_info["time_machine"]["test_forecasts"], 0)
        self.assertLess(seed_info["time_machine"]["test_forecasts"], 250)
        self.assertNotIn("test_brier", seed_info["time_machine"])
        self.assertNotIn("wilson_lower_95", seed_info["time_machine"])
        self.assertEqual(
            len(session.ensemble_rolling),
            min(seed_info["time_machine"]["test_forecasts"], main.ROLLING_SIZE),
        )
        self.assertTrue(all(row.get("actual_parity") in ("EVEN", "ODD") for row in session.ensemble_rolling))
        self.assertTrue(all(len(row.get("agent_predictions", [])) >= 6 for row in session.ensemble_rolling))

        for seq in range(1, 252):
            session.process_tick(seq, rng.randrange(10))

        report = session.time_machine_report
        self.assertEqual(report["method"], "live_prequential_monitor")
        self.assertEqual(report["test_forecasts"], 250)
        self.assertTrue(report["validates_active_model"])


    def test_trade_policy_upgrade_preserves_an_explicit_brier_preference(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        state = session.state_dict()
        state["trade_policy_version"] = main.TRADE_POLICY_VERSION - 1
        state["brier_policy_initialized"] = True
        state["require_brier_improvement"] = True

        restored = main.NeuralSession.from_state_dict(state)
        self.assertTrue(restored.brier_policy_initialized)
        self.assertTrue(restored.require_brier_improvement)

        state["brier_policy_initialized"] = False
        state["require_brier_improvement"] = True
        restored_default = main.NeuralSession.from_state_dict(state)
        self.assertFalse(restored_default.brier_policy_initialized)
        self.assertFalse(restored_default.require_brier_improvement)

    def test_process_tick_eligibility_uses_quorum_without_ev_brier_or_50_sample_gate(self):
        from unittest.mock import patch

        session = main.NeuralSession(
            self.client_id, self.symbol,
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        session.require_brier_improvement = True
        session.brier_policy_initialized = True

        agent_predictions = [
            {
                "agent_id": f"{group}:{window}",
                "group": group,
                "window": window,
                "p_even": 0.75,
                "vote": "EVEN",
            }
            for group in ("core", "direction", "counter")
            for window in main.WINDOWS
        ]
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": 0.75,
                "p_odd": 0.25,
                "vote": "EVEN",
                "samples": 0,
                "ensemble_weight": 1.0 / 6.0,
                "specialization": "test",
                "feature_scales": [],
            }
            for window in main.WINDOWS
        ]
        shadow = {
            "direction": {"agents": [], "active": 6, "mean_p_even": 0.5,
                          "votes_even": 3, "votes_odd": 3, "votes_neutral": 0},
            "counter": {"agents": [], "active": 6, "mean_p_even": 0.5,
                        "votes_even": 3, "votes_odd": 3, "votes_neutral": 0},
            "comparison": {"alignment": "NEUTRAL", "consensus": "WAIT"},
        }
        ensemble = {
            "p_even": 0.75,
            "p_odd": 0.25,
            "confidence": 0.75,
            "decision": "EVEN",
            "votes_even": 4,
            "votes_odd": 2,
            "votes_neutral": 0,
            "votes_required": 4,
            "vote_agreement": 4.0 / 6.0,
            "decision_probability": 0.75,
            "active_windows": 6,
            "full_ensemble": True,
            "weights": {str(window): 1.0 / 6.0 for window in main.WINDOWS},
            "professor": {
                "context_key": "test-context",
                "agent_predictions": agent_predictions,
                "baseline_p_even": 0.75,
                "challenger_p_even": 0.76,
                "agent_weights": {},
                "active_model": "baseline",
            },
            "digit_analyst": {"forecast": {"combined_p_even": 0.75}},
            "digit_statistician": {},
        }

        with (
            patch.object(session, "_module_predictions", return_value=modules),
            patch.object(session, "_shadow_predictions", return_value=shadow),
            patch.object(session, "_predict_ensemble", return_value=ensemble),
            patch.object(session, "_math_guard", return_value=True),
            patch.object(
                session, "_live_intelligence_report",
                return_value={"ev_reference": {"ready": False, "reason": "sem evidência"}},
            ),
        ):
            result = session.process_tick(1, 2)

        self.assertEqual(session.ensemble_n, 0)
        self.assertTrue(result["math_guard"]["ok"])
        self.assertEqual(result["ensemble"]["decision"], "EVEN")
        self.assertTrue(result["eligible_for_demo_trade"])
        self.assertFalse(result["ev_evidence_ready"])
        self.assertTrue(result["statistical_diagnostics_can_veto"] is False)
        self.assertIn("Previsão final disponível: PAR", result["trade_block_reason"])
        self.assertNotIn("EV Gate", result["trade_block_reason"])

    def test_invalid_deriv_cadence_discards_forecast_and_clears_pending_agents(self):
        from unittest.mock import patch

        # Deriv epochs have one-second resolution and synthetic indices do not
        # guarantee a fixed 2-second cadence. Validate measured intervals, not a
        # hard-coded interval; reject only missing, non-positive or non-finite data.
        for interval in (0.001, 1.0, 1000.0, 1999.0, 2000.0, 2001.0, 3000.0):
            self.assertTrue(main._is_valid_deriv_tick_interval(interval))
        for interval in (None, 0.0, -1.0, float("nan"), float("inf")):
            self.assertFalse(main._is_valid_deriv_tick_interval(interval))

        session = main.NeuralSession(
            self.client_id, self.symbol,
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        agent_predictions = [
            {
                "agent_id": f"{group}:{window}",
                "group": group,
                "window": window,
                "p_even": 0.75,
                "vote": "EVEN",
            }
            for group in ("core", "direction", "counter")
            for window in main.WINDOWS
        ]
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": 0.75,
                "p_odd": 0.25,
                "vote": "EVEN",
                "samples": 0,
                "ensemble_weight": 1.0 / 6.0,
                "specialization": "test",
                "feature_scales": [],
            }
            for window in main.WINDOWS
        ]
        shadow = {
            "direction": {"agents": [], "active": 6, "mean_p_even": 0.5,
                          "votes_even": 3, "votes_odd": 3, "votes_neutral": 0},
            "counter": {"agents": [], "active": 6, "mean_p_even": 0.5,
                        "votes_even": 3, "votes_odd": 3, "votes_neutral": 0},
            "comparison": {"alignment": "NEUTRAL", "consensus": "WAIT"},
        }
        ensemble = {
            "p_even": 0.75,
            "p_odd": 0.25,
            "confidence": 0.75,
            "decision": "EVEN",
            "votes_even": 4,
            "votes_odd": 2,
            "votes_neutral": 0,
            "votes_required": 4,
            "vote_agreement": 4.0 / 6.0,
            "decision_probability": 0.75,
            "active_windows": 6,
            "full_ensemble": True,
            "weights": {str(window): 1.0 / 6.0 for window in main.WINDOWS},
            "professor": {
                "context_key": "cadence-test",
                "agent_predictions": agent_predictions,
                "baseline_p_even": 0.75,
                "challenger_p_even": 0.76,
                "agent_weights": {},
                "active_model": "baseline",
            },
            "digit_analyst": {"forecast": {"combined_p_even": 0.75}},
            "digit_statistician": {},
        }

        def stage_core():
            for model in session.models.values():
                model.pending = {"staged": True}
            return modules

        def stage_shadow():
            for group in session.shadow_models.values():
                for model in group.values():
                    model.pending = {"staged": True}
            return shadow

        def predict(*_args, **_kwargs):
            session.council.pending = {"staged": True}
            return ensemble

        with (
            patch.object(session, "_module_predictions", side_effect=stage_core),
            patch.object(session, "_shadow_predictions", side_effect=stage_shadow),
            patch.object(session, "_predict_ensemble", side_effect=predict),
            patch.object(session, "_math_guard", return_value=True),
            patch.object(
                session, "_live_intelligence_report",
                return_value={"ev_reference": {"ready": False, "reason": "sem evidência"}},
            ),
        ):
            result = session.process_tick(1, 2, allow_forecast=False)

        self.assertFalse(result["cadence_valid"])
        self.assertIsNone(result["new_forecast"])
        self.assertFalse(result["eligible_for_demo_trade"])
        self.assertIsNone(session.ensemble_pending)
        self.assertIsNone(session.council.pending)
        self.assertTrue(all(model.pending is None for model in session.models.values()))
        self.assertTrue(
            all(model.pending is None
                for group in session.shadow_models.values()
                for model in group.values())
        )

    def test_trade_block_reason_has_no_statistical_warmup_or_brier_or_ev_veto(self):
        base = dict(
            math_ok=True, tick_gaps=0, full_ensemble=True,
            decision="EVEN",
            votes_even=4, votes_odd=2, votes_required=4,
        )
        reason = main._trade_block_reason(**base)
        self.assertIn("Previsão final disponível: PAR", reason)
        self.assertIn("diagnósticos, não vetos", reason)
        self.assertIn("Brier, Máquina do Tempo e Arena são diagnósticos, não vetos", reason)
        self.assertNotIn("EV Gate", reason)

        base["decision"] = "WAIT"
        wait_reason = main._trade_block_reason(**base)
        self.assertIn("Previsão aguardando consenso", wait_reason)

        base["math_ok"] = False
        math_reason = main._trade_block_reason(**base)
        self.assertIn("Validador matemático", math_reason)

        base["math_ok"] = True
        base["tick_gaps"] = 1
        gap_reason = main._trade_block_reason(**base)
        self.assertIn("ticks ausentes", gap_reason)


    def test_feature_vectors_accept_progressive_long_context(self):
        history = [i % 10 for i in range(main.MIN_HISTORY_CONTEXT)]
        for window in main.WINDOWS:
            vector = main._feature_vector(history, window)
            self.assertEqual(len(vector), main.FEATURE_COUNT)
            self.assertTrue(all(main._is_finite_number(value) for value in vector))

    def test_full_ensemble_starts_with_25_ticks_of_context(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        session.history.extend(i % 10 for i in range(25))
        modules = session._module_predictions()
        self.assertEqual(len(modules), len(main.WINDOWS))
        self.assertTrue(all(item["ready"] for item in modules))

    def test_time_machine_uses_temporal_holdout_and_can_detect_learnable_pattern(self):
        rng = random.Random(71)
        digits = [
            rng.choice([0, 2, 4, 6, 8]) if index % 2 == 0
            else rng.choice([1, 3, 5, 7, 9])
            for index in range(600)
        ]
        session = main.NeuralSession(self.client_id, self.symbol)
        seed_info = session.seed(digits)
        report = seed_info["time_machine"]
        self.assertEqual(report["method"], "walk_forward_prequential")
        self.assertEqual(report["replay_ticks"], 600)
        self.assertGreaterEqual(
            report["training_ticks"],
            main.MIN_HISTORY_CONTEXT + main.TIME_MACHINE_MIN_TRAIN_FEEDBACK,
        )
        self.assertGreaterEqual(report["test_forecasts"], 250)
        self.assertTrue(report["passed"])
        self.assertTrue(report["validates_active_model"])
        self.assertEqual(session.time_machine_report["validation_scope"], "walk_forward_adopted_as_active_model")
        self.assertGreater(len(session.ensemble_rolling), 0)
        self.assertGreater(report["intelligence"]["contribution"]["samples"], 0)
        self.assertIn("digit_analyst", report)
        self.assertEqual(report["digit_analyst"]["samples"], report["test_forecasts"])
        self.assertEqual(report["digit_analyst"]["minimum_samples"], 250)
        self.assertEqual(len(session.history), 600)
        self.assertIsNone(session.ensemble_pending)
        self.assertIsNone(session.council.pending)

    def test_random_fixture_is_diagnostic_and_never_statistically_blocks_trade(self):
        rng = random.Random(123)
        digits = [rng.randrange(10) for _ in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        result = session.seed(digits)
        report = result["time_machine"]
        self.assertGreater(report["test_forecasts"], 0)
        self.assertTrue(report["passed"])
        self.assertNotIn("test_brier", report)
        self.assertNotIn("wilson_lower_95", report)
        self.assertTrue(report["validates_active_model"])
        self.assertTrue(main._time_machine_trade_gate(report)[0])

    def test_state_round_trip_preserves_council_and_time_machine(self):
        rng = random.Random(9)
        digits = [rng.randrange(10) for _ in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        session.seed(digits)
        restored = main.NeuralSession.from_state_dict(session.state_dict())
        self.assertEqual(restored.council.n, session.council.n)
        self.assertEqual(restored.time_machine_report["method"], "walk_forward_prequential")
        self.assertTrue(restored.time_machine_report["validates_active_model"])
        self.assertNotIn("test_brier", restored.time_machine_report)
        self.assertNotIn("wilson_lower_95", restored.time_machine_report)
        self.assertEqual(restored.digit_analyst.total_evaluated, session.digit_analyst.total_evaluated)
        self.assertEqual(list(restored.digit_analyst.transition_pairs), list(session.digit_analyst.transition_pairs))
        self.assertEqual(len(restored.history), len(session.history))
        self.assertEqual(len(restored.ensemble_rolling), len(session.ensemble_rolling))
        self.assertEqual(
            len(restored.ensemble_rolling[-1].get("agent_predictions", [])),
            len(session.ensemble_rolling[-1].get("agent_predictions", [])),
        )

    def test_shadow_agents_are_diagnostic_and_do_not_change_main_vote_rule(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        rng = random.Random(101)
        result = None
        for seq in range(1, 270):
            result = session.process_tick(seq, rng.randrange(10))
        shadow = result["ensemble"]["shadow"]
        self.assertIn("digit_analyst", result)
        self.assertEqual(result["digit_analyst"]["history_samples"], 269)
        self.assertEqual(result["digit_analyst"]["learning"]["samples"], 259)
        self.assertIn("digit_statistician", result)
        self.assertEqual(result["digit_statistician"]["history_samples"], 269)
        professor_agents = result["ensemble"]["professor"]["agent_predictions"]
        self.assertEqual(len(professor_agents), 19)
        self.assertEqual(professor_agents[-1]["agent_id"], "statistician:0")
        self.assertEqual(result["professor"]["agent_count"], 19)
        statistician_metric = next(
            row for row in result["professor"]["agent_metrics"]
            if row["agent_id"] == "statistician:0"
        )
        self.assertGreater(statistician_metric["samples"], 0)
        self.assertEqual(
            result["professor"]["digit_statistician"]["name"],
            "Digit Statistician",
        )
        self.assertEqual(result["professor"]["digit_statistician"]["decision_effect"], "DIAGNOSTIC_ONLY")
        self.assertEqual(shadow["direction"]["active"], 6)
        self.assertEqual(shadow["counter"]["active"], 6)
        self.assertEqual(
            shadow["direction"]["votes_even"] + shadow["direction"]["votes_odd"] + shadow["direction"]["votes_neutral"],
            6,
        )
        self.assertEqual(
            shadow["counter"]["votes_even"] + shadow["counter"]["votes_odd"] + shadow["counter"]["votes_neutral"],
            6,
        )
        # Os seis originais definem o lado pelo quorum 4/6.
        # Conselho, sombra e bandido nao podem vetar nem inverter o sinal.
        candidate = (
            "EVEN" if result["ensemble"]["votes_even"] >= 4
            else "ODD" if result["ensemble"]["votes_odd"] >= 4
            else "WAIT"
        )
        self.assertEqual(result["ensemble"]["decision"], candidate)
        self.assertEqual(result["ensemble"]["quorum"]["decision"], candidate)
        self.assertFalse(result["ensemble"]["bandit"]["can_override_quorum"])
        self.assertIsNone(result["ensemble"]["bandit"]["veto_reason"])
        self.assertTrue(shadow["comparison"]["diagnostic_only"])
        # Com contexto inicial reduzido, o bandido tambem recebe feedback
        # assim que os 18 agentes originais ficam ativos; isso nao muda o quorum 4/6.
        self.assertGreaterEqual(result["ensemble"]["bandit"]["samples"], 50)

    def test_shadow_group_comparison_distinguishes_convergence_from_equal_margins(self):
        convergent = main.NeuralSession._compare_shadow_groups(
            {"active": 6, "votes_even": 6, "votes_odd": 0},
            {"active": 6, "votes_even": 6, "votes_odd": 0},
        )
        self.assertEqual(convergent["alignment"], "CONVERGENT")
        self.assertEqual(convergent["consensus"], "EVEN")
        self.assertEqual(convergent["agreement_votes"], 12)
        self.assertEqual(convergent["compared_votes"], 12)
        self.assertEqual(convergent["agreement_pct"], 1.0)
        self.assertEqual(convergent["edge_gap"], 0)

        divergent = main.NeuralSession._compare_shadow_groups(
            {"active": 6, "votes_even": 5, "votes_odd": 1},
            {"active": 6, "votes_even": 1, "votes_odd": 5},
        )
        self.assertEqual(divergent["alignment"], "DIVERGENT")
        self.assertEqual(divergent["consensus"], "MIXED")

    def test_contextual_bandit_learns_from_full_counterfactual_feedback(self):
        bandit = main.ContextualBandit()
        context = [0.2] * main.ContextualBandit.CONTEXT_SIZE
        for _ in range(300):
            bandit.update(context, actual_even=True)
        values = bandit.values(context)
        self.assertEqual(bandit.n, 300)
        self.assertGreater(values["EVEN"], values["ODD"])
        self.assertGreaterEqual(values["EVEN"], -1.0)
        restored = main.ContextualBandit()
        restored.load_dict(bandit.to_dict())
        self.assertEqual(restored.n, bandit.n)
        self.assertEqual(restored.values(context), values)

    def test_twelve_agents_contribute_to_combined_probability(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        modules = [
            {"window": w, "ready": True, "p_even": 0.60, "vote": "EVEN" if i < 4 else "ODD",
             "brier": None, "recent_n": 0}
            for i, w in enumerate(main.WINDOWS)
        ]
        direction_agents = [
            {"window": window, "ready": True, "p_even": 0.90, "vote": "EVEN"}
            for window in main.WINDOWS
        ]
        counter_agents = [
            {"window": window, "ready": True, "p_even": 0.90, "vote": "EVEN"}
            for window in main.WINDOWS
        ]
        shadow = {
            "direction": {"active": 6, "votes_even": 6, "votes_odd": 0, "mean_p_even": 0.90, "agents": direction_agents},
            "counter": {"active": 6, "votes_even": 6, "votes_odd": 0, "mean_p_even": 0.90, "agents": counter_agents},
        }
        result = session._predict_ensemble(modules, shadow)
        self.assertAlmostEqual(result["combined_agents_probability_even"], 0.72, places=6)
        self.assertAlmostEqual(result["professor"]["baseline_p_even"], 0.60, places=6)
        self.assertAlmostEqual(result["professor"]["challenger_p_even"], 0.72, places=6)
        self.assertAlmostEqual(
            result["regime_adaptation"]["base_probability"], 0.60, places=12
        )
        self.assertAlmostEqual(
            result["p_even"], result["regime_adaptation"]["adjusted_probability"], places=12
        )
        self.assertNotAlmostEqual(result["p_even"], 0.60, places=6)
        self.assertEqual(result["professor"]["active_model"], "baseline")
        self.assertEqual(result["decision"], "EVEN")
        self.assertEqual(result["shadow_active"], 12)
        self.assertEqual(len(result["rl_context"]), main.ContextualBandit.CONTEXT_SIZE)
        self.assertIn("digit_analyst", result)
        self.assertEqual(result["votes_even"], 4)
        self.assertEqual(result["votes_odd"], 2)

    def test_shadow_agents_drive_ria_overlay_while_challenger_stays_unpromoted(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        session.council.n = main.MIN_EVALUATIONS
        session.council.forward = lambda features: 0.99
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": 0.60,
                "vote": "EVEN" if index < 4 else "ODD",
                "brier": None,
                "recent_n": 0,
            }
            for index, window in enumerate(main.WINDOWS)
        ]
        direction_agents = [
            {"window": window, "ready": True, "p_even": 0.90, "vote": "EVEN"}
            for window in main.WINDOWS
        ]
        counter_agents = [
            {"window": window, "ready": True, "p_even": 0.90, "vote": "EVEN"}
            for window in main.WINDOWS
        ]
        shadow = {
            "direction": {
                "active": 6, "votes_even": 6, "votes_odd": 0,
                "mean_p_even": 0.90, "agents": direction_agents,
            },
            "counter": {
                "active": 6, "votes_even": 6, "votes_odd": 0,
                "mean_p_even": 0.90, "agents": counter_agents,
            },
        }

        result = session._predict_ensemble(modules, shadow)

        self.assertAlmostEqual(result["professor"]["baseline_p_even"], 0.60, places=12)
        self.assertGreater(result["professor"]["challenger_p_even"], 0.60)
        self.assertEqual(result["professor"]["active_model"], "baseline")
        self.assertAlmostEqual(
            result["regime_adaptation"]["base_probability"], 0.60, places=12
        )
        self.assertAlmostEqual(
            result["p_even"], result["regime_adaptation"]["adjusted_probability"], places=12
        )
        self.assertNotAlmostEqual(result["p_even"], 0.60, places=6)
        self.assertAlmostEqual(result["council_weight"], 0.35, places=12)
        self.assertEqual(result["decision"], "EVEN")

    def test_old_mixed_policy_state_resets_challenger_validation_but_preserves_agents_and_arena(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        session.models[10].n = 17
        session.last_seq = 90
        session.ensemble_n = 42
        session.ensemble_correct = 25
        session.ensemble_rolling.append({"hit": 1.0, "brier": 0.04})
        session.ensemble_pending = {"forecast_id": "old-mix-pending", "seq": 90}
        session.last_response = {"ensemble": {"decision": "ODD"}}
        session.auditor.active_model = "challenger"
        session.auditor.total_evaluated = 250
        session.auditor.paired.append({
            "baseline_brier": 0.22,
            "challenger_brier": 0.10,
        })
        session.digit_analyst.transition_pairs.extend([(1, 2), (2, 3)])
        session.digit_analyst.paired.append({
            "base_brier": 0.25,
            "analyst_brier": 0.20,
            "challenger_brier": 0.24,
            "blended_brier": 0.24,
            "actual_digit": 2,
        })
        session.digit_analyst.total_evaluated = 250
        session.digit_analyst.blend_active = True
        session.digit_analyst.pending_forecast = {
            "base_p_even": 0.60,
            "analyst_p_even": 0.70,
            "candidate_p_even": 0.70,
            "combined_p_even": 0.605,
            "candidate_blend_weight": 0.05,
            "blend_weight": 0.05,
            "condition_digit": 2,
        }
        session.time_machine_report = {
            "passed": True,
            "validates_active_model": True,
            "test_forecasts": 300,
            "method": "walk_forward_prequential",
        }
        session.prequential_arena.stage_forecast({
            "forecast_id": "old-mix-pending",
            "seq": 90,
            "context_key": "R_10|old-mix-policy",
            "agent_predictions": [
                {
                    "agent_id": f"{group}:{window}",
                    "group": group,
                    "window": window,
                    "p_even": 0.7,
                    "vote": "EVEN",
                }
                for group in ("core", "direction", "counter")
                for window in main.WINDOWS
            ],
        })
        state = session.state_dict()
        state["ensemble_policy_version"] = main.ENSEMBLE_POLICY_VERSION - 1

        restored = main.NeuralSession.from_state_dict(state)

        self.assertTrue(restored.ensemble_policy_migrated)
        self.assertEqual(restored.ensemble_policy_version, main.ENSEMBLE_POLICY_VERSION)
        self.assertEqual(restored.policy_interrupted_forecast_id, "old-mix-pending")
        self.assertEqual(restored.auditor.active_model, "baseline")
        self.assertEqual(restored.auditor.total_evaluated, 0)
        self.assertEqual(len(restored.auditor.paired), 0)
        self.assertEqual(restored.ensemble_n, 0)
        self.assertEqual(len(restored.ensemble_rolling), 0)
        self.assertIsNone(restored.ensemble_pending)
        self.assertIsNone(restored.last_response)
        self.assertEqual(restored.models[10].n, 17)
        self.assertEqual(restored.prequential_arena.total_staged, 1)
        self.assertEqual(restored.prequential_arena.total_unpaired, 1)
        self.assertIsNone(restored.prequential_arena.pending)
        self.assertEqual(len(restored.digit_analyst.transition_pairs), 2)
        self.assertEqual(len(restored.digit_analyst.paired), 0)
        self.assertEqual(restored.digit_analyst.total_evaluated, 0)
        self.assertFalse(restored.digit_analyst.blend_active)
        self.assertIsNone(restored.digit_analyst.pending_forecast)
        self.assertFalse(restored.time_machine_report["validates_active_model"])
        self.assertEqual(
            restored.time_machine_report["validation_scope"],
            "legacy_ensemble_policy_diagnostic_only",
        )

    def test_shadow_models_survive_state_round_trip(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        rng = random.Random(102)
        for seq in range(1, 270):
            session.process_tick(seq, rng.randrange(10))
        restored = main.NeuralSession.from_state_dict(session.state_dict())
        for group in ("direction", "counter"):
            self.assertEqual(
                restored.shadow_models[group][10].n,
                session.shadow_models[group][10].n,
            )
            self.assertEqual(len(restored.shadow_models[group]), 6)

    def test_duplicate_tick_does_not_double_train(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        rng = random.Random(10)
        for seq in range(1, 270):
            result = session.process_tick(seq, rng.randrange(10))
        before = session.ensemble_n
        duplicate = session.process_tick(269, result["digit"])
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(session.ensemble_n, before)


    def test_sequence_gap_discards_all_pending_feedback_and_does_not_invent_transition(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        rng = random.Random(231)
        for seq in range(1, 280):
            session.process_tick(seq, rng.randrange(10))

        before = {
            "ensemble": session.ensemble_n,
            "analyst": session.digit_analyst.total_evaluated,
            "transitions": len(session.digit_analyst.transition_pairs),
            "core": session.models[10].n,
            "direction": session.shadow_models["direction"][10].n,
            "counter": session.shadow_models["counter"][10].n,
            "council": session.council.n,
        }
        gap_result = session.process_tick(281, rng.randrange(10))

        self.assertEqual(session.ensemble_n, before["ensemble"])
        self.assertEqual(session.digit_analyst.total_evaluated, before["analyst"])
        self.assertEqual(len(session.digit_analyst.transition_pairs), before["transitions"])
        self.assertEqual(session.models[10].n, before["core"])
        self.assertEqual(session.shadow_models["direction"][10].n, before["direction"])
        self.assertEqual(session.shadow_models["counter"][10].n, before["counter"])
        self.assertEqual(session.council.n, before["council"])
        self.assertGreater(gap_result["math_guard"]["tick_gaps"], 0)
        self.assertFalse(gap_result["eligible_for_demo_trade"])

        session.process_tick(282, rng.randrange(10))
        self.assertEqual(len(session.digit_analyst.transition_pairs), before["transitions"] + 1)


    def test_registry_restores_neural_weights_after_database_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "neural.sqlite3"
            first = main.NeuralRegistry(
                database_url="",
                sqlite_path=database_path,
                legacy_state_paths=[],
            )
            session = main.NeuralSession(self.client_id, self.symbol)
            rng = random.Random(2026)
            for seq in range(1, 270):
                session.process_tick(seq, rng.randrange(10))
            first.sessions[(self.client_id, self.symbol)] = session
            self.assertTrue(first._persist_session_state(session))
            expected_main = session.models[10].to_dict()
            expected_direction = session.shadow_models["direction"][10].to_dict()
            expected_counter = session.shadow_models["counter"][10].to_dict()
            expected_bandit = session.contextual_bandit.to_dict()
            expected_digit_analyst = session.digit_analyst.to_dict()
            first.db.close()

            second = main.NeuralRegistry(
                database_url="",
                sqlite_path=database_path,
                legacy_state_paths=[],
            )
            self.assertIn((self.client_id, self.symbol), second.sessions)
            restored = second.sessions[(self.client_id, self.symbol)]
            self.assertEqual(restored.models[10].to_dict(), expected_main)
            self.assertEqual(
                restored.shadow_models["direction"][10].to_dict(),
                expected_direction,
            )
            self.assertEqual(
                restored.shadow_models["counter"][10].to_dict(),
                expected_counter,
            )
            self.assertEqual(restored.contextual_bandit.to_dict(), expected_bandit)
            self.assertEqual(restored.digit_analyst.to_dict(), expected_digit_analyst)
            self.assertEqual(list(restored.history), list(session.history))
            self.assertTrue(second.model_state_saved)
            second.db.close()

    def test_prediction_and_model_state_are_committed_together(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "events.sqlite3"
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=database_path,
                legacy_state_paths=[],
            )
            session = main.NeuralSession(self.client_id, self.symbol)
            forecast = {
                "forecast_id": "forecast-persistence-test",
                "seq": 251,
                "created_at": 123456.0,
                "p_even": 0.6,
                "p_odd": 0.4,
                "prediction": "EVEN",
                "modules": [],
            }
            saved = registry._write_prediction_events(
                self.client_id, self.symbol, None, forecast, session=session
            )
            self.assertTrue(saved)
            forecasts, total = registry.recent_forecasts(
                self.client_id, self.symbol, 10
            )
            self.assertEqual(total, 1)
            self.assertEqual(forecasts[0]["forecast_id"], forecast["forecast_id"])
            state_row = registry.db.execute(
                "SELECT state_json FROM neural_states WHERE client_id=? AND symbol=?",
                (self.client_id, self.symbol),
            ).fetchone()
            self.assertIsNotNone(state_row)
            restored_payload = json.loads(state_row[0])
            self.assertEqual(restored_payload["client_id"], self.client_id)
            self.assertTrue(registry.model_state_saved)
            self.assertTrue(registry.prediction_db_saved)
            registry.db.close()

    def test_registry_persists_trade_audit_and_expected_value(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "trade-audit.sqlite3"
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=database_path,
                legacy_state_paths=[],
            )
            session = registry.get(self.client_id, self.symbol)
            frozen_forecast = {
                "forecast_id": "forecast-audit-1",
                "seq": 40,
                "created_at": 123456.0,
                "p_even": 0.7,
                "p_odd": 0.3,
                "prediction": "EVEN",
                "modules": [],
                "audit": {
                    "context_key": "R_10|balanced|convergent",
                    "votes_even": 5,
                    "votes_odd": 1,
                    "deriv_epoch": 123456.0,
                    "deriv_tick_id": f"{self.symbol}:123456",
                    "tick_source": "live_subscription",
                    "agent_predictions": [],
                },
            }
            self.assertTrue(registry._write_prediction_events(
                self.client_id, self.symbol, None, frozen_forecast, session=session
            ))
            result = registry.record_trade_outcome(
                self.client_id,
                self.symbol,
                "contract-audit-1",
                "forecast-audit-1",
                "EVEN",
                1.0,
                -1.0,
                context_key="R_10|balanced|convergent",
                prediction_probability=0.7,
                ask_price=1.0,
                payout=1.8,
                votes_for=5,
                prediction_epoch=123456.0,
                purchase_epoch=123456.0,
                deriv_tick_id=f"{self.symbol}:123456",
                tick_source="live_subscription",
            )
            self.assertFalse(result["duplicate"])
            self.assertAlmostEqual(result["trade"]["expected_value"], 0.26)
            self.assertAlmostEqual(result["trade"]["trade_brier"], 0.49)
            saved_row = registry.db.execute(
                "SELECT context_key, prediction_probability, ask_price, payout, votes_for, expected_value, trade_brier "
                "FROM trade_outcomes WHERE contract_id=?",
                ("contract-audit-1",),
            ).fetchone()
            self.assertEqual(saved_row[0], "R_10|balanced|convergent")
            self.assertAlmostEqual(saved_row[5], 0.26)
            self.assertAlmostEqual(saved_row[6], 0.49)
            duplicate = registry.record_trade_outcome(
                self.client_id, self.symbol, "contract-audit-1",
                "forecast-audit-1", "EVEN", 1.0, -1.0,
                context_key="R_10|balanced|convergent",
                prediction_probability=0.7, ask_price=1.0, payout=1.8, votes_for=5,
                prediction_epoch=123456.0, purchase_epoch=123456.0,
                deriv_tick_id=f"{self.symbol}:123456", tick_source="live_subscription",
            )
            self.assertTrue(duplicate["duplicate"])
            registry.db.close()

            reopened = main.NeuralRegistry(
                database_url="",
                sqlite_path=database_path,
                legacy_state_paths=[],
            )
            restored = reopened.sessions[(self.client_id, self.symbol)].auditor.snapshot()["trades"]
            self.assertEqual(restored["count"], 1)
            self.assertAlmostEqual(restored["average_expected_value"], 0.26)
            self.assertAlmostEqual(restored["executed_contract_brier"], 0.49)
            self.assertEqual(restored["context_performance"][0]["direction"], "EVEN")
            reopened.db.close()

    def test_settled_trade_scores_frozen_forecast_agents_and_changes_operation_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(directory) / "operation-prequential.sqlite3",
                legacy_state_paths=[],
            )
            agent_predictions = []
            for group in ("core", "direction", "counter"):
                for window in main.WINDOWS:
                    probability = (
                        0.90 if group == "core" and window == 10
                        else 0.10 if group == "core" and window == 25
                        else 0.70
                    )
                    agent_predictions.append({
                        "agent_id": f"{group}:{window}",
                        "group": group,
                        "window": window,
                        "p_even": probability,
                        "vote": "EVEN" if probability > 0.5 else "ODD",
                    })
            session = registry.get(self.client_id, self.symbol)
            forecast_id = "frozen-operation-forecast-1"
            created = {
                "forecast_id": forecast_id,
                "seq": 10,
                "created_at": 123456.0,
                "p_even": 0.80,
                "p_odd": 0.20,
                "prediction": "EVEN",
                "modules": [],
                "audit": {
                    "context_key": "frozen-context",
                    "decision": "EVEN",
                    "p_even": 0.80,
                    "p_odd": 0.20,
                    "votes_even": 5,
                    "votes_odd": 1,
                    "deriv_epoch": 123456.0,
                    "deriv_tick_id": f"{self.symbol}:123456",
                    "tick_source": "live_subscription",
                    "agent_predictions": agent_predictions,
                },
            }
            self.assertTrue(registry._write_prediction_events(
                self.client_id, self.symbol, None, created, session=session
            ))

            result = registry.record_trade_outcome(
                self.client_id,
                self.symbol,
                "contract-operation-prequential-1",
                forecast_id,
                "EVEN",
                1.0,
                0.80,
                context_key="untrusted-client-context",
                prediction_probability=0.01,
                ask_price=1.0,
                payout=1.8,
                votes_for=1,
                prediction_epoch=123456.0,
                purchase_epoch=123456.0,
                deriv_tick_id=f"{self.symbol}:123456",
                tick_source="live_subscription",
            )

            self.assertFalse(result["duplicate"])
            trade = result["trade"]
            self.assertEqual(trade["forecast_snapshot_status"], "FROZEN_SNAPSHOT_CONFIRMED")
            self.assertEqual(trade["context_key"], "frozen-context")
            self.assertAlmostEqual(trade["prediction_probability"], 0.80)
            self.assertAlmostEqual(trade["trade_brier"], 0.04)
            feedback = result["operation_prequential"]
            self.assertEqual(feedback["status"], "SCORED")
            self.assertEqual(feedback["samples"], 18)
            self.assertEqual(feedback["forecast_snapshot_status"], "FROZEN_SNAPSHOT_CONFIRMED")

            auditor = registry.get(self.client_id, self.symbol).auditor
            self.assertEqual(auditor.trade_agent_stats["core:10"]["n"], 1)
            self.assertEqual(auditor.trade_agent_stats["core:25"]["n"], 1)
            self.assertAlmostEqual(auditor.trade_agent_stats["core:10"]["recent"][-1]["brier"], 0.01)
            self.assertAlmostEqual(auditor.trade_agent_stats["core:25"]["recent"][-1]["brier"], 0.81)
            operation_weights = auditor.operation_weight_multipliers()
            self.assertGreater(operation_weights["core:10"], operation_weights["core:25"])
            for group in ("core", "direction", "counter"):
                mean_weight = sum(
                    operation_weights[f"{group}:{window}"] for window in main.WINDOWS
                ) / 6.0
                self.assertAlmostEqual(mean_weight, 1.0, places=10)
                self.assertTrue(all(
                    0.85 <= operation_weights[f"{group}:{window}"] <= 1.15
                    for window in main.WINDOWS
                ))

            saved = registry.db.execute(
                "SELECT operation_prequential_json FROM trade_outcomes WHERE contract_id=?",
                ("contract-operation-prequential-1",),
            ).fetchone()
            saved_feedback = json.loads(saved[0])
            self.assertEqual(saved_feedback["status"], "SCORED")
            self.assertEqual(saved_feedback["forecast_id"], forecast_id)
            trade_summary = registry.get(self.client_id, self.symbol).auditor.snapshot()["trades"]["operation_prequential"]
            self.assertEqual(trade_summary["processed_contracts"], 1)
            self.assertEqual(trade_summary["scored_contracts"], 1)

            duplicate = registry.record_trade_outcome(
                self.client_id, self.symbol, "contract-operation-prequential-1",
                forecast_id, "EVEN", 1.0, 0.80,
            )
            self.assertTrue(duplicate["duplicate"])
            self.assertEqual(duplicate["operation_prequential"]["status"], "SCORED")
            self.assertEqual(duplicate["operation_prequential"]["forecast_id"], forecast_id)
            self.assertEqual(auditor.trade_agent_stats["core:10"]["n"], 1)

            sync = registry.runner_sync_snapshot(self.client_id, self.symbol, 10)
            self.assertEqual(sync["last_seq"], 0)
            self.assertIn("forecast_history", sync)
            self.assertIn("operation_prequential", sync["professor"]["trades"])
            registry.db.close()

            reopened = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(directory) / "operation-prequential.sqlite3",
                legacy_state_paths=[],
            )
            restored = reopened.get(self.client_id, self.symbol).auditor
            self.assertEqual(restored.trade_agent_stats["core:10"]["n"], 1)
            self.assertEqual(restored.operation_feedback_total, 1)
            self.assertEqual(restored.operation_feedback_scored_total, 1)
            self.assertAlmostEqual(
                restored.operation_weight_multipliers()["core:10"],
                operation_weights["core:10"],
            )
            reopened.db.close()

    def test_historical_settlements_are_backfilled_from_frozen_forecast_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "operation-backfill.sqlite3"
            registry = main.NeuralRegistry(
                database_url="", sqlite_path=database_path, legacy_state_paths=[]
            )
            session = registry.get(self.client_id, self.symbol)
            agent_predictions = [
                {
                    "agent_id": f"{group}:{window}",
                    "group": group,
                    "window": window,
                    "p_even": 0.85 if window == 10 else 0.15,
                }
                for group in ("core", "direction", "counter")
                for window in main.WINDOWS
            ]
            forecast = {
                "forecast_id": "forecast-backfill-1",
                "seq": 50,
                "created_at": 123450.0,
                "p_even": 0.85,
                "p_odd": 0.15,
                "prediction": "EVEN",
                "modules": [],
                "audit": {
                    "context_key": "historical-frozen-context",
                    "agent_predictions": agent_predictions,
                },
            }
            self.assertTrue(registry._write_prediction_events(
                self.client_id, self.symbol, None, forecast, session=session
            ))
            registry.db.execute(
                """INSERT INTO trade_outcomes
                   (client_id,symbol,contract_id,forecast_id,direction,stake,profit,outcome,settled_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    self.client_id, self.symbol, "contract-backfill-1",
                    "forecast-backfill-1", "EVEN", 1.0, 0.8, "WIN", 123451.0,
                ),
            )
            registry._upsert_session_state(session)
            registry.db.commit()
            registry.db.close()

            restored_registry = main.NeuralRegistry(
                database_url="", sqlite_path=database_path, legacy_state_paths=[]
            )
            restored = restored_registry.get(self.client_id, self.symbol)
            self.assertEqual(restored.auditor.trade_agent_stats["core:10"]["n"], 1)
            self.assertEqual(restored.auditor.operation_feedback_total, 1)
            self.assertEqual(restored.auditor.operation_feedback_scored_total, 1)
            row = restored_registry.db.execute(
                "SELECT operation_prequential_json FROM trade_outcomes WHERE contract_id=?",
                ("contract-backfill-1",),
            ).fetchone()
            backfilled = json.loads(row[0])
            self.assertEqual(backfilled["status"], "SCORED")
            self.assertEqual(backfilled["forecast_snapshot_status"], "FROZEN_SNAPSHOT_CONFIRMED")
            restored_registry.db.close()

    def test_settled_operation_weights_are_used_in_next_live_ria_forecast(self):
        session = main.NeuralSession(
            "operation-weights-live", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        for group in ("core", "direction", "counter"):
            for window in main.WINDOWS:
                stats = session.auditor.trade_agent_stats[f"{group}:{window}"]
                stats["n"] = 64
                stats["correct"] = 32
                stats["brier_sum"] = 16.0
                stats["log_loss_sum"] = 64.0 * 0.6931471805599453
        session.auditor.trade_agent_stats["core:10"]["brier_sum"] = 1.28
        session.auditor.trade_agent_stats["core:10"]["correct"] = 61
        session.auditor.trade_agent_stats["core:25"]["brier_sum"] = 48.0
        session.auditor.trade_agent_stats["core:25"]["correct"] = 8
        # Isola o canal operacional: o multiplicador de regime/tick fica neutro.
        session.regime_intelligence.adaptive_agent_weight_map = lambda rows=None: {
            f"{group}:{window}": 1.0
            for group in ("core", "direction", "counter")
            for window in main.WINDOWS
        }

        result = None
        for seq in range(1, 31):
            result = session.process_tick(seq, seq % 10)

        self.assertIsNotNone(result)
        adaptation = result["ensemble"]["regime_adaptation"]
        operation_weights = adaptation["operation_weight_multipliers"]
        combined_weights = adaptation["agent_weight_multipliers"]
        self.assertEqual(adaptation["operation_feedback_samples"], 18 * 64)
        self.assertGreater(operation_weights["core:10"], operation_weights["core:25"])
        self.assertGreater(combined_weights["core:10"], combined_weights["core:25"])
        for group in ("core", "direction", "counter"):
            mean_weight = sum(
                combined_weights[f"{group}:{window}"] for window in main.WINDOWS
            ) / 6.0
            self.assertAlmostEqual(mean_weight, 1.0, places=10)
        self.assertEqual(
            result["ensemble"]["decision"],
            result["ensemble"]["quorum"]["decision"],
        )

    def test_runner_event_history_is_append_only_idempotent_and_incremental(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(directory) / "runner-events.sqlite3",
                legacy_state_paths=[],
            )
            events = [
                {
                    "id": seq,
                    "event_id": f"runner-archive:{seq}",
                    "at": 123450.0 + seq,
                    "type": "PREDICTION" if seq == 1 else "TRADE_SETTLED",
                    "message": f"event-{seq}",
                    "details": {"seq": seq},
                }
                for seq in range(1, 4)
            ]
            inserted = registry._persist_runner_event_rows("runner-archive", events)
            self.assertEqual(inserted, 3)
            repeated = registry._persist_runner_event_rows("runner-archive", events)
            self.assertEqual(repeated, 0)

            full_count = registry.db.execute(
                "SELECT COUNT(*) FROM runner_events WHERE runner_id=?",
                ("runner-archive",),
            ).fetchone()[0]
            self.assertEqual(full_count, 3)
            incremental = registry.db.execute(
                """SELECT event_seq,event_type FROM runner_events
                   WHERE runner_id=? AND event_seq>?
                   ORDER BY event_seq ASC""",
                ("runner-archive", 1),
            ).fetchall()
            self.assertEqual(incremental, [(2, "TRADE_SETTLED"), (3, "TRADE_SETTLED")])
            newest = registry.db.execute(
                """SELECT event_seq FROM runner_events WHERE runner_id=?
                   ORDER BY event_seq DESC LIMIT 2""",
                ("runner-archive",),
            ).fetchall()
            self.assertEqual(newest, [(3,), (2,)])
            registry.db.close()

    def test_local_sqlite_fallback_is_never_reported_as_durable(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(directory) / "temporary.sqlite3",
                legacy_state_paths=[],
            )
            status = registry.persistence_status()
            self.assertEqual(status["database_backend"], "sqlite")
            self.assertTrue(status["database_connected"])
            self.assertTrue(status["needs_postgres"])
            self.assertFalse(status["durable_across_redeploys"])
            registry.db.close()

    def test_database_state_upsert_does_not_duplicate_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "upsert.sqlite3"
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=database_path,
                legacy_state_paths=[],
            )
            session = main.NeuralSession(self.client_id, self.symbol)
            self.assertTrue(registry._persist_session_state(session))
            session.updated_at += 1
            self.assertTrue(registry._persist_session_state(session))
            count = registry.db.execute(
                "SELECT COUNT(*) FROM neural_states WHERE client_id=? AND symbol=?",
                (self.client_id, self.symbol),
            ).fetchone()[0]
            self.assertEqual(count, 1)
            registry.db.close()

    def test_failed_professor_state_commit_rolls_back_trade_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = main.NeuralRegistry(
                database_url="",
                sqlite_path=Path(directory) / "trade-outbox.sqlite3",
                legacy_state_paths=[],
            )
            original_execute = registry.db.execute

            def fail_professor_state_write(query, parameters=()):
                if "INSERT INTO neural_states" in query:
                    raise RuntimeError("simulated state-write outage after trade insert")
                return original_execute(query, parameters)

            registry.db.execute = fail_professor_state_write
            with self.assertRaises(main.HTTPException) as raised:
                registry.record_trade_outcome(
                    self.client_id, self.symbol, "contract-retry-1",
                    None, "EVEN", 1.0, 0.8,
                )
            self.assertEqual(raised.exception.status_code, 503)
            session = registry.sessions[(self.client_id, self.symbol)]
            self.assertEqual(session.auditor.snapshot()["trades"]["count"], 0)
            self.assertNotIn("contract-retry-1", session.auditor.seen_trade_ids)
            rolled_back_row = original_execute(
                "SELECT COUNT(*) FROM trade_outcomes WHERE contract_id=?",
                ("contract-retry-1",),
            ).fetchone()
            self.assertEqual(rolled_back_row[0], 0)

            registry.db.execute = original_execute
            retried = registry.record_trade_outcome(
                self.client_id, self.symbol, "contract-retry-1",
                None, "EVEN", 1.0, 0.8,
            )
            self.assertFalse(retried["duplicate"])
            self.assertEqual(retried["professor"]["trades"]["count"], 1)
            row = registry.db.execute(
                "SELECT COUNT(*) FROM trade_outcomes WHERE contract_id=?",
                ("contract-retry-1",),
            ).fetchone()
            self.assertEqual(row[0], 1)
            registry.db.close()

    def test_digit_statistician_is_feedback_only_and_cannot_change_ensemble_decision(self):
        modules = [
            {
                "window": window,
                "ready": True,
                "p_even": 0.62,
                "vote": "EVEN" if index < 4 else "ODD",
                "brier": None,
                "recent_n": 0,
            }
            for index, window in enumerate(main.WINDOWS)
        ]
        shadow = {
            "direction": {"active": 6, "votes_even": 4, "votes_odd": 2, "mean_p_even": 0.7, "agents": []},
            "counter": {"active": 6, "votes_even": 2, "votes_odd": 4, "mean_p_even": 0.3, "agents": []},
        }

        low = main.NeuralSession(self.client_id, self.symbol)
        high = main.NeuralSession(self.client_id, self.symbol)

        def make_statistician_report(probability):
            return {
                "version": 1,
                "name": "Digit Statistician",
                "history_samples": 1000,
                "context_features": {
                    "regime_status": "STABLE_DISTRIBUTION",
                    "entropy_bucket": 4,
                    "parity_probability_bucket": 5,
                    "distribution_shift_bucket": 0,
                    "autocorrelation_lag1_bucket": 5,
                },
                "feature_vector": [0.0, 0.2, -0.2],
                "prediction": {
                    "p_even": probability,
                    "p_odd": 1.0 - probability,
                    "vote": "EVEN" if probability >= 0.5 else "ODD",
                },
                "agent_prediction": {
                    "agent_id": "statistician:0",
                    "group": "statistician",
                    "window": 0,
                    "p_even": probability,
                    "vote": "EVEN" if probability >= 0.5 else "ODD",
                },
            }

        low.digit_statistician.analyze = lambda history: make_statistician_report(0.01)
        high.digit_statistician.analyze = lambda history: make_statistician_report(0.99)
        low_result = low._predict_ensemble([dict(row) for row in modules], shadow)
        high_result = high._predict_ensemble([dict(row) for row in modules], shadow)

        self.assertEqual(low_result["decision"], high_result["decision"])
        self.assertAlmostEqual(low_result["p_even"], high_result["p_even"], places=12)
        self.assertAlmostEqual(
            low_result["professor"]["baseline_p_even"],
            high_result["professor"]["baseline_p_even"],
            places=12,
        )
        self.assertAlmostEqual(
            low_result["professor"]["challenger_p_even"],
            high_result["professor"]["challenger_p_even"],
            places=12,
        )
        self.assertEqual(low_result["votes_even"], high_result["votes_even"])
        self.assertEqual(low_result["votes_odd"], high_result["votes_odd"])
        self.assertEqual(low_result["digit_statistician"]["prediction"]["p_even"], 0.01)
        self.assertEqual(high_result["digit_statistician"]["prediction"]["p_even"], 0.99)



if __name__ == "__main__":
    unittest.main()
