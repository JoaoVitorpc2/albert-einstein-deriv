import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from regime_intelligence import RegimeIntelligence


def agent_rows(probability=0.7):
    rows = []
    for group in ("core", "direction", "counter"):
        for window in (10, 25, 50, 75, 100, 1000):
            rows.append({
                "agent_id": f"{group}:{window}",
                "group": group,
                "window": window,
                "p_even": probability,
                "vote": "EVEN" if probability > 0.5 else "ODD",
            })
    return rows


class RegimeIntelligenceTests(unittest.TestCase):
    def test_monitor_starts_on_first_tick_without_sample_gate(self):
        ria = RegimeIntelligence("R_10")
        report = ria.stage_forecast(1, [7], [], 0.5, "WAIT")

        self.assertTrue(report["monitoring_active"])
        self.assertTrue(report["monitoring_started_without_sample_gate"])
        self.assertFalse(report["sample_gate_enabled"])
        self.assertEqual(report["history_samples"], 1)
        self.assertEqual(report["status"], "EARLY_MONITORING")
        self.assertEqual(report["prequential"]["pending_seq"], 1)
        self.assertEqual(report["prequential"]["resolved"], 0)

    def test_all_six_layers_are_frozen_then_scored_only_by_successor(self):
        ria = RegimeIntelligence("R_10")
        agents = agent_rows(0.8)
        report = ria.stage_forecast(10, [2, 4, 6, 8, 1], agents, 0.8, "WAIT")

        self.assertEqual(
            set(report["layers"]["live_forecasts"]),
            {"parity", "digit_distribution", "transition", "consensus", "ensemble", "ensemble_reliability"},
        )
        for name in ("parity", "digit_distribution", "transition", "consensus", "ensemble"):
            forecast = report["layers"]["live_forecasts"][name]
            self.assertTrue(math.isfinite(forecast["p_even"]))
            self.assertAlmostEqual(forecast["p_even"] + forecast["p_odd"], 1.0)
            self.assertEqual(ria.layer_stats[name]["n"], 0)

        # Modifying caller-owned rows after staging must not change the frozen forecast.
        agents[0]["p_even"] = 0.01
        resolution = ria.resolve_pending(11, 8)

        self.assertIsNotNone(resolution)
        self.assertEqual(resolution["forecast_seq"], 10)
        self.assertEqual(resolution["resolved_seq"], 11)
        self.assertEqual(ria.layer_stats["parity"]["n"], 1)
        self.assertEqual(ria.layer_stats["ensemble"]["n"], 1)
        self.assertEqual(ria.layer_stats["ensemble_reliability"]["n"], 1)
        self.assertTrue(resolution["layers"]["ensemble_reliability"]["scored"])
        self.assertEqual(ria.agent_stats["core:10"]["n"], 1)
        self.assertEqual(ria.agent_stats["core:10"]["correct"], 1)
        self.assertEqual(ria.total_resolved, 1)

    def test_every_original_agent_receives_regime_feedback_from_start(self):
        ria = RegimeIntelligence("R_100")
        report = ria.stage_forecast(1, [1], agent_rows(), 0.7, "EVEN")
        feedback = report["agent_feedback"]

        self.assertEqual(len([key for key in feedback if key != "statistician:0"]), 18)
        for agent_id in (
            "core:10", "core:25", "core:50", "core:75", "core:100", "core:1000",
            "direction:10", "direction:25", "direction:50", "direction:75", "direction:100", "direction:1000",
            "counter:10", "counter:25", "counter:50", "counter:75", "counter:100", "counter:1000",
        ):
            self.assertIn(agent_id, feedback)
            self.assertEqual(feedback[agent_id]["regime_samples"], 0)
            self.assertEqual(feedback[agent_id]["status"], "REGIME_BASELINE_STARTING")

        ria.resolve_pending(2, 2)
        next_report = ria.stage_forecast(2, [1, 2], agent_rows(0.8), 0.8, "EVEN")
        self.assertEqual(next_report["agent_feedback"]["core:10"]["regime_samples"], 1)
        self.assertEqual(next_report["agent_feedback"]["core:10"]["regime_accuracy"], 1.0)

    def test_non_voting_statistician_cannot_change_voting_consensus_or_reliability(self):
        voters = agent_rows(0.7)
        statistician = {
            "agent_id": "statistician:0",
            "group": "statistician",
            "window": 0,
            "p_even": 0.01,
            "vote": "ODD",
        }
        with_statistician = [*voters, statistician]
        first = RegimeIntelligence("R_10").stage_forecast(1, [2, 3, 4], voters, 0.7, "EVEN")
        second = RegimeIntelligence("R_10").stage_forecast(1, [2, 3, 4], with_statistician, 0.7, "EVEN")

        self.assertAlmostEqual(
            first["layers"]["live_forecasts"]["consensus"]["p_even"],
            second["layers"]["live_forecasts"]["consensus"]["p_even"],
        )
        self.assertAlmostEqual(
            first["layers"]["live_forecasts"]["ensemble_reliability"]["p_correct"],
            second["layers"]["live_forecasts"]["ensemble_reliability"]["p_correct"],
        )
        self.assertAlmostEqual(
            first["shift_metrics"]["agent_disagreement"]["score"],
            second["shift_metrics"]["agent_disagreement"]["score"],
        )

    def test_regime_shift_confirmation_requires_two_consecutive_strong_ticks(self):
        ria = RegimeIntelligence("R_10")

        self.assertEqual(ria._update_regime(1, 0.70), "R_10-R0000")
        self.assertEqual(ria.alert_candidate_streak, 1)
        self.assertEqual(ria._update_regime(2, 0.50), "R_10-R0000")
        self.assertEqual(ria.alert_candidate_streak, 0)
        self.assertEqual(ria._update_regime(3, 0.70), "R_10-R0000")
        self.assertEqual(ria._update_regime(4, 0.75), "R_10-R0001")
        self.assertEqual(ria.regime_started_seq, 4)
        self.assertTrue(ria.alert_active)

    def test_non_successor_tick_discards_without_scoring(self):
        ria = RegimeIntelligence("R_10")
        ria.stage_forecast(4, [2, 3, 4], agent_rows(), 0.7, "EVEN")

        result = ria.resolve_pending(6, 8)

        self.assertIsNone(result)
        self.assertIsNone(ria.pending)
        self.assertEqual(ria.total_resolved, 0)
        self.assertEqual(ria.total_unpaired, 1)
        self.assertEqual(ria.layer_stats["ensemble"]["n"], 0)
        self.assertEqual(ria.agent_stats["core:10"]["n"], 0)

    def test_feedback_is_prequential_and_serializable_with_pending_forecast(self):
        ria = RegimeIntelligence("R_10")
        ria.stage_forecast(1, [2, 3, 4], agent_rows(0.75), 0.75, "EVEN")
        ria.resolve_pending(2, 8)
        ria.stage_forecast(2, [2, 3, 4, 8], agent_rows(0.65), 0.65, "EVEN")

        restored = RegimeIntelligence("R_10")
        restored.load_dict(ria.to_dict())

        self.assertEqual(restored.total_resolved, 1)
        self.assertEqual(restored.layer_stats["ensemble"]["n"], 1)
        self.assertEqual(restored.pending["seq"], 2)
        resolution = restored.resolve_pending(3, 7)
        self.assertIsNotNone(resolution)
        self.assertEqual(restored.layer_stats["ensemble"]["n"], 2)

    def test_all_scores_remain_finite_and_bounded_on_adversarial_histories(self):
        ria = RegimeIntelligence("R_10")
        rng = random.Random(20261228)
        history = []
        for seq in range(1, 400):
            if seq % 3:
                digit = rng.randrange(10)
            else:
                digit = 8
            history.append(digit)
            report = ria.stage_forecast(
                seq, history[-1000:], agent_rows(0.95 if seq % 2 else 0.05),
                0.95 if seq % 2 else 0.05,
                "EVEN" if seq % 2 else "ODD",
            )
            score = report["change_score"]
            confidence = report["confidence"]
            self.assertTrue(math.isfinite(score))
            self.assertTrue(math.isfinite(confidence))
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertGreaterEqual(confidence, 0.0)
            self.assertLessEqual(confidence, 1.0)
            if seq < 399:
                ria.resolve_pending(seq + 1, rng.randrange(10))

    def test_seed_history_is_analysed_without_fake_prequential_feedback(self):
        ria = RegimeIntelligence("R_10")
        history = [index % 10 for index in range(100)]
        bootstrap = ria.synchronize_history(history)
        report = ria.snapshot()

        self.assertTrue(bootstrap["monitoring_active"])
        self.assertFalse(bootstrap["prequential_training_from_seed"])
        self.assertEqual(report["history_samples"], 100)
        self.assertEqual(report["status"], "HISTORICAL_CONTEXT_READY")
        self.assertEqual(report["prequential"]["resolved"], 0)
        self.assertIsNone(report["prequential"]["pending_seq"])
        self.assertEqual(ria.layer_stats["ensemble"]["n"], 0)

    def test_ria_failure_cannot_block_core_neural_tick(self):
        session = main.NeuralSession(
            "ria-failure-isolation", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )

        def broken_stage(*args, **kwargs):
            raise RuntimeError("synthetic RIA failure")

        session.regime_intelligence.stage_forecast = broken_stage
        result = session.process_tick(1, 6)

        self.assertTrue(result["ok"])
        self.assertTrue(result["math_guard"]["ok"])
        self.assertEqual(result["regime_intelligence"]["status"], "RIA_ERROR")
        self.assertEqual(result["regime_intelligence"]["decision_effect"], "DIAGNOSTIC_ONLY")

    def test_ria_adaptation_failure_uses_neutral_weights_without_blocking_quorum(self):
        session = main.NeuralSession(
            "ria-adaptation-failure", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )

        def broken_weights(*args, **kwargs):
            raise RuntimeError("synthetic RIA adaptation failure")

        # Aquece as seis janelas antes de simular a falha no caminho ao vivo.
        for seq in range(1, 31):
            result = session.process_tick(seq, seq % 10)
        session.regime_intelligence.discard_pending("TEST_CLEAR_PENDING")
        session.regime_intelligence.adaptive_agent_weight_map = broken_weights
        result = session.process_tick(31, 6)

        self.assertTrue(result["ok"])
        self.assertTrue(result["math_guard"]["ok"])
        ensemble = result["ensemble"]
        adaptation = ensemble["regime_adaptation"]
        self.assertFalse(adaptation["enabled"])
        self.assertEqual(adaptation["status"], "RIA_ERROR")
        self.assertEqual(adaptation["adjusted_probability"], adaptation["base_probability"])
        self.assertEqual(ensemble["decision"], ensemble["quorum"]["decision"])
        self.assertEqual(
            result["regime_intelligence"]["decision_effect"], "DIAGNOSTIC_ONLY"
        )
        self.assertFalse(result["regime_intelligence"]["influence_enabled"])
        voter_rows = [
            row for row in ensemble["professor"]["agent_predictions"]
            if row.get("group") in ("core", "direction", "counter")
        ]
        self.assertEqual(len(voter_rows), 18)
        self.assertTrue(all(row["ria_weight_multiplier"] == 1.0 for row in voter_rows))

    def test_legacy_state_bootstraps_ria_from_existing_history(self):
        session = main.NeuralSession(
            "ria-legacy-state", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        for seq, digit in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 0] * 5, start=1):
            session.process_tick(seq, digit)
        state = session.state_dict()
        state.pop("regime_intelligence", None)

        restored = main.NeuralSession.from_state_dict(state)

        self.assertEqual(restored.regime_intelligence.snapshot()["history_samples"], 50)
        self.assertEqual(restored.regime_intelligence.total_resolved, 0)
        self.assertIsNone(restored.regime_intelligence.pending)
        self.assertFalse(restored.regime_intelligence.snapshot()["prequential_training_from_seed"])

    def test_policy_migration_resets_ria_sequence_but_preserves_evidence(self):
        session = main.NeuralSession(
            "ria-policy-migration", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        session.process_tick(1, 4)
        session.process_tick(2, 7)
        state = session.state_dict()
        state["ensemble_policy_version"] = 1

        restored = main.NeuralSession.from_state_dict(state)

        self.assertEqual(restored.regime_intelligence.last_seq, 0)
        self.assertIsNone(restored.regime_intelligence.pending)
        self.assertEqual(restored.regime_intelligence.total_resolved, 1)
        self.assertGreaterEqual(restored.regime_intelligence.sequence_epochs, 1)
        self.assertEqual(restored.regime_intelligence.snapshot()["history_samples"], 2)

    def test_neural_session_exposes_ria_and_scores_exact_next_tick(self):
        session = main.NeuralSession(
            "ria-integration-test", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        first = session.process_tick(1, 4)
        self.assertTrue(first["regime_intelligence"]["monitoring_active"])
        self.assertFalse(first["regime_intelligence"]["sample_gate_enabled"])
        self.assertEqual(first["regime_intelligence"]["prequential"]["pending_seq"], 1)
        self.assertIn("regime_intelligence", first["professor"])

        second = session.process_tick(2, 7)
        ria = second["regime_intelligence"]
        self.assertEqual(ria["prequential"]["resolved"], 1)
        self.assertEqual(ria["prequential"]["pending_seq"], 2)
        self.assertEqual(ria["layers"]["parity"]["samples"], 1)
        self.assertEqual(ria["layers"]["ensemble"]["samples"], 1)
        self.assertEqual(ria["layers"]["ensemble_reliability"]["samples"], 1)
        self.assertIn("core:10", ria["agent_feedback"])
        self.assertIn("regime_intelligence", second["professor"])

    def test_ria_feedback_reaches_each_model_pending_state(self):
        session = main.NeuralSession(
            "ria-agent-delivery", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        result = None
        for seq in range(1, 31):
            result = session.process_tick(seq, seq % 10)

        self.assertIsNotNone(result)
        for group, model in (
            ("core", session.models[10]),
            ("direction", session.shadow_models["direction"][10]),
            ("counter", session.shadow_models["counter"][10]),
        ):
            self.assertIsInstance(model.pending, dict)
            self.assertEqual(model.pending["regime_id"], result["regime_intelligence"]["regime_id"])
            self.assertIn("regime_feedback", model.pending)
            self.assertEqual(model.pending["regime_feedback"]["regime_id"], result["regime_intelligence"]["regime_id"])

        for module in result["modules"]:
            if module["ready"]:
                self.assertIn("regime_feedback", module)
        for group in ("direction", "counter"):
            for shadow_agent in result["ensemble"]["shadow"][group]["agents"]:
                if shadow_agent["ready"]:
                    self.assertIn("regime_feedback", shadow_agent)

        professor_agents = result["ensemble"]["professor"]["agent_predictions"]
        self.assertEqual(len([row for row in professor_agents if row["group"] in ("core", "direction", "counter")]), 18)
        self.assertTrue(all("regime_feedback" in row for row in professor_agents))
        self.assertIn("regime_feedback", session.digit_statistician_report)

    def test_neural_session_gap_discards_ria_pending_forecast(self):
        session = main.NeuralSession(
            "ria-gap-test", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        session.process_tick(1, 4)
        gap = session.process_tick(3, 7)

        self.assertEqual(gap["regime_intelligence"]["prequential"]["resolved"], 0)
        self.assertEqual(gap["regime_intelligence"]["prequential"]["unpaired"], 1)
        self.assertEqual(gap["regime_intelligence"]["prequential"]["pending_seq"], 3)
        self.assertEqual(gap["regime_intelligence"]["layers"]["ensemble"]["samples"], 0)

    def test_neural_session_persists_and_restores_ria_state(self):
        session = main.NeuralSession(
            "ria-state-test", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        session.process_tick(1, 5)
        session.process_tick(2, 8)

        restored = main.NeuralSession.from_state_dict(session.state_dict())

        self.assertEqual(restored.regime_intelligence.total_resolved, 1)
        self.assertEqual(restored.regime_intelligence.layer_stats["ensemble"]["n"], 1)
        self.assertEqual(restored.regime_intelligence.pending["seq"], 2)
        self.assertIn("regime_intelligence", restored.auditor.snapshot())


    def test_new_regime_is_applied_before_same_tick_probability_adaptation(self):
        ria = RegimeIntelligence("R_10")
        agents = agent_rows(0.70)
        ria._diagnostics = lambda *args: {
            "change_score": 0.80,
            "confidence": 0.70,
            "shift_metrics": {"synthetic": {"score": 0.80}},
        }

        first_context = ria.prepare_regime(1, [1], agents, 0.60)
        self.assertEqual(first_context["regime_id"], "R_10-R0000")
        first_policy = ria.adaptive_policy([1], agents, 0.60, "EVEN")
        ria.stage_forecast(
            1, [1], agents, first_policy["adjusted_probability"], "EVEN",
            applied_policy=first_policy,
        )
        self.assertEqual(ria.alert_candidate_streak, 1)

        ria.resolve_pending(2, 2)
        second_context = ria.prepare_regime(2, [1, 2], agents, 0.60)
        self.assertEqual(second_context["regime_id"], "R_10-R0001")
        second_policy = ria.adaptive_policy([1, 2], agents, 0.60, "EVEN")
        second_report = ria.stage_forecast(
            2, [1, 2], agents, second_policy["adjusted_probability"], "EVEN",
            applied_policy=second_policy,
        )

        self.assertEqual(second_policy["regime_id"], "R_10-R0001")
        self.assertEqual(second_report["regime_id"], "R_10-R0001")
        self.assertEqual(second_report["status"], "SHIFT_ALERT")
        self.assertEqual(ria.alert_candidate_streak, 2)
        self.assertEqual(ria.regime_number, 1)

    def test_ria_ensemble_layer_scores_pre_overlay_professor_probability(self):
        ria = RegimeIntelligence("R_10")
        policy = {
            "enabled": True,
            "base_probability": 0.61,
            "adjusted_probability": 0.72,
            "resolved_samples": 4,
        }
        ria.stage_forecast(
            10, [1, 2, 3, 4, 5], agent_rows(), 0.72, "EVEN",
            applied_policy=policy,
        )

        self.assertAlmostEqual(ria.pending["layer_forecasts"]["ensemble"], 0.61)
        resolution = ria.resolve_pending(11, 8)
        self.assertIsNotNone(resolution)
        self.assertAlmostEqual(resolution["layers"]["ensemble"]["p_even"], 0.61)
        self.assertAlmostEqual(
            resolution["adaptive_policy_used"]["adjusted_probability"], 0.72
        )

    def test_ria_adaptive_agent_weights_start_neutral_and_update_after_successor(self):
        ria = RegimeIntelligence("R_10")
        agents = agent_rows(0.10)
        agents[0]["p_even"] = 0.95

        initial = ria.adaptive_agent_weight_map(agents)
        self.assertTrue(all(abs(value - 1.0) < 1e-12 for value in initial.values()))

        staged = ria.stage_forecast(1, [1, 3, 5, 7, 9], agents, 0.80, "EVEN")
        self.assertTrue(staged["influence_enabled"])
        self.assertEqual(staged["adaptive_policy"]["resolved_samples"], 0)
        self.assertAlmostEqual(
            ria.adaptive_agent_weight_map(agents)["core:10"], 1.0
        )

        resolution = ria.resolve_pending(2, 8)
        self.assertIsNotNone(resolution)
        learned = ria.adaptive_agent_weight_map(agents)

        self.assertGreater(learned["core:10"], learned["core:25"])
        self.assertTrue(all(math.isfinite(value) for value in learned.values()))
        self.assertTrue(all(0.65 <= value <= 1.35 for value in learned.values()))
        for group in ("core", "direction", "counter"):
            group_mean = math.fsum(
                learned[f"{group}:{window}"]
                for window in (10, 25, 50, 75, 100, 1000)
            ) / 6.0
            self.assertAlmostEqual(group_mean, 1.0, places=10)
        self.assertIn("adaptive_policy_used", resolution)
        self.assertEqual(resolution["agents"]["core:10"]["ria_weight_multiplier"], 1.0)

    def test_ria_adaptive_layer_weights_are_prequential_and_normalized(self):
        ria = RegimeIntelligence("R_10")
        agents = agent_rows(0.70)
        ria.stage_forecast(1, [0] * 20, agents, 0.10, "ODD")

        before = ria.adaptive_layer_weights()
        self.assertAlmostEqual(sum(before.values()), 1.0)
        self.assertTrue(all(abs(value - 0.2) < 1e-12 for value in before.values()))

        ria.resolve_pending(2, 1)
        after = ria.adaptive_layer_weights()

        self.assertAlmostEqual(sum(after.values()), 1.0)
        self.assertGreater(after["ensemble"], after["parity"])
        self.assertGreater(after["ensemble"], after["digit_distribution"])
        self.assertTrue(all(math.isfinite(value) and value > 0 for value in after.values()))

    def test_ria_probability_overlay_uses_first_resolved_feedback_and_keeps_quorum_side(self):
        ria = RegimeIntelligence("R_10")
        agents = agent_rows(0.80)
        history = [2, 4, 6, 8, 0, 2, 4]
        first = ria.adaptive_policy(history, agents, 0.80, "EVEN")
        self.assertEqual(first["status"], "LIVE_PRIOR_NO_FEEDBACK_YET")
        self.assertTrue(first["prequential_only"])
        self.assertFalse(first["direction_locked_to_quorum"])

        ria.stage_forecast(1, history, agents, 0.80, "EVEN")
        ria.resolve_pending(2, 8)
        adapted = ria.adaptive_policy(history + [8], agents, 0.80, "EVEN")

        self.assertEqual(adapted["status"], "ADAPTIVE_FROM_FIRST_FEEDBACK")
        self.assertEqual(adapted["resolved_samples"], 1)
        self.assertEqual(adapted["reliability_regime_samples"], 1)
        self.assertEqual(
            ria.regime_layer_stats[f"{ria.regime_id}|ensemble_reliability"]["n"], 1
        )
        self.assertGreater(adapted["adjusted_probability"], 0.80)
        self.assertGreater(adapted["adjusted_probability"], 0.5)
        self.assertAlmostEqual(sum(adapted["layer_weights"].values()), 1.0)
        self.assertEqual(adapted["quorum_direction"], "EVEN")

    def test_neural_session_applies_ria_weights_and_probability_in_live_ensemble(self):
        session = main.NeuralSession(
            "ria-live-adaptation", "R_10",
            enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        result = None
        for seq in range(1, 31):
            result = session.process_tick(seq, seq % 10)

        self.assertIsNotNone(result)
        adaptation = result["ensemble"]["regime_adaptation"]
        self.assertTrue(adaptation["enabled"])
        self.assertTrue(adaptation["prequential_only"])
        self.assertEqual(adaptation["resolved_samples"], 29)
        self.assertTrue(result["regime_intelligence"]["influence_enabled"])
        self.assertEqual(
            result["regime_intelligence"]["decision_effect"],
            "PREQUENTIAL_ADAPTIVE_WEIGHTS_AND_PROBABILITY",
        )
        agents = result["ensemble"]["professor"]["agent_predictions"]
        voters = [
            row for row in agents
            if row.get("group") in ("core", "direction", "counter")
        ]
        self.assertEqual(len(voters), 18)
        self.assertTrue(all("ria_weight_multiplier" in row for row in voters))
        self.assertTrue(all(
            0.65 <= row["ria_weight_multiplier"] <= 1.35
            for row in voters
        ))
        self.assertEqual(
            result["ensemble"]["decision"],
            result["ensemble"]["quorum"]["decision"],
        )



if __name__ == "__main__":
    unittest.main()
