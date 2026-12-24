import unittest

from einstein_auditor import ProfessorEinstein, WINDOWS


def _agents_for(p_even: float) -> list[dict]:
    rows = []
    for group in ("core", "direction", "counter"):
        for window in WINDOWS:
            rows.append({
                "agent_id": f"{group}:{window}",
                "group": group,
                "window": window,
                "p_even": p_even,
                "vote": "EVEN" if p_even >= 0.5 else "ODD",
            })
    return rows


class ProfessorEinsteinTests(unittest.TestCase):
    def test_starts_with_19_audited_agents_and_baseline_active(self):
        professor = ProfessorEinstein()
        report = professor.snapshot()
        self.assertEqual(report["agent_count"], 19)
        self.assertEqual(report["active_model"], "baseline")
        self.assertEqual(report["challenger_samples"], 0)

    def test_challenger_confidence_method_is_newey_west_hac(self):
        professor = ProfessorEinstein()
        interval = professor._evaluate_challenger()
        self.assertEqual(interval["confidence_method"], "Newey-West HAC (Bartlett)")
        self.assertEqual(interval["samples"], 0)
        snapshot = professor.snapshot()
        self.assertEqual(snapshot["promotion_confidence_method"], "Newey-West HAC (Bartlett)")

    def test_pair_snapshots_round_trip_calibration_and_ablation_inputs(self):
        professor = ProfessorEinstein()
        pending = {
            "forecast_id": "full-snapshot",
            "seq": 7,
            "context_key": "R_10|full",
            "p_even": 0.73,
            "prediction": "EVEN",
            "decision": "EVEN",
            "decision_probability": 0.73,
            "baseline_p_even": 0.70,
            "challenger_p_even": 0.73,
            "agent_predictions": _agents_for(0.7),
            "council_p_even": 0.65,
            "council_weight": 0.2,
            "agent_weights": {"core:10": 0.2},
        }
        professor.resolve(pending, target_even=True, actual_digit=8)
        restored = ProfessorEinstein()
        restored.load_dict(professor.to_dict())
        row = list(restored.paired)[-1]
        self.assertEqual(row["decision"], "EVEN")
        self.assertAlmostEqual(row["decision_probability"], 0.73)
        self.assertEqual(row["actual_parity"], "EVEN")
        self.assertEqual(len(row["agent_predictions"]), 18)
        self.assertAlmostEqual(row["council_p_even"], 0.65)

    def test_scores_all_agents_only_after_outcome(self):
        professor = ProfessorEinstein()
        pending = {
            "forecast_id": "f-1",
            "seq": 1,
            "context_key": "R_10|context-a",
            "baseline_p_even": 0.7,
            "challenger_p_even": 0.7,
            "agent_weights": {"core:10": 0.25, "direction:10": 0.5},
            "agent_predictions": _agents_for(0.7),
        }
        professor.resolve(pending, target_even=True, actual_digit=2)
        report = professor.snapshot()
        self.assertEqual(report["evaluated_forecasts"], 1)
        self.assertEqual(len([x for x in report["agent_metrics"] if x["samples"] == 1]), 18)
        self.assertEqual(report["experience_memory"][0]["actual_parity"], "EVEN")
        self.assertEqual(report["current_context_key"], "R_10|context-a")
        self.assertEqual(report["matched_experiences"][0]["forecast_id"], "f-1")
        self.assertEqual(report["experience_memory"][0]["agent_weights"]["core:10"], 0.25)

    def test_contextual_reliability_prefers_agent_with_better_brier(self):
        professor = ProfessorEinstein()
        context_key = "R_25|balanced"
        for index in range(50):
            actual_even = index % 2 == 0
            good = 0.9 if actual_even else 0.1
            bad = 1.0 - good
            professor.resolve({
                "forecast_id": f"ctx-{index}",
                "seq": index,
                "context_key": context_key,
                "baseline_p_even": 0.5,
                "challenger_p_even": 0.5,
                "agent_predictions": [
                    {"agent_id": "core:10", "group": "core", "window": 10, "p_even": good},
                    {"agent_id": "core:25", "group": "core", "window": 25, "p_even": bad},
                ],
            }, target_even=actual_even, actual_digit=2 if actual_even else 3)
        self.assertGreater(
            professor.reliability_weight("core:10", context_key),
            professor.reliability_weight("core:25", context_key),
        )

    def test_challenger_requires_250_paired_outcomes_and_can_be_promoted(self):
        professor = ProfessorEinstein()
        for index in range(249):
            actual_even = index % 2 == 0
            candidate = 0.9 if actual_even else 0.1
            professor.resolve({
                "forecast_id": f"hold-{index}",
                "seq": index,
                "context_key": "R_50|promotion-test",
                "baseline_p_even": 0.5,
                "challenger_p_even": candidate,
                "agent_predictions": [],
            }, target_even=actual_even, actual_digit=2 if actual_even else 3)
        self.assertEqual(professor.active_model, "baseline")
        index = 249
        actual_even = index % 2 == 0
        candidate = 0.9 if actual_even else 0.1
        professor.resolve({
            "forecast_id": "hold-249",
            "seq": index,
            "context_key": "R_50|promotion-test",
            "baseline_p_even": 0.5,
            "challenger_p_even": candidate,
            "agent_predictions": [],
        }, target_even=actual_even, actual_digit=2 if actual_even else 3)
        self.assertEqual(professor.active_model, "challenger")
        self.assertEqual(professor.snapshot()["promotion_history"][-1]["action"], "PROMOTE")

    def test_promoted_challenger_rolls_back_after_recent_degradation(self):
        professor = ProfessorEinstein()
        for index in range(250):
            actual_even = index % 2 == 0
            candidate = 0.9 if actual_even else 0.1
            professor.resolve({
                "forecast_id": f"promote-{index}",
                "seq": index,
                "context_key": "R_75|rollback-test",
                "baseline_p_even": 0.5,
                "challenger_p_even": candidate,
                "agent_predictions": [],
            }, target_even=actual_even, actual_digit=2 if actual_even else 3)
        self.assertEqual(professor.active_model, "challenger")
        for offset in range(250):
            index = 250 + offset
            actual_even = index % 2 == 0
            # O desafiante passa a errar e o modelo-base continua correto.
            candidate = 0.1 if actual_even else 0.9
            baseline = 0.9 if actual_even else 0.1
            professor.resolve({
                "forecast_id": f"rollback-{index}",
                "seq": index,
                "context_key": "R_75|rollback-test",
                "baseline_p_even": baseline,
                "challenger_p_even": candidate,
                "agent_predictions": [],
            }, target_even=actual_even, actual_digit=2 if actual_even else 3)
        self.assertEqual(professor.active_model, "baseline")
        self.assertEqual(professor.snapshot()["promotion_history"][-1]["action"], "ROLLBACK")

    def test_trade_audit_calculates_expected_value_and_context_performance(self):
        professor = ProfessorEinstein()
        result = professor.record_trade(
            trade_id="contract-ev",
            forecast_id="forecast-ev",
            direction="EVEN",
            stake=1.0,
            profit=-1.0,
            symbol="R_10",
            context_key="R_10|balanced|convergent",
            prediction_probability=0.7,
            ask_price=1.0,
            payout=1.8,
            votes_for=5,
        )
        self.assertFalse(result["duplicate"])
        trade = result["trade"]
        self.assertAlmostEqual(trade["expected_value"], 0.26)
        self.assertAlmostEqual(trade["trade_brier"], 0.49)
        report = professor.snapshot()["trades"]
        self.assertAlmostEqual(report["average_expected_value"], 0.26)
        self.assertAlmostEqual(report["executed_contract_brier"], 0.49)
        self.assertEqual(report["context_performance"][0]["direction"], "EVEN")
        self.assertEqual(report["confidence_buckets"]["70–79%"]["n"], 1)

    def test_trade_results_are_idempotent_and_persisted(self):
        professor = ProfessorEinstein()
        first = professor.record_trade(
            trade_id="contract-123", forecast_id="forecast-9",
            direction="EVEN", stake=1.0, profit=-1.0, symbol="R_10",
        )
        duplicate = professor.record_trade(
            trade_id="contract-123", forecast_id="forecast-9",
            direction="EVEN", stake=1.0, profit=-1.0, symbol="R_10",
        )
        self.assertFalse(first["duplicate"])
        self.assertTrue(duplicate["duplicate"])
        report = professor.snapshot()["trades"]
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["losses"], 1)
        self.assertAlmostEqual(report["net_profit"], -1.0)

        restored = ProfessorEinstein()
        restored.load_dict(professor.to_dict())
        self.assertEqual(restored.snapshot()["trades"]["count"], 1)
        self.assertEqual(restored.snapshot()["agent_count"], 19)


    def test_digit_statistician_receives_prequential_feedback_and_features_survive_restart(self):
        professor = ProfessorEinstein()
        context_key = "R_10|digitstat:STABLE_DISTRIBUTION|e4|p5|s0|a5"
        statistician_features = {
            "version": 1,
            "name": "Digit Statistician",
            "history_samples": 1000,
            "context_key": context_key,
            "context_features": {
                "regime_status": "STABLE_DISTRIBUTION",
                "entropy_bucket": 4,
                "parity_probability_bucket": 5,
                "distribution_shift_bucket": 0,
                "autocorrelation_lag1_bucket": 5,
            },
            "feature_vector": [0.1, -0.2, 0.3, 0.4],
            "feature_count": 4,
            "prediction": {"p_even": 0.63, "p_odd": 0.37, "vote": "EVEN"},
        }
        pending = {
            "forecast_id": "statistician-feedback",
            "seq": 1001,
            "context_key": "R_10|odd2|transition2|confidence2|spread1|NEUTRAL",
            "baseline_p_even": 0.55,
            "challenger_p_even": 0.56,
            "p_even": 0.55,
            "decision": "EVEN",
            "digit_statistician": statistician_features,
            "agent_predictions": _agents_for(0.55) + [{
                "agent_id": "statistician:0",
                "group": "statistician",
                "window": 0,
                "p_even": 0.63,
                "vote": "EVEN",
                "context_key": context_key,
            }],
        }

        self.assertEqual(professor.snapshot()["agent_count"], 19)
        self.assertEqual(professor.agent_stats["statistician:0"]["n"], 0)
        professor.resolve(pending, target_even=True, actual_digit=8)

        statistician_metric = next(
            row for row in professor.snapshot()["agent_metrics"]
            if row["agent_id"] == "statistician:0"
        )
        self.assertEqual(statistician_metric["samples"], 1)
        self.assertEqual(statistician_metric["recent_n"], 1)
        self.assertEqual(statistician_metric["context_samples"], 1)
        self.assertEqual(statistician_metric["group"], "statistician")
        self.assertEqual(professor.paired[-1]["digit_statistician"]["feature_vector"], [0.1, -0.2, 0.3, 0.4])
        self.assertEqual(professor.snapshot()["digit_statistician"]["history_samples"], 1000)
        self.assertEqual(professor.memory[0]["digit_statistician"]["context_key"], context_key)

        restored = ProfessorEinstein()
        restored.load_dict(professor.to_dict())
        restored_metric = next(
            row for row in restored.snapshot()["agent_metrics"]
            if row["agent_id"] == "statistician:0"
        )
        self.assertEqual(restored_metric["samples"], 1)
        self.assertEqual(restored_metric["context_samples"], 1)
        self.assertEqual(restored.snapshot()["digit_statistician"]["feature_vector"], [0.1, -0.2, 0.3, 0.4])



if __name__ == "__main__":
    unittest.main()
