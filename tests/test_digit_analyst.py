import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from digit_analyst import DigitStatisticalAnalyst, DigitStatistician, MIN_PROMOTION_SAMPLES, WINDOWS, STATISTICIAN_WINDOWS


class DigitStatisticalAnalystTests(unittest.TestCase):
    def test_all_six_windows_report_counts_entropy_and_deviation(self):
        uniform = list(range(10)) * 100
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(uniform)
        report = analyst.analyze(uniform)

        self.assertEqual([row["window"] for row in report["windows"]], list(WINDOWS))
        self.assertEqual([row["samples"] for row in report["windows"]], list(WINDOWS))
        self.assertAlmostEqual(report["windows"][-1]["normalized_entropy"], 1.0, places=12)
        self.assertEqual(report["status"], "READY")

        constant = [7] * 1000
        constant_report = analyst.analyze(constant)
        self.assertAlmostEqual(constant_report["windows"][-1]["normalized_entropy"], 0.0, places=12)
        self.assertEqual(constant_report["windows"][-1]["counts"][7], 1000)
        self.assertAlmostEqual(constant_report["windows"][-1]["max_digit_deviation_pp"], 90.0)

    def test_comparison_quantifies_window_difference_and_warns_about_overlap(self):
        history = list(range(10)) * 10 + [7] * 25
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(history)
        report = analyst.analyze(history)
        comparison = next(row for row in report["comparisons"] if row["window"] == 25)

        self.assertGreater(comparison["total_variation"], 0.5)
        self.assertFalse(comparison["independent_samples"])
        self.assertIn("descritiva", comparison["interpretation"])
        self.assertTrue(any("sobrepõem" in warning for warning in report["warnings"]))

    def test_transition_matrix_counts_next_digits_and_smooths_small_samples(self):
        history = [0, 2, 0, 4, 0, 1, 0, 8, 0]
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(history)
        report = analyst.analyze(history)
        transition = report["transitions"]

        self.assertEqual(transition["condition_digit"], 0)
        self.assertEqual(transition["samples"], 4)
        self.assertEqual(transition["digit_counts"][2], 1)
        self.assertEqual(transition["digit_counts"][4], 1)
        self.assertEqual(transition["digit_counts"][1], 1)
        self.assertEqual(transition["digit_counts"][8], 1)
        self.assertAlmostEqual(transition["smoothed_p_even"], 13 / 24)
        self.assertEqual(transition["status"], "INSUFFICIENT")
        no_candidate = analyst.stage_forecast(0.5, history)
        self.assertEqual(no_candidate["forecast"]["candidate_blend_weight"], 0.0)

    def test_forecast_is_not_scored_until_the_next_digit_arrives(self):
        history = [0, 2] * 80 + [0]
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(history)
        report = analyst.stage_forecast(0.5, history)

        self.assertEqual(report["learning"]["samples"], 0)
        self.assertEqual(report["forecast"]["candidate_blend_weight"], 0.05)
        self.assertIsNotNone(analyst.pending_forecast)
        resolved = analyst.resolve(2)
        self.assertEqual(resolved["samples"], 1)
        self.assertIsNone(analyst.pending_forecast)

    def test_promotion_requires_250_paired_oos_results_and_caps_influence(self):
        history = [0, 2] * 100 + [0]
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(history)

        for index in range(MIN_PROMOTION_SAMPLES - 1):
            analyst.stage_forecast(0.5, history)
            analyst.resolve(2)
            analyst.observe_digit(2)
            history.append(2)
            self.assertFalse(analyst.blend_active, f"Ativação precoce no resultado {index + 1}")

        report = analyst.stage_forecast(0.5, history)
        self.assertEqual(report["forecast"]["blend_weight"], 0.0)
        self.assertEqual(report["forecast"]["candidate_blend_weight"], 0.05)
        evaluation = analyst.resolve(2)

        self.assertEqual(evaluation["samples"], MIN_PROMOTION_SAMPLES)
        self.assertEqual(evaluation["action"], "PROMOTE")
        self.assertIn("Newey-West HAC", evaluation["confidence_method"])
        self.assertLess(evaluation["challenger_brier"], evaluation["base_brier"])
        self.assertTrue(analyst.blend_active)
        self.assertLessEqual(evaluation["active_blend_weight"], 0.05)
        analyst.observe_digit(2)
        history.append(2)
        active_report = analyst.stage_forecast(0.5, history)
        self.assertAlmostEqual(active_report["forecast"]["blend_weight"], 0.05)

        restored = DigitStatisticalAnalyst()
        restored.load_dict(analyst.to_dict())
        self.assertTrue(restored.blend_active)
        self.assertEqual(len(restored.promotion_events), len(analyst.promotion_events))
        self.assertEqual(restored.stage_forecast(0.5, history)["forecast"]["blend_weight"], 0.05)

    def test_balanced_transition_history_does_not_create_early_advantage(self):
        history = [0, 2, 0, 1] * 40 + [0]
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(history)

        for index in range(100):
            actual = 2 if index % 2 == 0 else 1
            analyst.stage_forecast(0.5, history)
            analyst.resolve(actual)
            analyst.observe_digit(actual)
            history.append(actual)

        evaluation = analyst.performance_snapshot()
        self.assertEqual(evaluation["samples"], 100)
        self.assertFalse(analyst.blend_active)
        self.assertEqual(evaluation["status"], "WARMUP")

    def test_state_round_trip_preserves_transition_and_oos_validation(self):
        history = [0, 2] * 100 + [0]
        analyst = DigitStatisticalAnalyst()
        analyst.synchronize_history(history)
        for _ in range(12):
            analyst.stage_forecast(0.5, history)
            analyst.resolve(2)
            analyst.observe_digit(2)
            history.append(2)

        restored = DigitStatisticalAnalyst()
        restored.load_dict(analyst.to_dict())
        self.assertEqual(restored.total_evaluated, analyst.total_evaluated)
        self.assertEqual(list(restored.paired), list(analyst.paired))
        self.assertEqual(list(restored.transition_pairs), list(analyst.transition_pairs))
        self.assertEqual(
            restored.performance_snapshot()["samples"],
            analyst.performance_snapshot()["samples"],
        )

    def test_invalid_digits_and_corrupt_persisted_transitions_are_rejected(self):
        analyst = DigitStatisticalAnalyst()
        with self.assertRaises(ValueError):
            analyst.observe_digit(10)
        with self.assertRaises(ValueError):
            analyst.load_dict({"version": 2, "transition_pairs": [[0, 12]]})


    def test_digit_statistician_builds_multinomial_features_from_historical_windows(self):
        history = list(range(10)) * 100
        report = DigitStatistician().analyze(history)

        self.assertEqual(report["history_samples"], 1000)
        self.assertEqual([row["window"] for row in report["windows"]], list(STATISTICIAN_WINDOWS))
        self.assertEqual([row["samples"] for row in report["windows"]], list(STATISTICIAN_WINDOWS))
        self.assertTrue(all(len(row["counts"]) == 10 for row in report["windows"]))
        self.assertTrue(all(len(row["posterior_digit_probabilities"]) == 10 for row in report["windows"]))
        self.assertAlmostEqual(report["windows"][-1]["normalized_entropy"], 1.0, places=12)
        self.assertAlmostEqual(report["windows"][-1]["chi_square_p_value"], 1.0, places=12)
        self.assertEqual(report["prediction"]["vote"], "NEUTRAL")
        self.assertEqual(report["agent_prediction"]["agent_id"], "statistician:0")
        self.assertGreater(report["feature_count"], 150)
        self.assertTrue(all(abs(value) <= 1.0 and value == value for value in report["feature_vector"]))
        self.assertEqual(report["role"], "PROFESSOR_FEEDBACK_ONLY")

    def test_digit_statistician_detects_distribution_shift_without_calling_it_independent(self):
        history = list(range(10)) * 95 + [0] * 50
        report = DigitStatistician().analyze(history)
        comparison = next(row for row in report["comparisons"] if row["window"] == 50)

        self.assertGreater(comparison["total_variation"], 0.7)
        self.assertTrue(comparison["overlapping_windows"])
        self.assertEqual(report["regime"]["status"], "NOTABLE_DISTRIBUTION_SHIFT")
        self.assertFalse(report["regime"]["comparison_is_independent"])

    def test_digit_statistician_transition_matrix_gaps_and_autocorrelation(self):
        history = list(range(10)) * 100
        report = DigitStatistician().analyze(history)

        matrix = report["transition"]["matrix"]
        self.assertEqual(len(matrix), 10)
        self.assertTrue(all(len(row) == 10 for row in matrix))
        self.assertEqual(report["transition"]["condition_digit"], 9)
        self.assertEqual(matrix[9][0], 99)
        self.assertEqual(report["transition"]["samples"], 99)
        self.assertEqual(report["gaps_since_digit"][9], 0)
        self.assertEqual(report["gaps_since_digit"][8], 1)
        self.assertEqual(set(report["sequence"]["parity_autocorrelation"]), {"1", "2", "3", "5", "10"})
        self.assertTrue(all(
            value is None or -1.0 <= value <= 1.0
            for value in report["sequence"]["parity_autocorrelation"].values()
        ))

    def test_digit_statistician_chi_square_only_reports_p_value_with_expected_counts(self):
        analyst = DigitStatistician()
        short = analyst.analyze([0] * 40)
        long = analyst.analyze([0] * 500 + [1] * 500)

        self.assertIsNone(short["windows"][-1]["chi_square_p_value"])
        self.assertEqual(short["windows"][-1]["chi_square_status"], "INSUFFICIENT_EXPECTED_COUNTS")
        self.assertIsNotNone(long["windows"][-1]["chi_square_p_value"])
        self.assertLess(long["windows"][-1]["chi_square_p_value"], 1e-20)

    def test_digit_statistician_rejects_invalid_history(self):
        with self.assertRaises(ValueError):
            DigitStatistician().analyze([0, 1, 10])



if __name__ == "__main__":
    unittest.main()
