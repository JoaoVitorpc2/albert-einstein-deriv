import math
import statistics
import unittest

from einstein_intelligence import (
    build_intelligence_report,
    calibration_report,
    contribution_report,
    data_integrity_report,
    economic_report,
    expected_value_gate,
    expected_value_reference,
    mean_confidence_interval,
    newey_west_standard_error,
    regime_report,
    uncertainty_report,
    wilson_interval,
)


def _row(probability: float, won: bool, *, decision: str = "EVEN") -> dict:
    return {
        "decision": decision,
        "prediction": decision,
        "decision_probability": probability,
        "p_even": probability if decision == "EVEN" else 1.0 - probability,
        "actual_parity": decision if won else ("ODD" if decision == "EVEN" else "EVEN"),
        "brier": (probability - (1.0 if won else 0.0)) ** 2,
    }


TEST_WINDOWS = (10, 25, 50, 75, 100, 1000)


def _normalize_test_weights(seed):
    raw = [float(1 + ((seed + index * 3) % 7)) for index in range(6)]
    total = sum(raw)
    return [value / total for value in raw]


def _refresh_ablation_snapshot(row):
    groups = {
        group: [item for item in row["agent_predictions"] if item["group"] == group]
        for group in ("core", "direction", "counter")
    }
    teacher_weights = row["agent_weights"]
    core = groups["core"]
    baseline_agents = statistics.median(item["p_even"] for item in core)
    challenger_group_values = {
        group: sum(item["p_even"] * teacher_weights[item["agent_id"]] for item in items)
        / sum(teacher_weights[item["agent_id"]] for item in items)
        for group, items in groups.items()
    }
    challenger_components = [
        (challenger_group_values[group], weight)
        for group, weight in (("core", 0.60), ("direction", 0.20), ("counter", 0.20))
        if groups[group]
    ]
    component_total = sum(weight for _, weight in challenger_components)
    challenger_agents = (
        sum(value * weight for value, weight in challenger_components) / component_total
        if component_total else 0.5
    )
    council = row["council_p_even"]
    council_weight = row["council_weight"]
    challenger_raw = (1.0 - council_weight) * challenger_agents + council_weight * council

    votes_even = sum(item.get("vote") == "EVEN" for item in core)
    votes_odd = sum(item.get("vote") == "ODD" for item in core)
    median = statistics.median(item["p_even"] for item in core)
    candidate = "EVEN" if votes_even >= 4 else "ODD" if votes_odd >= 4 else "WAIT"
    if (candidate == "EVEN" and median <= 0.5) or (candidate == "ODD" and median >= 0.5):
        candidate = "WAIT"
    if (candidate == "EVEN" and challenger_raw < 0.5) or (candidate == "ODD" and challenger_raw > 0.5):
        challenger = baseline_agents
    else:
        challenger = challenger_raw

    row["baseline_p_even"] = baseline_agents
    row["challenger_p_even"] = challenger
    active = baseline_agents if row["active_model"] == "baseline" else challenger
    active_with_analyst = max(0.0, min(1.0, active + row["digit_analyst_delta"]))
    if (candidate == "EVEN" and active_with_analyst < 0.5) or (candidate == "ODD" and active_with_analyst > 0.5):
        active_with_analyst = active
    row["p_even"] = active_with_analyst
    return row


def _make_ablation_row(index, active_model=None):
    agents = []
    teacher_weights = {}
    core_weights = _normalize_test_weights(index + 1)
    for group_index, group in enumerate(("core", "direction", "counter")):
        group_weights = _normalize_test_weights(index + group_index * 13 + 5)
        for agent_index, window in enumerate(TEST_WINDOWS):
            agent_id = f"{group}:{window}"
            probability = (
                0.25 + ((index * 7 + agent_index * 11) % 50) / 100.0
                if group == "core" else
                0.20 + ((index * 5 + agent_index * 13 + group_index * 7) % 61) / 100.0
            )
            item = {
                "agent_id": agent_id, "group": group, "window": window,
                "p_even": probability,
                "vote": "EVEN" if probability > 0.5 else "ODD" if probability < 0.5 else "NEUTRAL",
            }
            if group == "core":
                item["ensemble_weight"] = core_weights[agent_index]
            agents.append(item)
            teacher_weights[agent_id] = group_weights[agent_index]

    row = {
        "actual_parity": "EVEN" if index % 2 else "ODD",
        "agent_predictions": agents,
        "agent_weights": teacher_weights,
        "active_model": active_model or ("baseline" if index % 2 == 0 else "challenger"),
        "council_p_even": 0.30 + ((index * 9) % 41) / 100.0,
        "council_weight": (0.0, 0.10, 0.20, 0.35)[index % 4],
        "digit_analyst_delta": ((index % 7) - 3) * 0.002,
    }
    return _refresh_ablation_snapshot(row)


class EinsteinIntelligenceTests(unittest.TestCase):
    def test_wilson_interval_is_bounded_and_contains_point_estimate(self):
        result = wilson_interval(8, 10)
        self.assertGreaterEqual(result["lower"], 0.0)
        self.assertLessEqual(result["upper"], 1.0)
        self.assertLessEqual(result["lower"], 0.8)
        self.assertGreaterEqual(result["upper"], 0.8)

    def test_wilson_rejects_invalid_counts(self):
        self.assertIsNone(wilson_interval(11, 10)["lower"])
        self.assertIsNone(wilson_interval(0, 0)["upper"])

    def test_newey_west_returns_finite_standard_error(self):
        correlated = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] * 10
        se = newey_west_standard_error(correlated, max_lag=5)
        self.assertIsNotNone(se)
        self.assertTrue(math.isfinite(se))
        self.assertGreaterEqual(se, 0.0)
        interval = mean_confidence_interval(correlated)
        self.assertEqual(interval["method"], "Newey-West HAC (Bartlett)")
        self.assertIsNotNone(interval["lower"])

    def test_calibration_report_excludes_wait_and_computes_proper_scores(self):
        rows = [_row(0.8, True) for _ in range(8)] + [_row(0.8, False) for _ in range(2)]
        rows.append({
            "decision": "WAIT", "decision_probability": None,
            "p_even": 0.51, "actual_parity": "EVEN", "brier": 0.2401,
        })
        report = calibration_report(rows)
        self.assertEqual(report["samples"], 10)
        self.assertAlmostEqual(report["accuracy"], 0.8)
        self.assertAlmostEqual(report["brier"], 0.16)
        self.assertGreaterEqual(report["ece"], 0.0)
        self.assertEqual(sum(item["samples"] for item in report["bins"]), 10)

    def test_nearest_neighbor_reference_requires_evidence_and_uses_wilson_lower(self):
        insufficient = expected_value_reference([_row(0.7, True)] * 10, 0.7)
        self.assertFalse(insufficient["ready"])
        rows = [_row(0.7, i < 42) for i in range(50)]
        reference = expected_value_reference(rows, 0.7)
        self.assertTrue(reference["ready"])
        self.assertEqual(reference["samples"], 50)
        self.assertLess(reference["lower_probability"], reference["point_probability"])

    def test_ev_reference_can_use_more_than_five_hundred_chronological_samples(self):
        rows = [_row(0.72, index % 5 != 0) for index in range(1_200)]
        reference = expected_value_reference(
            rows,
            0.72,
            predicted_decision="EVEN",
            neighbors=1_000,
            minimum_samples=1_000,
        )
        self.assertTrue(reference["ready"])
        self.assertEqual(reference["samples"], 1_000)
        self.assertEqual(reference["minimum_samples"], 1_000)

    def test_ev_calibration_never_mixes_even_and_odd_decisions(self):
        rows = [_row(0.8, True, decision="EVEN") for _ in range(35)]
        rows += [_row(0.8, False, decision="ODD") for _ in range(35)]
        even_reference = expected_value_reference(
            rows, 0.8, predicted_decision="EVEN", minimum_samples=30
        )
        odd_reference = expected_value_reference(
            rows, 0.8, predicted_decision="ODD", minimum_samples=30
        )
        self.assertTrue(even_reference["ready"])
        self.assertTrue(odd_reference["ready"])
        self.assertEqual(even_reference["samples"], 35)
        self.assertEqual(odd_reference["samples"], 35)
        self.assertAlmostEqual(even_reference["point_probability"], 1.0)
        self.assertAlmostEqual(odd_reference["point_probability"], 0.0)

    def test_ev_formula_uses_gross_payout_minus_entry_cost(self):
        reference = {"ready": True, "lower_probability": 0.60}
        passed = expected_value_gate(reference, ask_price=1.0, gross_payout=2.0)
        self.assertAlmostEqual(passed["expected_value"], 0.20)
        self.assertTrue(passed["passed"])
        blocked = expected_value_gate(reference, ask_price=1.0, gross_payout=1.5)
        self.assertAlmostEqual(blocked["expected_value"], -0.10)
        self.assertFalse(blocked["passed"])

    def test_ev_reference_uses_more_conservative_wilson_hac_lower_bound(self):
        rows = [_row(0.8, True) for _ in range(42)] + [_row(0.8, False) for _ in range(8)]
        reference = expected_value_reference(rows, 0.8)
        self.assertTrue(reference["ready"])
        self.assertIn("hac_standard_error", reference)
        self.assertLessEqual(reference["lower_probability"], reference["wilson_lower_probability"])
        self.assertLessEqual(reference["lower_probability"], reference["hac_lower_probability"])
        self.assertGreaterEqual(reference["lower_probability"], 0.0)

    def test_hac_calibration_preserves_chronological_order_after_neighbor_selection(self):
        from einstein_intelligence import mean_confidence_interval

        rows = [_row(0.79, bool(index % 2)) for index in range(25)]
        rows += [_row(0.80, True) for _ in range(25)]
        chronological_successes = [float(row["actual_parity"] == "EVEN") for row in rows]
        expected_se = mean_confidence_interval(chronological_successes)["standard_error"]
        reference = expected_value_reference(rows, 0.80, neighbors=50, minimum_samples=30)
        self.assertTrue(reference["ready"])
        self.assertAlmostEqual(reference["hac_standard_error"], expected_se, places=12)

    def test_uncertainty_entropy_includes_certain_zero_and_one_probabilities(self):
        report = uncertainty_report([
            {"group": "core", "p_even": 0.0},
            {"group": "core", "p_even": 0.5},
        ], decision="WAIT", p_even=0.5)
        self.assertAlmostEqual(report["mean_binary_entropy"], 0.5, places=5)

    def test_ev_gate_fails_closed_without_calibration(self):
        result = expected_value_gate(
            {"ready": False, "reason": "calibração insuficiente"},
            ask_price=1.0, gross_payout=2.0,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "INSUFFICIENT_CALIBRATION")

    def test_ablation_reconstructs_both_models_on_250_full_snapshots(self):
        rows = [_make_ablation_row(index) for index in range(250)]
        report = contribution_report(rows)

        self.assertEqual(report["reconstruction_status"], "MATCHED")
        self.assertEqual(report["samples"], 250)
        self.assertEqual(report["candidate_rows"], 250)
        self.assertEqual(report["reconstruction_samples"], 250)
        self.assertEqual(report["reconstruction_verified_samples"], 250)
        self.assertEqual(report["reconstruction_missing_samples"], 0)
        self.assertEqual(report["reconstruction_mismatched_samples"], 0)
        self.assertAlmostEqual(report["reconstruction_coverage"], 1.0)
        self.assertLessEqual(report["reconstruction_max_abs_error"], 1e-12)
        self.assertEqual(report["reconstruction_by_model"]["baseline"]["samples"], 250)
        self.assertEqual(report["reconstruction_by_model"]["challenger"]["samples"], 250)
        self.assertEqual(len(report["agents"]), 18)
        self.assertTrue(all(item["samples"] == 250 for item in report["agents"]))
        self.assertEqual(len(report["groups"]), 3)
        self.assertTrue(all(item["samples"] == 250 for item in report["groups"]))

    def test_ablation_detects_harmful_agent_and_keeps_prediction_unchanged(self):
        agents = []
        weights = {}
        core_weights = [0.15, 0.25, 0.15, 0.15, 0.15, 0.15]
        for group in ("core", "direction", "counter"):
            for index, window in enumerate(TEST_WINDOWS):
                agent_id = f"{group}:{window}"
                item = {
                    "agent_id": agent_id,
                    "group": group,
                    "window": window,
                    "p_even": 0.01 if agent_id == "core:25" else 0.95,
                }
                if group == "core":
                    item["ensemble_weight"] = core_weights[index]
                agents.append(item)
                weights[agent_id] = core_weights[index] if group == "core" else 1.0 / 6.0

        row = _refresh_ablation_snapshot({
            "actual_parity": "EVEN",
            "agent_predictions": agents,
            "agent_weights": weights,
            "active_model": "challenger",
            "council_p_even": 0.95,
            "council_weight": 0.20,
            "digit_analyst_delta": 0.0,
        })
        original_prediction = row["p_even"]
        report = contribution_report([dict(row) for _ in range(40)])
        harmful = next(item for item in report["agents"] if item["id"] == "core:25")

        self.assertEqual(report["reconstruction_status"], "MATCHED")
        self.assertEqual(report["samples"], 40)
        self.assertEqual(harmful["status"], "NEGATIVE_CONTRIBUTION")
        self.assertLess(harmful["mean_brier_increase_when_removed"], 0.0)
        self.assertEqual(report["decision_effect"], "DIAGNOSTIC_ONLY")
        self.assertEqual(row["p_even"], original_prediction)

    def test_ablation_checks_inactive_challenger_reconstruction(self):
        row = _make_ablation_row(4, active_model="baseline")
        row["challenger_p_even"] = min(1.0, row["challenger_p_even"] + 0.02)
        report = contribution_report([row])

        self.assertEqual(report["reconstruction_status"], "CHECK_REQUIRED")
        self.assertEqual(report["reconstruction_samples"], 1)
        self.assertEqual(report["reconstruction_verified_samples"], 0)
        self.assertEqual(report["reconstruction_mismatched_samples"], 1)
        self.assertEqual(report["samples"], 0)
        self.assertGreater(report["reconstruction_max_abs_error"], 0.01)

    def test_ablation_rejects_missing_teacher_weight(self):
        row = _make_ablation_row(8)
        del row["agent_weights"]["direction:10"]
        report = contribution_report([row])

        self.assertEqual(report["reconstruction_status"], "CHECK_REQUIRED")
        self.assertEqual(report["reconstruction_samples"], 0)
        self.assertEqual(report["reconstruction_missing_samples"], 1)
        self.assertEqual(report["invalid_agent_rows"], 1)
        self.assertEqual(report["samples"], 0)
        self.assertIn("MISSING_TEACHER_AGENT_WEIGHT", report["reconstruction_issue_counts"])

    def test_ablation_rejects_duplicate_agent_ids(self):
        row = _make_ablation_row(12)
        row["agent_predictions"].append(dict(row["agent_predictions"][0]))
        report = contribution_report([row])

        self.assertEqual(report["reconstruction_status"], "CHECK_REQUIRED")
        self.assertEqual(report["reconstruction_missing_samples"], 1)
        self.assertIn("DUPLICATE_AGENT_ID", report["reconstruction_issue_counts"])

    def test_ablation_accepts_zero_weight_placeholders_for_unready_direction_agents(self):
        row = _make_ablation_row(16)
        row["agent_predictions"] = [
            item for item in row["agent_predictions"]
            if item["agent_id"] != "direction:1000"
        ]
        for agent_id in (
            "direction:10", "direction:25", "direction:50",
            "direction:75", "direction:100",
        ):
            row["agent_weights"][agent_id] = 0.2
        row["agent_weights"]["direction:1000"] = 0.0
        _refresh_ablation_snapshot(row)
        report = contribution_report([row])
        self.assertEqual(report["reconstruction_status"], "MATCHED")
        self.assertEqual(report["samples"], 1)

    def test_regime_detector_uses_hac_and_flags_large_recent_degradation(self):
        rows = [{"brier": 0.05} for _ in range(30)] + [{"brier": 0.40} for _ in range(30)]
        report = regime_report(rows)
        self.assertEqual(report["status"], "DRIFT_ALERT")
        self.assertAlmostEqual(report["delta"], 0.35)
        self.assertLessEqual(report["hac_lower_95"], report["delta"])
        self.assertLessEqual(report["hac_upper_95"], 1.0)
        self.assertEqual(report["decision_effect"], "ADVISORY_ONLY")

    def test_uncertainty_agent_is_advisory_and_reports_disagreement(self):
        agents = [
            {"group": "core", "p_even": 0.9},
            {"group": "direction", "p_even": 0.1},
            {"group": "counter", "p_even": 0.5},
        ] * 6
        report = uncertainty_report(agents, decision="EVEN", p_even=0.8)
        self.assertEqual(report["agents"], 18)
        self.assertIn(report["status"], {"HIGH_UNCERTAINTY", "MODERATE_UNCERTAINTY"})
        self.assertEqual(report["decision_effect"], "ADVISORY_ONLY")

    def test_economic_report_and_integrity_checks_recompute_ev(self):
        trades = [{
            "trade_id": "contract-1", "profit": 0.2, "stake": 1.0,
            "prediction_probability": 0.6, "ask_price": 1.0, "payout": 2.0,
            "expected_value": 0.2,
        }]
        report = economic_report(trades)
        self.assertAlmostEqual(report["return_on_stake"], 0.2)
        self.assertAlmostEqual(report["mean_expected_value"], 0.2)
        integrity = data_integrity_report(trades)
        self.assertEqual(integrity["ev_recalculations"], 1)
        self.assertEqual(integrity["issues"], [])
        self.assertFalse(integrity["deriv_reconciled"])

    def test_supervisor_aggregates_modules_without_claiming_improvement(self):
        rows = [_row(0.8, i < 45) for i in range(50)]
        report = build_intelligence_report(
            rows, [], current_probability=0.8,
            current_agents=[{"group": "core", "p_even": 0.8}],
            current_decision="EVEN", p_even=0.8,
        )
        self.assertIn("calibration", report)
        self.assertIn("contribution", report)
        self.assertIn("regime", report)
        self.assertIn("economics", report)
        self.assertFalse(report["supervisor"]["improvement_claim_allowed"])
        self.assertEqual(report["supervisor"]["core_quorum_required"], "4/6")


    def test_ablation_accepts_professor_only_statistician_without_ensemble_weight(self):
        row = _make_ablation_row(21)
        row["agent_predictions"].append({
            "agent_id": "statistician:0",
            "group": "statistician",
            "window": 0,
            "p_even": 0.61,
            "vote": "EVEN",
        })
        report = contribution_report([row])

        self.assertEqual(report["reconstruction_status"], "MATCHED")
        self.assertEqual(report["samples"], 1)
        self.assertEqual(len(report["agents"]), 18)
        self.assertEqual(len(report["groups"]), 3)
        self.assertEqual(report["decision_effect"], "DIAGNOSTIC_ONLY")



if __name__ == "__main__":
    unittest.main()
