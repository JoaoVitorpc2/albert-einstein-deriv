import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class EinsteinEngineTests(unittest.TestCase):
    def setUp(self):
        self.client_id = "testclient123"
        self.symbol = "R_10"

    def test_feature_vectors_accept_progressive_long_context(self):
        history = [i % 10 for i in range(250)]
        for window in main.WINDOWS:
            vector = main._feature_vector(history, window)
            self.assertEqual(len(vector), main.FEATURE_COUNT)
            self.assertTrue(all(main._is_finite_number(value) for value in vector))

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
        self.assertGreaterEqual(report["training_ticks"], 350)
        self.assertGreaterEqual(report["test_forecasts"], 250)
        self.assertTrue(report["passed"])
        self.assertEqual(len(session.history), 600)
        self.assertIsNone(session.ensemble_pending)
        self.assertIsNone(session.council.pending)

    def test_random_data_is_not_assumed_to_have_an_edge(self):
        rng = random.Random(123)
        digits = [rng.randrange(10) for _ in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        result = session.seed(digits)
        report = result["time_machine"]
        self.assertGreaterEqual(report["test_forecasts"], 250)
        # Random streams are not guaranteed to fail every sample, but this fixed
        # deterministic fixture must not be labelled a predictive edge.
        self.assertFalse(report["passed"])

    def test_state_round_trip_preserves_council_and_time_machine(self):
        rng = random.Random(9)
        digits = [rng.randrange(10) for _ in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        session.seed(digits)
        restored = main.NeuralSession.from_state_dict(session.state_dict())
        self.assertEqual(restored.council.n, session.council.n)
        self.assertEqual(restored.time_machine_report["method"], "walk_forward_prequential")
        self.assertEqual(len(restored.history), len(session.history))

    def test_shadow_agents_are_diagnostic_and_do_not_change_main_vote_rule(self):
        session = main.NeuralSession(self.client_id, self.symbol)
        rng = random.Random(101)
        result = None
        for seq in range(1, 270):
            result = session.process_tick(seq, rng.randrange(10))
        shadow = result["ensemble"]["shadow"]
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
        # Os seis originais definem o lado candidato pelo quorum 4/6.
        # Após o aquecimento, o bandido pode apenas vetar esse lado e pedir WAIT.
        candidate = (
            "EVEN" if result["ensemble"]["votes_even"] >= 4
            else "ODD" if result["ensemble"]["votes_odd"] >= 4
            else "WAIT"
        )
        self.assertIn(result["ensemble"]["decision"], (candidate, "WAIT"))
        if result["ensemble"]["decision"] == "WAIT" and candidate != "WAIT":
            self.assertTrue(result["ensemble"]["bandit"]["veto_reason"])
        self.assertTrue(shadow["comparison"]["diagnostic_only"])
        # O bandido so aprende com os 18 agentes ativos simultaneamente.
        self.assertLess(result["ensemble"]["bandit"]["samples"], 50)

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
        shadow = {
            "direction": {"active": 6, "votes_even": 6, "votes_odd": 0, "mean_p_even": 0.90, "agents": []},
            "counter": {"active": 6, "votes_even": 6, "votes_odd": 0, "mean_p_even": 0.90, "agents": []},
        }
        result = session._predict_ensemble(modules, shadow)
        self.assertAlmostEqual(result["combined_agents_probability_even"], 0.72, places=6)
        self.assertEqual(result["decision"], "EVEN")
        self.assertEqual(result["shadow_active"], 12)
        self.assertEqual(len(result["rl_context"]), main.ContextualBandit.CONTEXT_SIZE)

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


if __name__ == "__main__":
    unittest.main()
