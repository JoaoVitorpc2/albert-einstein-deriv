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


    def test_time_machine_gate_requires_active_model_sample_brier_and_wilson(self):
        report = {
            "passed": True,
            "validates_active_model": True,
            "method": "walk_forward_prequential",
            "test_forecasts": 250,
            "decisive_forecasts": 120,
            "test_brier": 0.24,
            "wilson_lower_95": 0.51,
        }
        self.assertTrue(main._time_machine_trade_gate(report)[0])

        diagnostic_only = dict(report, validates_active_model=False)
        self.assertFalse(main._time_machine_trade_gate(diagnostic_only)[0])
        too_few = dict(report, test_forecasts=249)
        self.assertFalse(main._time_machine_trade_gate(too_few)[0])
        too_few_decisions = dict(report, decisive_forecasts=99)
        self.assertFalse(main._time_machine_trade_gate(too_few_decisions)[0])
        high_brier = dict(report, test_brier=0.25)
        self.assertFalse(main._time_machine_trade_gate(high_brier)[0])
        missing_brier = dict(report)
        missing_brier.pop("test_brier")
        self.assertFalse(main._time_machine_trade_gate(missing_brier)[0])
        low_wilson = dict(report, wilson_lower_95=0.50)
        self.assertFalse(main._time_machine_trade_gate(low_wilson)[0])
        missing_wilson = dict(report)
        missing_wilson.pop("wilson_lower_95")
        self.assertFalse(main._time_machine_trade_gate(missing_wilson)[0])

    def test_time_machine_approval_requires_brier_and_wilson(self):
        digits = [
            (index % 2) * 2 + (0 if index % 2 == 0 else 1)
            for index in range(600)
        ]
        session = main.NeuralSession(self.client_id, self.symbol)
        report = session.seed(digits)["time_machine"]
        self.assertTrue(report["passed"])
        self.assertLess(report["test_brier"], 0.25)
        self.assertGreater(report["wilson_lower_95"], 0.50)

        weak_brier = dict(report, test_brier=0.25)
        self.assertFalse(main._time_machine_trade_gate(weak_brier)[0])
        weak_wilson = dict(report, wilson_lower_95=0.50)
        self.assertFalse(main._time_machine_trade_gate(weak_wilson)[0])

    def test_live_time_machine_requires_brier_and_wilson(self):
        high_brier_session = main.NeuralSession(self.client_id, self.symbol)
        high_brier_session.ensemble_rolling.extend(
            {
                "brier": 1.0,
                "p_even": 1.0,
                "actual_parity": "ODD",
                "decision": "ODD",
                "decision_hit": 1.0,
            }
            for _ in range(main.TIME_MACHINE_MIN_TEST)
        )
        high_brier_session._refresh_live_validation()
        high_brier_report = high_brier_session.time_machine_report
        self.assertFalse(high_brier_report["passed"])
        self.assertEqual(high_brier_report["test_brier"], 1.0)
        self.assertIn("Brier", high_brier_report["reason"])
        self.assertFalse(main._time_machine_trade_gate(high_brier_report)[0])

        low_wilson_session = main.NeuralSession(self.client_id, self.symbol)
        low_wilson_session.ensemble_rolling.extend(
            {
                "brier": 0.2401,
                "p_even": 0.51 if index % 2 == 0 else 0.49,
                "actual_parity": "EVEN" if index % 2 == 0 else "ODD",
                "decision": "EVEN",
                "decision_hit": 1.0 if index % 2 == 0 else 0.0,
            }
            for index in range(main.TIME_MACHINE_MIN_TEST)
        )
        low_wilson_session._refresh_live_validation()
        low_wilson_report = low_wilson_session.time_machine_report
        self.assertFalse(low_wilson_report["passed"])
        self.assertLess(low_wilson_report["test_brier"], 0.25)
        self.assertLessEqual(low_wilson_report["wilson_lower_95"], 0.50)
        self.assertIn("Wilson", low_wilson_report["reason"])

    def test_live_time_machine_reports_metrics_before_250_forecasts(self):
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
        self.assertAlmostEqual(report["test_brier"], 0.09)
        self.assertIsNotNone(report["wilson_lower_95"])
        self.assertFalse(report["passed"])
        self.assertIn("1/250", report["reason"])

    def test_reseeded_existing_weights_are_not_unlocked_by_a_separate_historical_model(self):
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
        self.assertEqual(len(session.ensemble_rolling), 0)

        result = session.process_tick(1, 0)
        self.assertFalse(result["eligible_for_demo_trade"])
        self.assertIn("250 novas previsões ao vivo", result["trade_block_reason"])

    def test_short_history_does_not_relabel_training_rows_as_live_oos(self):
        rng = random.Random(811)
        digits = [rng.randrange(10) for _ in range(500)]
        session = main.NeuralSession(self.client_id, self.symbol)
        seed_info = session.seed(digits)
        self.assertFalse(seed_info["time_machine"]["passed"])
        self.assertEqual(len(session.ensemble_rolling), 0)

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

    def test_trade_block_reason_enforces_network_warmup_and_time_machine(self):
        base = dict(
            math_ok=True, tick_gaps=0, full_ensemble=True,
            all_models_ready=False, ensemble_n=10,
            recent_brier=None, decision="EVEN",
            votes_even=4, votes_odd=2, votes_required=4,
            require_brier_improvement=False, time_machine_ok=True,
            time_machine_reason="Máquina do Tempo ainda não aprovada.",
            brier_pass=True,
        )
        warmup_reason = main._trade_block_reason(**base)
        self.assertIn("50 avaliações reais", warmup_reason)

        base["all_models_ready"] = True
        base["ensemble_n"] = 250
        base["time_machine_ok"] = False
        machine_reason = main._trade_block_reason(**base)
        self.assertIn("Máquina do Tempo", machine_reason)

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
        self.assertEqual(len(session.ensemble_rolling), 0)
        self.assertIn("digit_analyst", report)
        self.assertEqual(report["digit_analyst"]["samples"], report["test_forecasts"])
        self.assertEqual(report["digit_analyst"]["minimum_samples"], 250)
        self.assertEqual(len(session.history), 600)
        self.assertIsNone(session.ensemble_pending)
        self.assertIsNone(session.council.pending)

    def test_random_fixture_does_not_pass_without_wilson_edge(self):
        rng = random.Random(123)
        digits = [rng.randrange(10) for _ in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        result = session.seed(digits)
        report = result["time_machine"]
        self.assertGreaterEqual(report["test_forecasts"], 250)
        self.assertGreaterEqual(report["decisive_forecasts"], 100)
        self.assertFalse(report["passed"])
        if report["test_brier"] >= 0.25:
            self.assertIn("Brier", report["reason"])
        else:
            self.assertLessEqual(report["wilson_lower_95"], 0.50)
            self.assertIn("Wilson", report["reason"])
        self.assertTrue(report["validates_active_model"])

    def test_state_round_trip_preserves_council_and_time_machine(self):
        rng = random.Random(9)
        digits = [rng.randrange(10) for _ in range(600)]
        session = main.NeuralSession(self.client_id, self.symbol)
        session.seed(digits)
        restored = main.NeuralSession.from_state_dict(session.state_dict())
        self.assertEqual(restored.council.n, session.council.n)
        self.assertEqual(restored.time_machine_report["method"], "walk_forward_prequential")
        self.assertTrue(restored.time_machine_report["validates_active_model"])
        self.assertEqual(restored.digit_analyst.total_evaluated, session.digit_analyst.total_evaluated)
        self.assertEqual(list(restored.digit_analyst.transition_pairs), list(session.digit_analyst.transition_pairs))
        self.assertEqual(len(restored.history), len(session.history))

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
        # Com contexto inicial reduzido, o bandido tambem recebe feedback
        # assim que os 18 agentes ficam ativos; isso nao muda o quorum 4/6.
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
        shadow = {
            "direction": {"active": 6, "votes_even": 6, "votes_odd": 0, "mean_p_even": 0.90, "agents": []},
            "counter": {"active": 6, "votes_even": 6, "votes_odd": 0, "mean_p_even": 0.90, "agents": []},
        }
        result = session._predict_ensemble(modules, shadow)
        self.assertAlmostEqual(result["combined_agents_probability_even"], 0.72, places=6)
        self.assertEqual(result["decision"], "EVEN")
        self.assertEqual(result["shadow_active"], 12)
        self.assertEqual(len(result["rl_context"]), main.ContextualBandit.CONTEXT_SIZE)
        self.assertIn("digit_analyst", result)
        self.assertEqual(result["votes_even"], 4)
        self.assertEqual(result["votes_odd"], 2)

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

if __name__ == "__main__":
    unittest.main()
