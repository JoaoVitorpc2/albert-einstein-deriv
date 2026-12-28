"""Prequential regime intelligence for the Albert Einstein AI.

The RIA starts analysing on the first observed tick. Agent multipliers and
probability overlays are frozen before the next tick, then updated only after
the exact successor is observed. It adjusts predictive weights/confidence but
does not add a voter or replace the 4/6 directional quorum. It never authorizes
or vetoes a trade.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from typing import Any


WINDOWS = (10, 25, 50, 75, 100, 1000)
GROUPS = ("core", "direction", "counter")
LAYER_NAMES = (
    "parity",
    "digit_distribution",
    "transition",
    "consensus",
    "ensemble",
    "ensemble_reliability",
)
MAX_RECENT = 120
MAX_REGIME_AGENT_ROWS = 1200
MAX_EVENTS = 40
EPSILON = 1e-12


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _new_stats() -> dict[str, Any]:
    return {"n": 0, "correct": 0, "brier_sum": 0.0, "log_loss_sum": 0.0, "recent": []}


def _mean(values: list[float]) -> float | None:
    clean = [float(value) for value in values if _finite(value)]
    return math.fsum(clean) / len(clean) if clean else None


def _distribution(digits: list[int], alpha: float = 0.5) -> list[float]:
    counts = [0] * 10
    for digit in digits:
        if isinstance(digit, int) and not isinstance(digit, bool) and 0 <= digit <= 9:
            counts[digit] += 1
    denominator = len(digits) + 10.0 * alpha
    if denominator <= 0:
        return [0.1] * 10
    return [(count + alpha) / denominator for count in counts]


def _p_even(digits: list[int], alpha: float = 1.0) -> float:
    even = sum(1 for digit in digits if digit % 2 == 0)
    return _clamp((even + alpha) / (len(digits) + 2.0 * alpha))


def _total_variation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    return _clamp(0.5 * math.fsum(abs(float(a) - float(b)) for a, b in zip(left, right)))


def _layer_summary(stats: dict[str, Any]) -> dict[str, Any]:
    recent = stats.get("recent", [])
    recent = recent if isinstance(recent, list) else []
    hits = [float(row["hit"]) for row in recent if isinstance(row, dict) and _finite(row.get("hit"))]
    briers = [float(row["brier"]) for row in recent if isinstance(row, dict) and _finite(row.get("brier"))]
    n = max(0, int(stats.get("n", 0) or 0))
    brier_sum = float(stats.get("brier_sum", 0.0) or 0.0)
    log_loss_sum = float(stats.get("log_loss_sum", 0.0) or 0.0)
    correct = max(0, int(stats.get("correct", 0) or 0))
    return {
        "samples": n,
        "recent_samples": len(hits),
        "accuracy": _mean(hits),
        "recent_accuracy": _mean(hits),
        "brier": brier_sum / n if n else None,
        "recent_brier": _mean(briers),
        "log_loss": log_loss_sum / n if n else None,
        "lifetime_accuracy": correct / n if n else None,
        "status": "LEARNING_FROM_FIRST_RESULT" if n else "AWAITING_FIRST_SUCCESSOR",
    }


class RegimeIntelligence:
    """Multi-layer change detector with strict one-step prequential feedback."""

    VERSION = 1

    def __init__(self, symbol: str = "UNKNOWN") -> None:
        self.symbol = str(symbol or "UNKNOWN")[:24]
        self.last_seq = 0
        self.history_tail: deque[int] = deque(maxlen=1000)
        self.layer_stats = {name: _new_stats() for name in LAYER_NAMES}
        self.agent_stats: dict[str, dict[str, Any]] = {
            f"{group}:{window}": _new_stats()
            for group in GROUPS for window in WINDOWS
        }
        self.agent_stats["statistician:0"] = _new_stats()
        self.regime_agent_stats: dict[str, dict[str, Any]] = {}
        self.regime_layer_stats: dict[str, dict[str, Any]] = {}
        self.pending: dict[str, Any] | None = None
        self.prepared_context: dict[str, Any] | None = None
        self.total_staged = 0
        self.total_resolved = 0
        self.total_unpaired = 0
        self.invalid_forecasts = 0
        self.sequence_epochs = 0
        self.regime_number = 0
        self.regime_id = f"{self.symbol}-R0000"
        self.regime_started_seq = 0
        self.alert_candidate_streak = 0
        self.alert_active = False
        self.events: deque[dict[str, Any]] = deque(maxlen=MAX_EVENTS)
        self.last_resolution: dict[str, Any] | None = None
        self.last_report: dict[str, Any] = self._empty_report()

    def _empty_report(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "name": "Albert Einstein Regime Intelligence Agent",
            "status": "READY_NO_TICKS",
            "monitoring_active": True,
            "monitoring_started_without_sample_gate": True,
            "symbol": self.symbol,
            "regime_id": self.regime_id,
            "regime_number": self.regime_number,
            "history_samples": 0,
            "change_score": 0.0,
            "confidence": 0.0,
            "shift_metrics": {},
            "layers": {name: _layer_summary(stats) for name, stats in self.layer_stats.items()},
            "agent_feedback": self._agent_feedback(),
            "prequential": self._prequential_summary(),
            "decision_effect": "PREQUENTIAL_ADAPTIVE_WEIGHTS_AND_PROBABILITY",
            "influence_enabled": True,
            "sample_gate_enabled": False,
            "adaptive_policy": self.adaptive_policy([], [], 0.5, "WAIT"),
            "warning": "O monitor inicia no primeiro tick; a confiança aumenta somente com resultados observados.",
        }

    def _prequential_summary(self) -> dict[str, Any]:
        return {
            "staged": self.total_staged,
            "resolved": self.total_resolved,
            "unpaired": self.total_unpaired,
            "invalid_forecasts": self.invalid_forecasts,
            "sequence_epochs": self.sequence_epochs,
            "pending_seq": int(self.pending["seq"]) if isinstance(self.pending, dict) else None,
            "last_resolution": self.last_resolution,
            "method": "strict_next_tick_frozen_forecasts",
        }

    def _agent_feedback(self) -> dict[str, Any]:
        output: dict[str, Any] = {}
        try:
            weight_map = self.adaptive_agent_weight_map()
        except Exception:
            # O painel de feedback não pode propagar uma falha da política adaptativa.
            weight_map = {
                agent_id: 1.0 for agent_id in self.agent_stats
                if agent_id != "statistician:0"
            }
        for agent_id, stats in self.agent_stats.items():
            global_summary = _layer_summary(stats)
            regime_key = f"{self.regime_id}|{agent_id}"
            regime_summary = _layer_summary(self.regime_agent_stats.get(regime_key, _new_stats()))
            output[agent_id] = {
                "regime_id": self.regime_id,
                "global_samples": global_summary["samples"],
                "global_accuracy": global_summary["lifetime_accuracy"],
                "global_brier": global_summary["brier"],
                "regime_samples": regime_summary["samples"],
                "regime_accuracy": regime_summary["lifetime_accuracy"],
                "regime_brier": regime_summary["brier"],
                "adaptive_weight_multiplier": float(weight_map.get(agent_id, 1.0)),
                "influence_active": agent_id != "statistician:0",
                "status": "REGIME_BASELINE_STARTING" if not regime_summary["samples"] else "REGIME_FEEDBACK_AVAILABLE",
            }
        return output

    @staticmethod
    def _clean_agents(rows: Any) -> list[dict[str, Any]]:
        clean: list[dict[str, Any]] = []
        seen: set[str] = set()
        if not isinstance(rows, list):
            return clean
        for item in rows:
            if not isinstance(item, dict):
                continue
            agent_id = str(item.get("agent_id", "")).strip()[:120]
            group = str(item.get("group", "")).strip()[:40]
            probability = item.get("p_even")
            if (
                not agent_id or agent_id in seen
                or group not in (*GROUPS, "statistician")
                or not _finite(probability)
                or not 0.0 <= float(probability) <= 1.0
            ):
                continue
            seen.add(agent_id)
            clean.append({
                "agent_id": agent_id,
                "group": group,
                "window": max(0, int(item.get("window", 0) or 0)),
                "p_even": float(probability),
                "vote": str(item.get("vote", "NEUTRAL"))[:12],
                "ria_weight_multiplier": (
                    _clamp(float(item.get("ria_weight_multiplier")), 0.65, 1.35)
                    if _finite(item.get("ria_weight_multiplier")) else 1.0
                ),
            })
        return clean

    @staticmethod
    def _transition_probability(history: list[int]) -> float:
        if len(history) < 2:
            return 0.5
        previous = history[-1]
        counts = [0] * 10
        for left, right in zip(history[:-1], history[1:]):
            if left == previous:
                counts[right] += 1
        denominator = sum(counts) + 5.0
        return _clamp((math.fsum(counts[::2]) + 2.5) / denominator)

    @staticmethod
    def _transition_shift(history: list[int]) -> tuple[float, dict[str, Any]]:
        pairs = list(zip(history[:-1], history[1:]))
        recent_pairs = pairs[-25:]
        reference_pairs = pairs[-275:-25]
        if not recent_pairs:
            return 0.0, {"recent_transitions": 0, "reference_transitions": len(reference_pairs), "confidence": 0.0}
        recent_rows = [[0] * 10 for _ in range(10)]
        reference_rows = [[0] * 10 for _ in range(10)]
        for left, right in recent_pairs:
            recent_rows[left][right] += 1
        for left, right in reference_pairs:
            reference_rows[left][right] += 1
        weighted_tv: list[tuple[float, int]] = []
        for previous in range(10):
            n_recent = sum(recent_rows[previous])
            if not n_recent:
                continue
            recent_distribution = [
                (count + 0.5) / (n_recent + 5.0) for count in recent_rows[previous]
            ]
            n_reference = sum(reference_rows[previous])
            reference_distribution = (
                [(count + 0.5) / (n_reference + 5.0) for count in reference_rows[previous]]
                if n_reference else [0.1] * 10
            )
            weighted_tv.append((_total_variation(recent_distribution, reference_distribution), n_recent))
        total_weight = sum(weight for _, weight in weighted_tv)
        raw = (
            math.fsum(value * weight for value, weight in weighted_tv) / total_weight
            if total_weight else 0.0
        )
        confidence = min(1.0, len(recent_pairs) / 25.0)
        if not reference_pairs:
            confidence *= 0.5
        return _clamp(raw * confidence), {
            "recent_transitions": len(recent_pairs),
            "reference_transitions": len(reference_pairs),
            "compared_predecessor_digits": len(weighted_tv),
            "confidence": confidence,
        }

    def _performance_degradation(self) -> tuple[float, dict[str, Any]]:
        recent_rows = self.layer_stats["ensemble"].get("recent", [])
        briers = [
            float(row["brier"]) for row in recent_rows
            if isinstance(row, dict) and _finite(row.get("brier"))
        ]
        if not briers:
            return 0.0, {"samples": 0, "recent_brier": None, "reference_brier": 0.25, "confidence": 0.0}
        recent_n = min(10, max(1, len(briers) // 2))
        recent = briers[-recent_n:]
        reference = briers[:-recent_n]
        reference_brier = _mean(reference) if reference else 0.25
        recent_brier = _mean(recent) or 0.0
        delta = recent_brier - float(reference_brier)
        raw = _clamp((delta - 0.01) / 0.15)
        confidence = min(1.0, len(briers) / 10.0)
        return _clamp(raw * confidence), {
            "samples": len(briers),
            "recent_samples": len(recent),
            "recent_brier": recent_brier,
            "reference_brier": float(reference_brier),
            "delta": delta,
            "confidence": confidence,
        }

    def _diagnostics(
        self,
        history: list[int],
        agents: list[dict[str, Any]],
        ensemble_probability: float,
    ) -> dict[str, Any]:
        recent = history[-25:]
        reference = history[-275:-25]
        parity_recent = _p_even(recent)
        parity_reference = _p_even(reference) if reference else 0.5
        parity_confidence = min(1.0, len(recent) / 25.0)
        if not reference:
            parity_confidence *= 0.5
        parity_shift = _clamp(abs(parity_recent - parity_reference) * parity_confidence)

        recent_distribution = _distribution(recent)
        reference_distribution = _distribution(reference) if reference else [0.1] * 10
        distribution_confidence = min(1.0, len(recent) / 25.0)
        if not reference:
            distribution_confidence *= 0.5
        distribution_shift = _clamp(
            _total_variation(recent_distribution, reference_distribution) * distribution_confidence
        )

        transition_shift, transition_evidence = self._transition_shift(history)
        performance_shift, performance_evidence = self._performance_degradation()

        # O consenso mede os 18 agentes votantes; o Digit Statistician permanece
        # como especialista externo e recebe seu próprio feedback prequential.
        voter_agents = [item for item in agents if item["group"] in GROUPS]
        probabilities = [float(item["p_even"]) for item in voter_agents]
        if probabilities:
            mean_probability = math.fsum(probabilities) / len(probabilities)
            variance = math.fsum((value - mean_probability) ** 2 for value in probabilities) / len(probabilities)
            disagreement_std = math.sqrt(max(0.0, variance))
            votes_even = sum(value > 0.5 for value in probabilities)
            votes_odd = sum(value < 0.5 for value in probabilities)
            active_votes = votes_even + votes_odd
            agreement = max(votes_even, votes_odd) / active_votes if active_votes else 1.0
        else:
            mean_probability = 0.5
            disagreement_std = 0.0
            agreement = 0.0
        disagreement_score = _clamp(
            0.70 * _clamp(disagreement_std / 0.20)
            + 0.30 * (1.0 - agreement if probabilities else 0.0)
        )

        change_score = _clamp(
            0.24 * parity_shift
            + 0.27 * distribution_shift
            + 0.22 * transition_shift
            + 0.17 * performance_shift
            + 0.10 * disagreement_score
        )
        history_confidence = min(1.0, len(history) / 50.0)
        feedback_confidence = min(1.0, self.total_resolved / 20.0)
        confidence = _clamp(0.55 * history_confidence + 0.45 * feedback_confidence)

        return {
            "change_score": change_score,
            "confidence": confidence,
            "shift_metrics": {
                "parity_distribution": {
                    "score": parity_shift,
                    "recent_p_even": parity_recent,
                    "reference_p_even": parity_reference,
                    "recent_samples": len(recent),
                    "reference_samples": len(reference),
                    "confidence": parity_confidence,
                },
                "digit_distribution": {
                    "score": distribution_shift,
                    "total_variation": _total_variation(recent_distribution, reference_distribution),
                    "recent_samples": len(recent),
                    "reference_samples": len(reference),
                    "confidence": distribution_confidence,
                    "reference_source": "PREVIOUS_WINDOW" if reference else "UNIFORM_PRIOR",
                },
                "conditional_transitions": {
                    "score": transition_shift,
                    **transition_evidence,
                },
                "prediction_degradation": {
                    "score": performance_shift,
                    **performance_evidence,
                },
                "agent_disagreement": {
                    "score": disagreement_score,
                    "probability_stddev": disagreement_std,
                    "vote_agreement": agreement,
                    "agents_observed": len(probabilities),
                },
            },
            "consensus_probability_even": mean_probability,
            "ensemble_probability_even": ensemble_probability,
        }

    def _update_regime(self, seq: int, change_score: float) -> str:
        if change_score >= 0.60:
            self.alert_candidate_streak += 1
            if self.alert_candidate_streak >= 2 and not self.alert_active:
                self.regime_number += 1
                self.regime_id = f"{self.symbol}-R{self.regime_number:04d}"
                self.regime_started_seq = int(seq)
                self.alert_active = True
                self.events.append({
                    "type": "REGIME_SHIFT_CANDIDATE_PERSISTED",
                    "regime_id": self.regime_id,
                    "seq": int(seq),
                    "change_score": float(change_score),
                })
        else:
            # "Persistido" exige dois alertas fortes consecutivos; um WATCH
            # interrompe a sequência. Só um retorno abaixo de 0.30 encerra o alerta.
            self.alert_candidate_streak = 0
            if change_score < 0.30:
                self.alert_active = False
        return self.regime_id

    def prepare_regime(
        self,
        seq: int,
        history: list[int] | deque[int],
        agent_predictions: Any,
        base_probability: float,
    ) -> dict[str, Any]:
        """Detect the regime from the just-arrived tick before weighting its next forecast."""
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1 or seq <= self.last_seq:
            raise ValueError("Sequência inválida ao preparar o regime RIA.")
        if isinstance(self.prepared_context, dict) and int(self.prepared_context.get("seq", 0)) == seq:
            return dict(self.prepared_context)
        digits = [int(value) for value in list(history)[-1000:]]
        if any(value < 0 or value > 9 for value in digits):
            raise ValueError("RIA recebeu histórico inválido ao preparar o regime.")
        agents = self._clean_agents(agent_predictions)
        probability = (
            _clamp(float(base_probability))
            if _finite(base_probability) and 0.0 <= float(base_probability) <= 1.0
            else 0.5
        )
        diagnostics = self._diagnostics(digits, agents, probability)
        if seq != self.last_seq + 1:
            # Um intervalo sem ticks nunca pode contar como confirmação consecutiva.
            self.alert_candidate_streak = 0
        regime_id = self._update_regime(seq, float(diagnostics["change_score"]))
        self.history_tail = deque(digits, maxlen=1000)
        self.prepared_context = {
            "seq": int(seq),
            "regime_id": regime_id,
            "diagnostics": diagnostics,
        }
        return dict(self.prepared_context)

    @staticmethod
    def _stats_brier(stats: Any) -> tuple[float, int]:
        """Brier suavizado por evidência recente; ausência de dados usa 0,25."""
        if not isinstance(stats, dict):
            return 0.25, 0
        n = max(0, int(stats.get("n", 0) or 0))
        if n <= 0:
            return 0.25, 0
        brier_sum = float(stats.get("brier_sum", 0.0) or 0.0)
        if not math.isfinite(brier_sum) or not 0.0 <= brier_sum <= float(n) + 1e-9:
            return 0.25, 0
        lifetime = _clamp(brier_sum / float(n))
        recent_rows = stats.get("recent", [])
        recent = [
            float(row["brier"])
            for row in recent_rows[-40:]
            if isinstance(row, dict) and _finite(row.get("brier"))
            and 0.0 <= float(row["brier"]) <= 1.0
        ] if isinstance(recent_rows, list) else []
        estimate = (
            0.70 * lifetime + 0.30 * (math.fsum(recent) / len(recent))
            if recent else lifetime
        )
        return _clamp(estimate), n

    def _adaptive_multipliers(
        self,
        identifiers: list[str],
        global_stats: dict[str, dict[str, Any]],
        regime_stats: dict[str, dict[str, Any]],
    ) -> dict[str, float]:
        """Converte Brier prequential já observado em multiplicadores conservadores."""
        unique_ids = list(dict.fromkeys(str(item) for item in identifiers if str(item)))
        if not unique_ids:
            return {}
        estimates: dict[str, float] = {}
        sample_counts: dict[str, int] = {}
        for identifier in unique_ids:
            global_brier, global_n = self._stats_brier(global_stats.get(identifier))
            local_brier, local_n = self._stats_brier(
                regime_stats.get(f"{self.regime_id}|{identifier}")
            )
            if local_n:
                estimate = (8.0 * global_brier + float(local_n) * local_brier) / (8.0 + float(local_n))
            else:
                estimate = global_brier
            estimates[identifier] = _clamp(estimate)
            sample_counts[identifier] = global_n

        reference_brier = math.fsum(estimates.values()) / len(estimates)
        raw: dict[str, float] = {}
        for identifier, estimate in estimates.items():
            n = sample_counts[identifier]
            maturity = float(n) / (float(n) + 4.0) if n else 0.0
            log_skill = _clamp((reference_brier - estimate) * 2.5, -0.50, 0.50)
            raw[identifier] = math.exp(log_skill * maturity)

        raw_mean = math.fsum(raw.values()) / len(raw)
        if not math.isfinite(raw_mean) or raw_mean <= 0.0:
            return {identifier: 1.0 for identifier in unique_ids}
        normalized = {
            identifier: value / raw_mean
            for identifier, value in raw.items()
        }
        # Encontra por bisseção o fator comum cuja média, depois do clipping,
        # é exatamente 1. Evita que os limites alterem o peso total do grupo.
        low_scale, high_scale = 0.0, 4.0
        for _ in range(80):
            scale = (low_scale + high_scale) / 2.0
            mean_after_clip = math.fsum(
                _clamp(value * scale, 0.65, 1.35)
                for value in normalized.values()
            ) / len(normalized)
            if mean_after_clip < 1.0:
                low_scale = scale
            else:
                high_scale = scale
        scale = (low_scale + high_scale) / 2.0
        result = {
            identifier: _clamp(value * scale, 0.65, 1.35)
            for identifier, value in normalized.items()
        }
        result_mean = math.fsum(result.values()) / len(result)
        if not math.isfinite(result_mean) or abs(result_mean - 1.0) > 1e-10:
            return {identifier: 1.0 for identifier in unique_ids}
        return result

    def adaptive_agent_weight_map(self, agent_predictions: Any = None) -> dict[str, float]:
        """Multiplicadores para os mesmos 18 agentes; o especialista não ganha voto."""
        identifiers_by_group = {
            group: [f"{group}:{window}" for window in WINDOWS]
            for group in GROUPS
        }
        for row in self._clean_agents(agent_predictions):
            group = row["group"]
            # O Digit Statistician recebe auditoria, mas não pertence aos 18 votantes.
            if group not in identifiers_by_group:
                continue
            if row["agent_id"] not in identifiers_by_group[group]:
                identifiers_by_group[group].append(row["agent_id"])
        output: dict[str, float] = {}
        for identifiers in identifiers_by_group.values():
            output.update(self._adaptive_multipliers(
                identifiers, self.agent_stats, self.regime_agent_stats
            ))
        return output

    def adaptive_layer_weights(self) -> dict[str, float]:
        """Pesos normalizados das cinco camadas, aprendidos pelos próprios resultados."""
        names = list(LAYER_NAMES[:-1])
        multipliers = self._adaptive_multipliers(
            names, self.layer_stats, self.regime_layer_stats
        )
        total = math.fsum(multipliers.values())
        if not math.isfinite(total) or total <= 0.0:
            return {name: 1.0 / len(names) for name in names}
        return {name: multipliers[name] / total for name in names}

    def adaptive_policy(
        self,
        history: list[int] | deque[int],
        agent_predictions: Any,
        base_probability: float,
        decision: str,
        *,
        agent_weight_multipliers: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Overlay atual, calculado exclusivamente com feedback resolvido no passado."""
        digits = [
            int(value) for value in list(history)[-1000:]
            if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 9
        ]
        agents = self._clean_agents(agent_predictions)
        base = _clamp(float(base_probability)) if _finite(base_probability) else 0.5
        side = decision if decision in ("EVEN", "ODD", "WAIT") else "WAIT"
        multipliers = self.adaptive_agent_weight_map(agents)
        if isinstance(agent_weight_multipliers, dict):
            for agent_id in multipliers:
                supplied = agent_weight_multipliers.get(agent_id)
                if _finite(supplied):
                    multipliers[agent_id] = _clamp(float(supplied), 0.65, 1.35)

        group_probabilities: dict[str, float] = {}
        group_mix = {"core": 0.60, "direction": 0.20, "counter": 0.20}
        for group in GROUPS:
            rows = [row for row in agents if row["group"] == group]
            weighted = [
                (float(row["p_even"]), float(multipliers.get(row["agent_id"], 1.0)))
                for row in rows
            ]
            total = math.fsum(weight for _, weight in weighted)
            if weighted and math.isfinite(total) and total > 0.0:
                group_probabilities[group] = _clamp(
                    math.fsum(probability * weight for probability, weight in weighted) / total
                )

        available_mix = {group: group_mix[group] for group in group_probabilities}
        mix_total = math.fsum(available_mix.values())
        agent_probability = (
            _clamp(math.fsum(group_probabilities[group] * available_mix[group]
                             for group in group_probabilities) / mix_total)
            if mix_total > 0.0 else base
        )

        distribution = _distribution(digits[-100:])
        layer_probabilities = {
            "parity": _p_even(digits[-25:]),
            "digit_distribution": _clamp(math.fsum(distribution[::2])),
            "transition": self._transition_probability(digits),
            "consensus": (
                _clamp(math.fsum(float(row["p_even"]) for row in agents if row["group"] in GROUPS)
                       / max(1, sum(row["group"] in GROUPS for row in agents)))
                if any(row["group"] in GROUPS for row in agents) else base
            ),
            "ensemble": base,
        }
        layer_weights = self.adaptive_layer_weights()
        layer_probability = _clamp(math.fsum(
            layer_probabilities[name] * layer_weights[name] for name in layer_probabilities
        ))

        resolved_n = max(0, int(self.total_resolved))
        overlay_strength = 0.05 + 0.20 * (
            float(resolved_n) / (float(resolved_n) + 8.0)
        )
        target_probability = _clamp(0.65 * agent_probability + 0.35 * layer_probability)
        blended_probability = _clamp(
            (1.0 - overlay_strength) * base + overlay_strength * target_probability
        )

        reliability_stats = self.layer_stats["ensemble_reliability"]
        reliability_n = max(0, int(reliability_stats.get("n", 0) or 0))
        reliability_correct = max(0, int(reliability_stats.get("correct", 0) or 0))
        global_reliability_posterior = float(reliability_correct + 2) / float(reliability_n + 4)
        regime_reliability_stats = self.regime_layer_stats.get(
            f"{self.regime_id}|ensemble_reliability", _new_stats()
        )
        regime_reliability_n = max(0, int(regime_reliability_stats.get("n", 0) or 0))
        regime_reliability_correct = max(0, int(regime_reliability_stats.get("correct", 0) or 0))
        reliability_prior_mass = 8.0
        reliability_posterior = (
            reliability_prior_mass * global_reliability_posterior + regime_reliability_correct
        ) / (reliability_prior_mass + regime_reliability_n)
        reliability_maturity = (
            float(regime_reliability_n) / (float(regime_reliability_n) + 8.0)
        )
        target_scale = _clamp(0.75 + 0.50 * reliability_posterior, 0.75, 1.15)
        confidence_scale = 1.0 + reliability_maturity * (target_scale - 1.0)
        adjusted = _clamp(
            0.5 + (blended_probability - 0.5) * confidence_scale,
            0.000001, 0.999999,
        )
        direction_locked = False
        if side == "EVEN" and adjusted < 0.5000001:
            adjusted, direction_locked = 0.5000001, True
        elif side == "ODD" and adjusted > 0.4999999:
            adjusted, direction_locked = 0.4999999, True

        return {
            "enabled": True,
            "status": "ADAPTIVE_FROM_FIRST_FEEDBACK" if resolved_n else "LIVE_PRIOR_NO_FEEDBACK_YET",
            "decision_effect": "ADAPTIVE_AGENT_WEIGHTS_AND_PROBABILITY",
            "prequential_only": True,
            "resolved_samples": resolved_n,
            "regime_id": self.regime_id,
            "agent_weight_multipliers": multipliers,
            "layer_weights": layer_weights,
            "group_probabilities": group_probabilities,
            "agent_probability": agent_probability,
            "layer_probabilities": layer_probabilities,
            "layer_probability": layer_probability,
            "target_probability": target_probability,
            "base_probability": base,
            "blended_probability": blended_probability,
            "adjusted_probability": adjusted,
            "overlay_strength": overlay_strength,
            "reliability_samples": reliability_n,
            "reliability_regime_samples": regime_reliability_n,
            "reliability_accuracy_posterior": reliability_posterior,
            "reliability_global_accuracy_posterior": global_reliability_posterior,
            "confidence_scale": confidence_scale,
            "direction_locked_to_quorum": direction_locked,
            "quorum_direction": side,
            "weight_bounds": [0.65, 1.35],
            "note": "Probabilidades e pesos são atualizados somente após o sucessor exato observado; o quórum direcional 4/6 permanece intacto.",
        }

    def stage_forecast(
        self,
        seq: int,
        history: list[int] | deque[int],
        agent_predictions: Any,
        ensemble_probability: float,
        decision: str,
        *,
        applied_policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analyse immediately and freeze layer/agent forecasts for the next tick."""
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1 or seq <= self.last_seq:
            self.invalid_forecasts += 1
            return self.snapshot()
        digits = [int(value) for value in list(history)[-1000:]]
        if any(value < 0 or value > 9 for value in digits):
            self.invalid_forecasts += 1
            return self.snapshot()
        agents = self._clean_agents(agent_predictions)
        ensemble_p = float(ensemble_probability) if _finite(ensemble_probability) else 0.5
        ensemble_p = _clamp(ensemble_p)
        policy_snapshot = (
            dict(applied_policy)
            if isinstance(applied_policy, dict)
            else self.adaptive_policy(digits, agents, ensemble_p, decision)
        )
        if self.pending is not None:
            self.total_unpaired += 1
            self.pending = None

        parity_p = _p_even(digits[-25:])
        distribution = _distribution(digits[-100:])
        distribution_p = _clamp(math.fsum(distribution[::2]))
        transition_p = self._transition_probability(digits)
        voter_probabilities = [
            float(item["p_even"]) for item in agents if item["group"] in GROUPS
        ]
        consensus_p = (
            math.fsum(voter_probabilities) / len(voter_probabilities)
            if voter_probabilities else 0.5
        )
        recent_ensemble = self.layer_stats["ensemble"]
        history_accuracy = (int(recent_ensemble.get("correct", 0)) + 2.0) / (
            int(recent_ensemble.get("n", 0)) + 4.0
        )
        votes = [
            str(item.get("vote", "NEUTRAL"))
            for item in agents if item["group"] in GROUPS
        ]
        directional_votes = [vote for vote in votes if vote in ("EVEN", "ODD")]
        agreement = (
            max(directional_votes.count("EVEN"), directional_votes.count("ODD")) / len(directional_votes)
            if directional_votes else 0.5
        )
        margin = abs(ensemble_p - 0.5) * 2.0
        reliability_p = _clamp(
            0.50 + 0.20 * (agreement - 0.5) * 2.0
            + 0.20 * margin
            + 0.10 * (history_accuracy - 0.5) * 2.0,
            0.05, 0.95,
        )

        base_layer_probability = policy_snapshot.get("base_probability", ensemble_p)
        if not _finite(base_layer_probability) or not 0.0 <= float(base_layer_probability) <= 1.0:
            base_layer_probability = ensemble_p
        layer_forecasts = {
            "parity": parity_p,
            "digit_distribution": distribution_p,
            "transition": transition_p,
            "consensus": _clamp(consensus_p),
            # Pontua a base do Professor, não o próprio overlay do RIA.
            "ensemble": _clamp(float(base_layer_probability)),
        }
        prepared = (
            self.prepared_context
            if isinstance(self.prepared_context, dict)
            and int(self.prepared_context.get("seq", 0)) == seq
            else None
        )
        if prepared is not None:
            diagnostics = prepared["diagnostics"]
            regime_id = str(prepared["regime_id"])
            self.prepared_context = None
        else:
            if isinstance(self.prepared_context, dict):
                self.prepared_context = None
            diagnostics = self._diagnostics(digits, agents, ensemble_p)
            if seq != self.last_seq + 1:
                self.alert_candidate_streak = 0
            regime_id = self._update_regime(seq, float(diagnostics["change_score"]))
        self.history_tail = deque(digits, maxlen=1000)

        self.pending = {
            "seq": int(seq),
            "regime_id": regime_id,
            "actual_decision": str(decision) if decision in ("EVEN", "ODD") else "WAIT",
            "reliability_side": "EVEN" if ensemble_p >= 0.5 else "ODD",
            "ensemble_probability": ensemble_p,
            "layer_forecasts": dict(layer_forecasts),
            "reliability_forecast": reliability_p,
            "agent_predictions": [dict(item) for item in agents],
            "adaptive_policy": policy_snapshot,
        }
        self.last_seq = int(seq)
        self.total_staged += 1
        status = (
            "RIA_ERROR" if policy_snapshot.get("enabled") is False
            else "SHIFT_ALERT" if diagnostics["change_score"] >= 0.60
            else "SHIFT_WATCH" if diagnostics["change_score"] >= 0.30
            else "EARLY_MONITORING" if len(digits) < 25
            else "MONITORING"
        )
        report = {
            "version": self.VERSION,
            "name": "Albert Einstein Regime Intelligence Agent",
            "status": status,
            "monitoring_active": True,
            "monitoring_started_without_sample_gate": True,
            "symbol": self.symbol,
            "seq": int(seq),
            "regime_id": regime_id,
            "regime_number": self.regime_number,
            "regime_started_seq": self.regime_started_seq,
            "history_samples": len(digits),
            "change_score": float(diagnostics["change_score"]),
            "confidence": float(diagnostics["confidence"]),
            "shift_candidate_streak": self.alert_candidate_streak,
            "shift_metrics": diagnostics["shift_metrics"],
            "layers": {
                **{name: _layer_summary(self.layer_stats[name]) for name in LAYER_NAMES},
                "live_forecasts": {
                    **{
                        name: {"p_even": probability, "p_odd": 1.0 - probability}
                        for name, probability in layer_forecasts.items()
                    },
                    "ensemble_reliability": {"p_correct": reliability_p},
                },
            },
            "regime_layers": {
                name: _layer_summary(
                    self.regime_layer_stats.get(f"{regime_id}|{name}", _new_stats())
                )
                for name in LAYER_NAMES
            },
            "agent_feedback": self._agent_feedback(),
            "prequential": self._prequential_summary(),
            "adaptive_policy": policy_snapshot,
            "decision_effect": (
                "PREQUENTIAL_ADAPTIVE_WEIGHTS_AND_PROBABILITY"
                if policy_snapshot.get("enabled") is True else "DIAGNOSTIC_ONLY"
            ),
            "influence_enabled": policy_snapshot.get("enabled") is True,
            "sample_gate_enabled": False,
            "warning": (
                "O RIA adapta pesos e probabilidade desde o primeiro tick. Cada atualização "
                "usa somente resultados do sucessor exato já observado; o quórum 4/6 é preservado."
            ),
        }
        self.last_report = report
        return report

    def resolve_pending(self, seq: int, actual_digit: int) -> dict[str, Any] | None:
        """Score only the frozen forecast whose exact next tick has arrived."""
        if self.pending is None:
            return None
        pending = self.pending
        if int(seq) != int(pending["seq"]) + 1:
            self.discard_pending("NON_SUCCESSOR_TICK")
            return None
        if not isinstance(actual_digit, int) or isinstance(actual_digit, bool) or not 0 <= actual_digit <= 9:
            self.discard_pending("INVALID_TARGET")
            return None
        target_even = actual_digit % 2 == 0
        target = 1.0 if target_even else 0.0
        regime_id = str(pending.get("regime_id") or self.regime_id)
        layer_results: dict[str, Any] = {}
        for name, probability in pending["layer_forecasts"].items():
            p = _clamp(float(probability))
            brier = (p - target) ** 2
            safe_p = min(1.0 - EPSILON, max(EPSILON, p))
            log_loss = -math.log(safe_p if target_even else 1.0 - safe_p)
            hit = int((p >= 0.5) == target_even)
            self._record_stats(self.layer_stats[name], hit, brier, log_loss)
            regime_layer_key = f"{regime_id}|{name}"
            if regime_layer_key not in self.regime_layer_stats:
                self.regime_layer_stats[regime_layer_key] = _new_stats()
            self._record_stats(self.regime_layer_stats[regime_layer_key], hit, brier, log_loss)
            layer_results[name] = {"p_even": p, "hit": bool(hit), "brier": brier, "log_loss": log_loss}

        reliability_p = _clamp(float(pending.get("reliability_forecast", 0.5)))
        reliability_side = pending.get("reliability_side")
        if reliability_side not in ("EVEN", "ODD"):
            frozen_ensemble_p = _clamp(float(pending.get("ensemble_probability", 0.5)))
            reliability_side = "EVEN" if frozen_ensemble_p >= 0.5 else "ODD"
        reliability_hit = int(reliability_side == ("EVEN" if target_even else "ODD"))
        reliability_brier = (reliability_p - reliability_hit) ** 2
        reliability_safe = min(1.0 - EPSILON, max(EPSILON, reliability_p))
        reliability_loss = -math.log(
            reliability_safe if reliability_hit else 1.0 - reliability_safe
        )
        self._record_stats(
            self.layer_stats["ensemble_reliability"],
            reliability_hit, reliability_brier, reliability_loss,
        )
        reliability_regime_key = f"{regime_id}|ensemble_reliability"
        if reliability_regime_key not in self.regime_layer_stats:
            self.regime_layer_stats[reliability_regime_key] = _new_stats()
        self._record_stats(
            self.regime_layer_stats[reliability_regime_key],
            reliability_hit, reliability_brier, reliability_loss,
        )
        layer_results["ensemble_reliability"] = {
            "p_correct": reliability_p,
            "predicted_side": reliability_side,
            "hit": bool(reliability_hit),
            "brier": reliability_brier,
            "log_loss": reliability_loss,
            "scored": True,
        }

        agent_results: dict[str, Any] = {}
        for item in pending.get("agent_predictions", []):
            agent_id = str(item["agent_id"])
            p = _clamp(float(item["p_even"]))
            brier = (p - target) ** 2
            hit = int((p >= 0.5) == target_even)
            safe_p = min(1.0 - EPSILON, max(EPSILON, p))
            log_loss = -math.log(safe_p if target_even else 1.0 - safe_p)
            if agent_id not in self.agent_stats:
                self.agent_stats[agent_id] = _new_stats()
            self._record_stats(self.agent_stats[agent_id], hit, brier, log_loss)
            regime_key = f"{regime_id}|{agent_id}"
            if regime_key not in self.regime_agent_stats:
                if len(self.regime_agent_stats) >= MAX_REGIME_AGENT_ROWS:
                    self.regime_agent_stats.pop(next(iter(self.regime_agent_stats)))
                self.regime_agent_stats[regime_key] = _new_stats()
            self._record_stats(self.regime_agent_stats[regime_key], hit, brier, log_loss)
            agent_results[agent_id] = {
                "hit": bool(hit),
                "brier": brier,
                "p_even": p,
                "ria_weight_multiplier": float(item.get("ria_weight_multiplier", 1.0)),
            }

        self.total_resolved += 1
        self.pending = None
        self.last_resolution = {
            "forecast_seq": int(pending["seq"]),
            "resolved_seq": int(seq),
            "regime_id": regime_id,
            "actual_digit": int(actual_digit),
            "actual_parity": "EVEN" if target_even else "ODD",
            "layers": layer_results,
            "agents": agent_results,
            "agent_count": len(agent_results),
            "adaptive_policy_used": pending.get("adaptive_policy", {}),
            "adaptive_weights_after_resolution": self.adaptive_agent_weight_map(),
            "adaptive_layer_weights_after_resolution": self.adaptive_layer_weights(),
        }
        return self.last_resolution

    @staticmethod
    def _record_stats(stats: dict[str, Any], hit: int, brier: float, log_loss: float) -> None:
        stats["n"] = int(stats.get("n", 0)) + 1
        stats["correct"] = int(stats.get("correct", 0)) + int(hit)
        stats["brier_sum"] = float(stats.get("brier_sum", 0.0)) + float(brier)
        stats["log_loss_sum"] = float(stats.get("log_loss_sum", 0.0)) + float(log_loss)
        recent = list(stats.get("recent", []))
        recent.append({"hit": int(hit), "brier": float(brier), "log_loss": float(log_loss)})
        stats["recent"] = recent[-MAX_RECENT:]

    def discard_pending(self, reason: str = "DISCARDED") -> dict[str, Any]:
        if self.pending is not None:
            seq = int(self.pending.get("seq", 0))
            self.pending = None
            self.total_unpaired += 1
            event = {"type": "PENDING_FORECAST_DISCARDED", "seq": seq, "reason": str(reason)[:80]}
            self.events.append(event)
            return event
        return {"type": "NO_PENDING_FORECAST", "reason": str(reason)[:80]}

    def begin_sequence_epoch(self, reason: str = "HISTORICAL_RESYNC") -> dict[str, Any]:
        self.prepared_context = None
        discarded = self.discard_pending(reason)
        self.sequence_epochs += 1
        self.last_seq = 0
        self.history_tail.clear()
        return {"discarded": discarded, "sequence_epoch": self.sequence_epochs}

    def synchronize_history(self, history: list[int] | deque[int]) -> dict[str, Any]:
        """Analyse seeded context without scoring it as if it were a live forecast."""
        digits = [int(value) for value in list(history)[-1000:]]
        if any(value < 0 or value > 9 for value in digits):
            raise ValueError("RIA recebeu histórico inicial inválido.")
        self.history_tail = deque(digits, maxlen=1000)
        diagnostics = self._diagnostics(digits, [], 0.5)
        status = (
            "READY_NO_TICKS" if not digits
            else "EARLY_MONITORING" if len(digits) < 25
            else "HISTORICAL_CONTEXT_READY"
        )
        self.last_report = {
            "version": self.VERSION,
            "name": "Albert Einstein Regime Intelligence Agent",
            "status": status,
            "monitoring_active": True,
            "monitoring_started_without_sample_gate": True,
            "symbol": self.symbol,
            "seq": None,
            "regime_id": self.regime_id,
            "regime_number": self.regime_number,
            "regime_started_seq": self.regime_started_seq,
            "history_samples": len(digits),
            "change_score": float(diagnostics["change_score"]),
            "confidence": float(diagnostics["confidence"]),
            "shift_candidate_streak": self.alert_candidate_streak,
            "shift_metrics": diagnostics["shift_metrics"],
            "layers": {
                **{name: _layer_summary(self.layer_stats[name]) for name in LAYER_NAMES},
            },
            "regime_layers": {
                name: _layer_summary(
                    self.regime_layer_stats.get(f"{self.regime_id}|{name}", _new_stats())
                )
                for name in LAYER_NAMES
            },
            "agent_feedback": self._agent_feedback(),
            "prequential": self._prequential_summary(),
            "prequential_training_from_seed": False,
            "adaptive_policy": self.adaptive_policy(digits, [], 0.5, "WAIT"),
            "decision_effect": "PREQUENTIAL_ADAPTIVE_WEIGHTS_AND_PROBABILITY",
            "influence_enabled": True,
            "sample_gate_enabled": False,
            "warning": (
                "O contexto histórico é analisado imediatamente, sem fabricar resultados. "
                "O aprendizado adaptativo começa no primeiro sucessor observado ao vivo."
            ),
        }
        return {
            "history_samples": len(digits),
            "monitoring_active": True,
            "prequential_training_from_seed": False,
            "report": self.snapshot(),
        }

    def snapshot(self) -> dict[str, Any]:
        report = dict(self.last_report)
        report["layers"] = dict(report.get("layers", {}))
        report["layers"].update({
            name: _layer_summary(stats) for name, stats in self.layer_stats.items()
        })
        report["regime_layers"] = {
            name: _layer_summary(
                self.regime_layer_stats.get(f"{self.regime_id}|{name}", _new_stats())
            )
            for name in LAYER_NAMES
        }
        report["agent_feedback"] = self._agent_feedback()
        report["prequential"] = self._prequential_summary()
        if not isinstance(report.get("adaptive_policy"), dict):
            report["adaptive_policy"] = self.adaptive_policy(
                list(self.history_tail), [], 0.5, "WAIT"
            )
        if report.get("status") == "RIA_ERROR":
            failed_policy = dict(report.get("adaptive_policy", {}))
            failed_policy.update({
                "enabled": False,
                "status": "RIA_ERROR",
                "decision_effect": "DIAGNOSTIC_ONLY",
                "prequential_only": True,
            })
            report["adaptive_policy"] = failed_policy
            report["decision_effect"] = "DIAGNOSTIC_ONLY"
            report["influence_enabled"] = False
        else:
            report["decision_effect"] = "PREQUENTIAL_ADAPTIVE_WEIGHTS_AND_PROBABILITY"
            report["influence_enabled"] = True
        report["regime_id"] = self.regime_id
        report["regime_number"] = self.regime_number
        report["total_resolved"] = self.total_resolved
        report["total_staged"] = self.total_staged
        report["total_unpaired"] = self.total_unpaired
        report["recent_events"] = list(self.events)[-10:]
        return report

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "symbol": self.symbol,
            "last_seq": self.last_seq,
            "history_tail": list(self.history_tail),
            "layer_stats": self.layer_stats,
            "agent_stats": self.agent_stats,
            "regime_agent_stats": self.regime_agent_stats,
            "regime_layer_stats": self.regime_layer_stats,
            "pending": self.pending,
            "total_staged": self.total_staged,
            "total_resolved": self.total_resolved,
            "total_unpaired": self.total_unpaired,
            "invalid_forecasts": self.invalid_forecasts,
            "sequence_epochs": self.sequence_epochs,
            "regime_number": self.regime_number,
            "regime_id": self.regime_id,
            "regime_started_seq": self.regime_started_seq,
            "alert_candidate_streak": self.alert_candidate_streak,
            "alert_active": self.alert_active,
            "events": list(self.events),
            "last_resolution": self.last_resolution,
            "last_report": self.last_report,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict) or int(data.get("version", 0)) != self.VERSION:
            return
        symbol = data.get("symbol")
        if isinstance(symbol, str) and symbol:
            self.symbol = symbol[:24]
        self.last_seq = max(0, int(data.get("last_seq", 0) or 0))
        history = data.get("history_tail", [])
        if isinstance(history, list):
            valid_history = [int(x) for x in history[-1000:] if isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 9]
            self.history_tail = deque(valid_history, maxlen=1000)
        saved_layers = data.get("layer_stats", {})
        if isinstance(saved_layers, dict):
            for name in LAYER_NAMES:
                self.layer_stats[name] = self._validated_stats(saved_layers.get(name))
        saved_agents = data.get("agent_stats", {})
        if isinstance(saved_agents, dict):
            for agent_id in self.agent_stats:
                if agent_id in saved_agents:
                    self.agent_stats[agent_id] = self._validated_stats(saved_agents[agent_id])
            for agent_id, raw in list(saved_agents.items())[:100]:
                if agent_id not in self.agent_stats and isinstance(agent_id, str):
                    self.agent_stats[agent_id[:120]] = self._validated_stats(raw)
        saved_regime = data.get("regime_agent_stats", {})
        if isinstance(saved_regime, dict):
            for key, raw in list(saved_regime.items())[-MAX_REGIME_AGENT_ROWS:]:
                if isinstance(key, str):
                    self.regime_agent_stats[key[:180]] = self._validated_stats(raw)
        saved_regime_layers = data.get("regime_layer_stats", {})
        if isinstance(saved_regime_layers, dict):
            for key, raw in list(saved_regime_layers.items())[-MAX_REGIME_AGENT_ROWS:]:
                if isinstance(key, str):
                    self.regime_layer_stats[key[:180]] = self._validated_stats(raw)
        pending = data.get("pending")
        if isinstance(pending, dict):
            try:
                seq = int(pending["seq"])
                layer_forecasts = pending.get("layer_forecasts", {})
                agents = self._clean_agents(pending.get("agent_predictions", []))
                valid_layers = {
                    name: float(layer_forecasts[name])
                    for name in ("parity", "digit_distribution", "transition", "consensus", "ensemble")
                    if _finite(layer_forecasts.get(name)) and 0.0 <= float(layer_forecasts[name]) <= 1.0
                }
                reliability = float(pending.get("reliability_forecast", 0.5))
                if seq > 0 and len(valid_layers) == 5 and 0.0 <= reliability <= 1.0:
                    self.pending = {
                        "seq": seq,
                        "regime_id": str(pending.get("regime_id", self.regime_id))[:80],
                        "actual_decision": pending.get("actual_decision") if pending.get("actual_decision") in ("EVEN", "ODD", "WAIT") else "WAIT",
                        "reliability_side": pending.get("reliability_side") if pending.get("reliability_side") in ("EVEN", "ODD") else ("EVEN" if float(pending.get("ensemble_probability", 0.5)) >= 0.5 else "ODD"),
                        "ensemble_probability": _clamp(float(pending.get("ensemble_probability", 0.5))),
                        "layer_forecasts": valid_layers,
                        "reliability_forecast": reliability,
                        "agent_predictions": agents,
                        "adaptive_policy": (
                            dict(pending.get("adaptive_policy"))
                            if isinstance(pending.get("adaptive_policy"), dict) else {}
                        ),
                    }
            except (KeyError, TypeError, ValueError, OverflowError):
                self.pending = None
        for name in (
            "total_staged", "total_resolved", "total_unpaired",
            "invalid_forecasts", "sequence_epochs", "regime_number",
            "regime_started_seq", "alert_candidate_streak",
        ):
            setattr(self, name, max(0, int(data.get(name, 0) or 0)))
        saved_regime_id = data.get("regime_id")
        self.regime_id = str(saved_regime_id)[:80] if isinstance(saved_regime_id, str) and saved_regime_id else f"{self.symbol}-R{self.regime_number:04d}"
        self.alert_active = bool(data.get("alert_active", False))
        events = data.get("events", [])
        self.events = deque(
            [dict(row) for row in events[-MAX_EVENTS:] if isinstance(row, dict)],
            maxlen=MAX_EVENTS,
        ) if isinstance(events, list) else deque(maxlen=MAX_EVENTS)
        resolution = data.get("last_resolution")
        self.last_resolution = dict(resolution) if isinstance(resolution, dict) else None
        report = data.get("last_report")
        self.last_report = dict(report) if isinstance(report, dict) else self._empty_report()

    @staticmethod
    def _validated_stats(raw: Any) -> dict[str, Any]:
        stats = _new_stats()
        if not isinstance(raw, dict):
            return stats
        n = max(0, int(raw.get("n", 0) or 0))
        correct = max(0, int(raw.get("correct", 0) or 0))
        brier_sum = float(raw.get("brier_sum", 0.0) or 0.0)
        log_loss_sum = float(raw.get("log_loss_sum", 0.0) or 0.0)
        if (
            correct > n
            or not math.isfinite(brier_sum) or brier_sum < 0 or brier_sum > n + 1e-9
            or not math.isfinite(log_loss_sum) or log_loss_sum < 0
        ):
            return stats
        stats.update({"n": n, "correct": correct, "brier_sum": brier_sum, "log_loss_sum": log_loss_sum})
        recent = raw.get("recent", [])
        if isinstance(recent, list):
            for row in recent[-MAX_RECENT:]:
                if (
                    isinstance(row, dict)
                    and row.get("hit") in (0, 1)
                    and _finite(row.get("brier")) and 0 <= float(row["brier"]) <= 1
                    and _finite(row.get("log_loss")) and float(row["log_loss"]) >= 0
                ):
                    stats["recent"].append({
                        "hit": int(row["hit"]),
                        "brier": float(row["brier"]),
                        "log_loss": float(row["log_loss"]),
                    })
        return stats
