"""Professor Einstein: auditoria prequential, memoria de experiencias e meta-aprendizado.

O modulo nao promete prever sequencias aleatorias. Ele mede cada agente somente
depois que o resultado real chega, avalia um candidato em paralelo e so promove
uma politica experimental quando a evidencia pareada fora da amostra e suficiente.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import deque

from einstein_intelligence import mean_confidence_interval
from typing import Any

WINDOWS = (10, 25, 50, 75, 100, 1000)
GROUPS = ("core", "direction", "counter")
AUDIT_GROUPS = GROUPS + ("statistician",)
MAX_AGENT_RECENT = 250
MAX_PAIRED = 500
MAX_MEMORY = 100
MAX_TRADES = 250
MAX_CONTEXT_ENTRIES = 3000
MIN_AGENT_SAMPLES = 30
PROMOTION_MIN_SAMPLES = 250


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _average(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


class ProfessorEinstein:
    """Avalia 18 agentes neurais + o especialista estatístico, memória e resultados DEMO."""

    VERSION = 2

    def __init__(self) -> None:
        self.agent_stats: dict[str, dict[str, Any]] = {
            f"{group}:{window}": {
                "n": 0, "correct": 0, "brier_sum": 0.0, "recent": []
            }
            for group in GROUPS for window in WINDOWS
        }
        self.agent_stats["statistician:0"] = {
            "n": 0, "correct": 0, "brier_sum": 0.0, "recent": []
        }
        self.context_stats: dict[str, dict[str, Any]] = {}
        self.paired: deque[dict[str, Any]] = deque(maxlen=MAX_PAIRED)
        self.memory: deque[dict[str, Any]] = deque(maxlen=MAX_MEMORY)
        self.trade_history: deque[dict[str, Any]] = deque(maxlen=MAX_TRADES)
        self.seen_trade_ids: deque[str] = deque(maxlen=1000)
        self.trade_totals = {
            "n": 0, "wins": 0, "losses": 0, "breakeven": 0,
            "profit": 0.0, "stake": 0.0,
            "expected_value_sum": 0.0, "expected_value_n": 0,
            "brier_sum": 0.0, "brier_n": 0,
        }
        self.trade_context_stats: dict[str, dict[str, Any]] = {}
        self.trade_confidence_stats: dict[str, dict[str, Any]] = {}
        self.trade_agent_stats: dict[str, dict[str, Any]] = {
            f"{group}:{window}": {
                "n": 0, "correct": 0, "brier_sum": 0.0, "log_loss_sum": 0.0,
                "recent": [],
            }
            for group in GROUPS for window in WINDOWS
        }
        self.operation_feedback_ids: deque[str] = deque(maxlen=MAX_TRADES)
        self.operation_feedback_total = 0
        self.operation_feedback_scored_total = 0
        self.active_model = "baseline"
        self.regime_status = "WARMUP"
        self.regime_delta: float | None = None
        self.regime_changed_at = time.time()
        self.total_evaluated = 0
        self.promotion_events: deque[dict[str, Any]] = deque(maxlen=30)
        self.last_diagnosis = "Aguardando resultados suficientes para a primeira auditoria."
        self.last_audit_at: float | None = None
        self.last_context_key: str | None = None
        self.last_digit_statistician: dict[str, Any] = {}
        self.last_regime_feedback: dict[str, Any] = {}

    @staticmethod
    def context_key(
        symbol: str, digits: list[int], agents: list[dict[str, Any]],
        digit_statistician: dict[str, Any] | None = None,
    ) -> str:
        """Agrupa cenarios amplos por contexto, sem tratar sequencias como deterministicas."""
        recent = [int(x) for x in digits[-30:] if isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 9]
        if len(recent) < 2:
            odd_ratio = 0.5
            transition = 0.5
        else:
            parities = [x % 2 for x in recent]
            odd_ratio = sum(parities) / len(parities)
            transition = sum(a != b for a, b in zip(parities, parities[1:])) / (len(parities) - 1)
        valid_p = [float(a["p_even"]) for a in agents if _finite(a.get("p_even")) and 0.0 <= float(a["p_even"]) <= 1.0]
        confidence = _average([abs(p - 0.5) * 2.0 for p in valid_p]) or 0.0
        if len(valid_p) > 1:
            spread = statistics.pstdev(valid_p)
        else:
            spread = 0.0

        direction = [a for a in agents if a.get("group") == "direction" and a.get("vote") in ("EVEN", "ODD")]
        counter = [a for a in agents if a.get("group") == "counter" and a.get("vote") in ("EVEN", "ODD")]
        def edge(rows: list[dict[str, Any]]) -> int:
            return sum(a.get("vote") == "EVEN" for a in rows) - sum(a.get("vote") == "ODD" for a in rows)
        direction_edge, counter_edge = edge(direction), edge(counter)
        if direction_edge and counter_edge and (direction_edge > 0) == (counter_edge > 0):
            alignment = "CONVERGENT"
        elif direction_edge == 0 and counter_edge == 0:
            alignment = "NEUTRAL"
        else:
            alignment = "DIVERGENT"

        bucket = lambda value, steps: max(0, min(steps, int(round(value * steps))))
        statistician_context = (
            digit_statistician.get("context_features", {})
            if isinstance(digit_statistician, dict) else {}
        )
        regime = str(statistician_context.get("regime_status", "UNKNOWN"))[:12]
        entropy_bucket = int(statistician_context.get("entropy_bucket", 0) or 0)
        parity_bucket = int(statistician_context.get("parity_probability_bucket", 5) or 0)
        shift_bucket = int(statistician_context.get("distribution_shift_bucket", 0) or 0)
        dependence_bucket = int(statistician_context.get("autocorrelation_lag1_bucket", 5) or 0)
        return (
            f"{symbol}|odd{bucket(odd_ratio, 4)}|transition{bucket(transition, 4)}"
            f"|confidence{bucket(confidence, 4)}|spread{bucket(spread, 4)}|{alignment}"
            f"|digitstat:{regime}:{entropy_bucket}:{parity_bucket}:{shift_bucket}:{dependence_bucket}"
        )

    @staticmethod
    def _new_trade_agent_stats() -> dict[str, Any]:
        return {"n": 0, "correct": 0, "brier_sum": 0.0, "log_loss_sum": 0.0, "recent": []}

    def operation_weight_multipliers(self) -> dict[str, float]:
        """Pesos de operação aprendidos apenas após liquidações reais de previsões congeladas."""
        output: dict[str, float] = {}
        low_bound, high_bound = 0.85, 1.15
        for group in GROUPS:
            identifiers = [f"{group}:{window}" for window in WINDOWS]
            estimates: dict[str, float] = {}
            counts: dict[str, int] = {}
            for identifier in identifiers:
                stats = self.trade_agent_stats.get(identifier, self._new_trade_agent_stats())
                n = max(0, int(stats.get("n", 0) or 0))
                brier_sum = float(stats.get("brier_sum", 0.0) or 0.0)
                if not math.isfinite(brier_sum) or brier_sum < 0.0 or brier_sum > n + 1e-9:
                    n, brier_sum = 0, 0.0
                estimates[identifier] = (2.0 + brier_sum) / (8.0 + n)
                counts[identifier] = n
            reference = math.fsum(estimates.values()) / len(identifiers)
            raw = {}
            for identifier in identifiers:
                n = counts[identifier]
                maturity = float(n) / (float(n) + 8.0) if n else 0.0
                skill = _clamp((reference - estimates[identifier]) * 2.0, -0.25, 0.25)
                raw[identifier] = math.exp(skill * maturity)
            raw_mean = math.fsum(raw.values()) / len(raw)
            normalized = {key: value / raw_mean for key, value in raw.items()}
            lo, hi = 0.0, 3.0
            for _ in range(70):
                scale = (lo + hi) / 2.0
                mean_value = math.fsum(
                    _clamp(value * scale, low_bound, high_bound)
                    for value in normalized.values()
                ) / len(identifiers)
                if mean_value < 1.0:
                    lo = scale
                else:
                    hi = scale
            scale = (lo + hi) / 2.0
            weights = {
                key: _clamp(value * scale, low_bound, high_bound)
                for key, value in normalized.items()
            }
            if abs(math.fsum(weights.values()) / len(weights) - 1.0) > 1e-10:
                weights = {key: 1.0 for key in identifiers}
            output.update(weights)
        return output

    def reliability_weight(self, agent_id: str, context_key: str | None = None) -> float:
        """Combina confiabilidade de tick e feedback operacional, ambos prequential."""
        base_weight = 1.0
        stats = self.agent_stats.get(agent_id)
        if stats:
            recent = stats.get("recent", [])
            recent_briers = [float(x["brier"]) for x in recent if _finite(x.get("brier"))]
            global_brier = _average(recent_briers)
            sample_n = len(recent_briers)
            context = self.context_stats.get(f"{context_key}|{agent_id}") if context_key else None
            if context and int(context.get("n", 0)) >= MIN_AGENT_SAMPLES:
                context_brier = float(context["brier_sum"]) / max(1, int(context["n"]))
                global_brier = (0.65 * (global_brier if global_brier is not None else context_brier)) + (0.35 * context_brier)
                sample_n = max(sample_n, MIN_AGENT_SAMPLES)
            if global_brier is not None and sample_n >= 5:
                raw = math.exp(_clamp((0.25 - global_brier) * 6.0, -0.8, 0.8))
                maturity = min(1.0, sample_n / 75.0)
                base_weight = _clamp(1.0 + (raw - 1.0) * maturity, 0.60, 1.50)
        # O peso operacional é composto uma única vez pelo ensemble junto
        # ao multiplicador RIA, evitando dupla aplicação em CORE/CHALLENGER.
        return base_weight

    def weighted_probability(
        self,
        agents: list[dict[str, Any]],
        group: str,
        context_key: str | None = None,
        *,
        weight_multipliers: dict[str, float] | None = None,
    ) -> tuple[float, dict[str, float]]:
        rows = [
            row for row in agents
            if row.get("group") == group
            and _finite(row.get("p_even"))
            and 0.0 <= float(row["p_even"]) <= 1.0
        ]
        if not rows:
            return 0.5, {}
        weighted: list[tuple[float, float, str]] = []
        for row in rows:
            agent_id = str(row.get("agent_id", ""))
            reliability = self.reliability_weight(agent_id, context_key)
            ria_multiplier = (
                _clamp(float(weight_multipliers.get(agent_id, 1.0)), 0.65, 1.35)
                if isinstance(weight_multipliers, dict)
                and _finite(weight_multipliers.get(agent_id, 1.0))
                else 1.0
            )
            weighted.append((float(row["p_even"]), reliability * ria_multiplier, agent_id))
        total = math.fsum(item[1] for item in weighted)
        if not _finite(total) or total <= 0:
            return 0.5, {}
        probability = math.fsum(p * w for p, w, _ in weighted) / total
        return _clamp(probability, 0.0, 1.0), {agent_id: weight / total for _, weight, agent_id in weighted}

    def resolve(self, pending: dict[str, Any], target_even: bool, actual_digit: int) -> dict[str, Any]:
        """Pontua agentes e candidato somente apos observar o tick seguinte."""
        agent_predictions = pending.get("agent_predictions", [])
        context_key = str(pending.get("context_key") or "unknown")
        actual = 1 if target_even else 0
        agent_rows: list[dict[str, Any]] = []
        high_confidence_misses: list[str] = []

        for item in agent_predictions if isinstance(agent_predictions, list) else []:
            if not isinstance(item, dict):
                continue
            agent_id = str(item.get("agent_id", ""))
            group = str(item.get("group", ""))
            if agent_id not in self.agent_stats or group not in AUDIT_GROUPS:
                continue
            try:
                p_even = float(item.get("p_even"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(p_even) or not 0.0 <= p_even <= 1.0:
                continue
            hit = int((p_even >= 0.5) == bool(actual))
            brier = (p_even - actual) ** 2
            stats = self.agent_stats[agent_id]
            stats["n"] = int(stats.get("n", 0)) + 1
            stats["correct"] = int(stats.get("correct", 0)) + hit
            stats["brier_sum"] = float(stats.get("brier_sum", 0.0)) + brier
            recent = list(stats.get("recent", []))
            recent.append({"hit": hit, "brier": brier, "p_even": p_even})
            stats["recent"] = recent[-MAX_AGENT_RECENT:]

            agent_context_key = (
                str(item.get("context_key") or context_key)
                if group == "statistician" else context_key
            )
            context_id = f"{agent_context_key}|{agent_id}"
            if context_id not in self.context_stats and len(self.context_stats) >= MAX_CONTEXT_ENTRIES:
                oldest_key = next(iter(self.context_stats), None)
                if oldest_key is not None:
                    self.context_stats.pop(oldest_key, None)
            context = self.context_stats.setdefault(context_id, {"n": 0, "correct": 0, "brier_sum": 0.0})
            context["n"] = int(context.get("n", 0)) + 1
            context["correct"] = int(context.get("correct", 0)) + hit
            context["brier_sum"] = float(context.get("brier_sum", 0.0)) + brier

            side = "EVEN" if p_even >= 0.5 else "ODD"
            confidence = max(p_even, 1.0 - p_even)
            if confidence >= 0.80 and not hit:
                high_confidence_misses.append(agent_id)
            agent_rows.append({
                "agent_id": agent_id, "group": group, "window": int(item.get("window", 0)),
                "hit": bool(hit), "brier": brier, "p_even": p_even, "side": side,
                "confidence": confidence,
            })

        baseline = float(pending.get("baseline_p_even", pending.get("p_even", 0.5)))
        challenger = float(pending.get("challenger_p_even", baseline))
        if not math.isfinite(baseline) or not 0 <= baseline <= 1:
            baseline = 0.5
        if not math.isfinite(challenger) or not 0 <= challenger <= 1:
            challenger = baseline
        baseline_brier = (baseline - actual) ** 2
        challenger_brier = (challenger - actual) ** 2
        baseline_hit = int((baseline >= 0.5) == bool(actual))
        challenger_hit = int((challenger >= 0.5) == bool(actual))
        pair = {
            "baseline_brier": baseline_brier,
            "challenger_brier": challenger_brier,
            "baseline_hit": baseline_hit,
            "challenger_hit": challenger_hit,
            "active_model": self.active_model,
            "p_even": float(pending.get("p_even", baseline)),
            "decision": str(pending.get("decision", "WAIT")),
            "decision_probability": pending.get("decision_probability"),
            "actual_parity": "EVEN" if target_even else "ODD",
            "digit_statistician": (
                dict(pending["digit_statistician"])
                if isinstance(pending.get("digit_statistician"), dict) else {}
            ),
            "agent_predictions": [
                {
                    "agent_id": str(item.get("agent_id", "")),
                    "group": str(item.get("group", "")),
                    "window": int(item.get("window", 0) or 0),
                    "p_even": float(item.get("p_even")),
                    "vote": str(item.get("vote", "NEUTRAL")),
                    **({"ensemble_weight": float(item["ensemble_weight"])}
                       if _finite(item.get("ensemble_weight")) else {}),
                }
                for item in agent_predictions
                if isinstance(item, dict) and _finite(item.get("p_even"))
                and 0.0 <= float(item["p_even"]) <= 1.0
            ],
            "council_p_even": float(pending.get("council_p_even", 0.5)),
            "council_weight": float(pending.get("council_weight", 0.0)),
            "baseline_p_even": baseline,
            "challenger_p_even": challenger,
            "agent_weights": dict(pending.get("agent_weights", {}))
                if isinstance(pending.get("agent_weights"), dict) else {},
            "timestamp": time.time(),
        }
        self.paired.append(pair)
        self.total_evaluated += 1
        self._update_regime()
        promotion = self._evaluate_challenger()

        promotion_decision = promotion
        agent_weights = pending.get("agent_weights", {})
        if not isinstance(agent_weights, dict):
            agent_weights = {}
        scored = sorted(agent_rows, key=lambda x: (x["brier"], -x["confidence"]))
        top_agents = [x["agent_id"] for x in scored[:3]]
        weak_agents = [x["agent_id"] for x in scored[-3:]] if scored else []
        diagnosis_parts = []
        if high_confidence_misses:
            diagnosis_parts.append("erro de alta confiança: " + ", ".join(high_confidence_misses[:4]))
        if self.regime_status == "DRIFT_ALERT":
            diagnosis_parts.append("possível mudança de regime; desempenho recente piorou")
        if baseline_brier > 0.25:
            diagnosis_parts.append("probabilidade combinada pior que a referência Brier 0,25 neste caso")
        if not diagnosis_parts:
            diagnosis_parts.append("sem anomalia isolada; manter monitoramento e acumular evidência")
        diagnosis = "; ".join(diagnosis_parts)
        event = {
            "forecast_id": str(pending.get("forecast_id") or ""),
            "seq": int(pending.get("seq", 0) or 0),
            "context_key": context_key,
            "actual_digit": int(actual_digit),
            "actual_parity": "EVEN" if target_even else "ODD",
            "baseline_brier": baseline_brier,
            "challenger_brier": challenger_brier,
            "baseline_hit": bool(baseline_hit),
            "challenger_hit": bool(challenger_hit),
            "baseline_p_even": baseline,
            "challenger_p_even": challenger,
            "active_model": self.active_model,
            "agent_weights": agent_weights,
            "promotion_decision": promotion_decision,
            "top_agents": top_agents,
            "weak_agents": weak_agents,
            "high_confidence_misses": high_confidence_misses[:8],
            "digit_statistician": (
                dict(pending["digit_statistician"])
                if isinstance(pending.get("digit_statistician"), dict) else {}
            ),
            "diagnosis": diagnosis,
            "evaluated_at": time.time(),
        }
        self.memory.appendleft(event)
        self.last_context_key = context_key
        self.last_digit_statistician = (
            dict(pending["digit_statistician"])
            if isinstance(pending.get("digit_statistician"), dict) else {}
        )
        self.last_diagnosis = diagnosis
        self.last_audit_at = event["evaluated_at"]
        return event

    def _selected_losses(self) -> list[float]:
        key = "challenger_brier" if self.active_model == "challenger" else "baseline_brier"
        return [float(row[key]) for row in self.paired if _finite(row.get(key))]

    def _update_regime(self) -> None:
        losses = self._selected_losses()
        old_status = self.regime_status
        if len(losses) < 60:
            new_status = "WARMUP"
            delta = None
        else:
            previous = losses[-60:-30]
            recent = losses[-30:]
            delta = statistics.fmean(recent) - statistics.fmean(previous)
            if statistics.fmean(recent) >= 0.275 and delta >= 0.035:
                new_status = "DRIFT_ALERT"
            elif delta >= 0.020:
                new_status = "WATCH"
            else:
                new_status = "STABLE"
        self.regime_delta = delta
        if new_status != old_status:
            self.regime_status = new_status
            self.regime_changed_at = time.time()

    def _evaluate_challenger(self) -> dict[str, Any]:
        # A promoção/rollback deve refletir a evidência recente, não ficar
        # presa a um período antigo que já não representa o comportamento atual.
        rows = list(self.paired)[-PROMOTION_MIN_SAMPLES:]
        improvements = [
            float(row["baseline_brier"]) - float(row["challenger_brier"])
            for row in rows
            if _finite(row.get("baseline_brier")) and _finite(row.get("challenger_brier"))
        ]
        n = len(improvements)
        interval = mean_confidence_interval(improvements, z=1.96, max_lag=10)
        mean = interval["mean"]
        se = interval["standard_error"]
        lower = interval["lower"]
        upper = interval["upper"]
        action = "HOLD"
        reason = "Amostra insuficiente para promover o desafiante."
        if n >= PROMOTION_MIN_SAMPLES and mean is not None and lower is not None and upper is not None:
            if self.active_model == "baseline" and mean >= 0.002 and lower > 0.001:
                self.active_model = "challenger"
                action = "PROMOTE"
                reason = "O desafiante superou o modelo atual em teste pareado, com margem conservadora."
            elif self.active_model == "challenger" and mean <= -0.002 and upper < -0.001:
                self.active_model = "baseline"
                action = "ROLLBACK"
                reason = "A vantagem do desafiante desapareceu; retorno automatico ao modelo-base."
            else:
                reason = "Evidencia ainda nao justifica troca; manter o modelo atual."
        if action in ("PROMOTE", "ROLLBACK"):
            self.promotion_events.append({
                "action": action, "samples": n, "mean_brier_improvement": mean,
                "lower_95": lower, "upper_95": upper, "reason": reason,
                "timestamp": time.time(),
            })
        return {
            "samples": n, "minimum_samples": PROMOTION_MIN_SAMPLES,
            "mean_brier_improvement": mean, "lower_95": lower, "upper_95": upper,
            "standard_error": se,
            "confidence_method": interval["method"],
            "hac_max_lag": interval.get("max_lag", 0),
            "action": action, "reason": reason, "active_model": self.active_model,
        }

    @staticmethod
    def _update_trade_group(group: dict[str, Any], item: dict[str, Any]) -> None:
        outcome = item["outcome"]
        group["n"] = int(group.get("n", 0)) + 1
        group["wins"] = int(group.get("wins", 0)) + int(outcome == "WIN")
        group["losses"] = int(group.get("losses", 0)) + int(outcome == "LOSS")
        group["breakeven"] = int(group.get("breakeven", 0)) + int(outcome == "BREAKEVEN")
        group["profit"] = float(group.get("profit", 0.0)) + float(item["profit"])
        group["stake"] = float(group.get("stake", 0.0)) + float(item["stake"])
        if _finite(item.get("expected_value")):
            group["expected_value_sum"] = float(group.get("expected_value_sum", 0.0)) + float(item["expected_value"])
            group["expected_value_n"] = int(group.get("expected_value_n", 0)) + 1
        if _finite(item.get("trade_brier")):
            group["brier_sum"] = float(group.get("brier_sum", 0.0)) + float(item["trade_brier"])
            group["brier_n"] = int(group.get("brier_n", 0)) + 1

    def _score_operation_agents(
        self,
        trade_id: str,
        direction: str,
        outcome: str,
        agent_predictions: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Pontua snapshots congelados somente após WIN/LOSS confirmados pela liquidação."""
        if trade_id in self.operation_feedback_ids:
            return {"status": "DUPLICATE_FEEDBACK", "samples": 0, "brier": None}
        if outcome == "BREAKEVEN":
            self.operation_feedback_ids.append(trade_id)
            self.operation_feedback_total += 1
            return {"status": "BREAKEVEN_NOT_SCORED", "samples": 0, "brier": None}
        if outcome not in ("WIN", "LOSS"):
            return {"status": "INVALID_OUTCOME", "samples": 0, "brier": None}
        if not isinstance(agent_predictions, list):
            self.operation_feedback_ids.append(trade_id)
            self.operation_feedback_total += 1
            return {"status": "FORECAST_SNAPSHOT_UNAVAILABLE", "samples": 0, "brier": None}
        target = 1.0 if outcome == "WIN" else 0.0
        seen: set[str] = set()
        scores: list[float] = []
        scored = 0
        for row in agent_predictions:
            if not isinstance(row, dict):
                continue
            agent_id = str(row.get("agent_id", "")).strip()
            group = str(row.get("group", ""))
            p_even = row.get("p_even")
            if (
                not agent_id or agent_id in seen or group not in GROUPS
                or agent_id not in self.trade_agent_stats
                or not _finite(p_even) or not 0.0 <= float(p_even) <= 1.0
            ):
                continue
            seen.add(agent_id)
            p_win = float(p_even) if direction == "EVEN" else 1.0 - float(p_even)
            brier = (p_win - target) ** 2
            safe = min(1.0 - 1e-9, max(1e-9, p_win))
            log_loss = -math.log(safe if target else 1.0 - safe)
            stats = self.trade_agent_stats[agent_id]
            stats["n"] = int(stats.get("n", 0)) + 1
            stats["correct"] = int(stats.get("correct", 0)) + int((p_win >= 0.5) == (target == 1.0))
            stats["brier_sum"] = float(stats.get("brier_sum", 0.0)) + brier
            stats["log_loss_sum"] = float(stats.get("log_loss_sum", 0.0)) + log_loss
            recent = list(stats.get("recent", []))
            recent.append({
                "trade_id": trade_id[:80],
                "p_win": p_win,
                "target": int(target),
                "brier": brier,
                "log_loss": log_loss,
            })
            stats["recent"] = recent[-MAX_AGENT_RECENT:]
            scores.append(brier)
            scored += 1
        self.operation_feedback_ids.append(trade_id)
        self.operation_feedback_total += 1
        if scored:
            self.operation_feedback_scored_total += 1
        return {
            "status": "SCORED" if scored else "NO_VALID_AGENT_SNAPSHOT",
            "samples": scored,
            "brier": statistics.fmean(scores) if scores else None,
            "outcome_target": int(target),
            "scoring": "frozen_agent_p_win_vs_settled_contract_outcome",
            "updated_weights": self.operation_weight_multipliers() if scored else {},
        }

    def record_trade(
        self, *, trade_id: str, forecast_id: str | None, direction: str,
        stake: float, profit: float, symbol: str,
        context_key: str | None = None,
        prediction_probability: float | None = None,
        ask_price: float | None = None,
        payout: float | None = None,
        votes_for: int | None = None,
        agent_predictions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Registra o P/L reportado pelo evento de liquidação recebido no painel."""
        identifier = str(trade_id).strip()
        if not identifier or identifier in self.seen_trade_ids:
            return {"duplicate": True}
        if direction not in ("EVEN", "ODD") or not _finite(stake) or not _finite(profit):
            raise ValueError("Resultado de operacao invalido.")
        stake_value, profit_value = float(stake), float(profit)
        if stake_value <= 0 or stake_value > 100000 or abs(profit_value) > 100000:
            raise ValueError("Stake ou resultado fora dos limites permitidos.")

        probability = None
        if prediction_probability is not None:
            if not _finite(prediction_probability) or not 0.0 <= float(prediction_probability) <= 1.0:
                raise ValueError("Probabilidade de previsao invalida.")
            probability = float(prediction_probability)
        ask = None
        if ask_price is not None:
            if not _finite(ask_price) or not 0.0 < float(ask_price) <= 100000:
                raise ValueError("Preco de entrada invalido.")
            ask = float(ask_price)
        gross_payout = None
        if payout is not None:
            if not _finite(payout) or not 0.0 < float(payout) <= 100000:
                raise ValueError("Pagamento ofertado invalido.")
            gross_payout = float(payout)
        vote_count = None if votes_for is None else int(votes_for)
        if vote_count is not None and not 0 <= vote_count <= 6:
            raise ValueError("Quantidade de votos invalida.")

        outcome = "WIN" if profit_value > 1e-7 else "LOSS" if profit_value < -1e-7 else "BREAKEVEN"
        trade_brier = (
            (probability - (1.0 if outcome == "WIN" else 0.0)) ** 2
            if probability is not None and outcome in ("WIN", "LOSS") else None
        )
        expected_value = (
            probability * (gross_payout - ask) - (1.0 - probability) * ask
            if probability is not None and ask is not None and gross_payout is not None else None
        )
        confidence_bucket = None
        if probability is not None:
            confidence_bucket = (
                "50–59%" if probability < 0.60 else
                "60–69%" if probability < 0.70 else
                "70–79%" if probability < 0.80 else "80%+"
            )
        operation_prequential = self._score_operation_agents(
            identifier, direction, outcome, agent_predictions
        )
        item = {
            "trade_id": identifier[:80],
            "forecast_id": str(forecast_id or "")[:80] or None,
            "symbol": str(symbol),
            "direction": direction,
            "context_key": str(context_key or "")[:300] or None,
            "prediction_probability": probability,
            "confidence_bucket": confidence_bucket,
            "votes_for": vote_count,
            "stake": stake_value,
            "ask_price": ask,
            "payout": gross_payout,
            "expected_value": expected_value,
            "profit": profit_value,
            "trade_brier": trade_brier,
            "operation_prequential": operation_prequential,
            "return_on_stake": profit_value / stake_value,
            "outcome": outcome,
            "settled_at": time.time(),
        }
        self.trade_history.appendleft(item)
        self.seen_trade_ids.append(identifier)
        totals = self.trade_totals
        self._update_trade_group(totals, item)
        context_id = f"{item['context_key'] or 'unknown'}|{direction}"
        if context_id not in self.trade_context_stats and len(self.trade_context_stats) >= MAX_CONTEXT_ENTRIES:
            self.trade_context_stats.pop(next(iter(self.trade_context_stats)), None)
        context_group = self.trade_context_stats.setdefault(context_id, {})
        self._update_trade_group(context_group, item)
        if confidence_bucket:
            confidence_group = self.trade_confidence_stats.setdefault(confidence_bucket, {})
            self._update_trade_group(confidence_group, item)
        return {"duplicate": False, "trade": item}

    def recall_context(self, context_key: str | None = None, limit: int = 3) -> list[dict[str, Any]]:
        """Recupera experiencias anteriores do mesmo contexto aproximado."""
        key = context_key or self.last_context_key
        if not key:
            return []
        matches = [row for row in self.memory if row.get("context_key") == key]
        return [dict(row) for row in matches[:max(0, min(10, int(limit)))]]

    def agent_report(self, context_key: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for agent_id, stats in self.agent_stats.items():
            recent = stats.get("recent", [])
            hits = [float(x["hit"]) for x in recent if _finite(x.get("hit"))]
            briers = [float(x["brier"]) for x in recent if _finite(x.get("brier"))]
            group, window_text = agent_id.split(":", 1)
            agent_context_key = (
                str(self.last_digit_statistician.get("context_key") or context_key)
                if group == "statistician" and self.last_digit_statistician else context_key
            )
            context = self.context_stats.get(f"{agent_context_key}|{agent_id}") if agent_context_key else None
            rows.append({
                "agent_id": agent_id,
                "group": group,
                "window": int(window_text),
                "samples": int(stats.get("n", 0)),
                "recent_n": len(recent),
                "accuracy": _average(hits),
                "brier": _average(briers),
                "lifetime_accuracy": (int(stats.get("correct", 0)) / int(stats["n"])) if int(stats.get("n", 0)) else None,
                "lifetime_brier": (float(stats.get("brier_sum", 0.0)) / int(stats["n"])) if int(stats.get("n", 0)) else None,
                "context_samples": int(context.get("n", 0)) if context else 0,
                "teacher_weight": self.reliability_weight(agent_id, agent_context_key),
                "status": "AQUECIMENTO" if len(recent) < MIN_AGENT_SAMPLES else "AVALIADO",
            })
        return rows

    def snapshot(self) -> dict[str, Any]:
        rows = self.agent_report(self.last_context_key)
        qualified = [x for x in rows if x["recent_n"] >= MIN_AGENT_SAMPLES and x["brier"] is not None]
        best = sorted(qualified, key=lambda x: float(x["brier"]))[:3]
        weakest = sorted(qualified, key=lambda x: float(x["brier"]), reverse=True)[:3]
        baseline_losses = [float(x["baseline_brier"]) for x in self.paired]
        challenger_losses = [float(x["challenger_brier"]) for x in self.paired]
        improvements = [a - b for a, b in zip(baseline_losses, challenger_losses)]
        mean_improvement = _average(improvements)
        promotion = self._evaluate_challenger()
        trade = self.trade_totals
        n_trades = int(trade["n"])
        return {
            "version": self.VERSION,
            "name": "Professor Einstein",
            "evaluated_forecasts": self.total_evaluated,
            "agent_count": len(self.agent_stats),
            "agent_metrics": rows,
            "digit_statistician": self.last_digit_statistician,
            "regime_intelligence": self.last_regime_feedback,
            "best_agents": [x["agent_id"] for x in best],
            "agents_needing_review": [x["agent_id"] for x in weakest],
            "active_model": self.active_model,
            "current_context_key": self.last_context_key,
            "matched_experiences": self.recall_context(self.last_context_key),
            "challenger_status": (
                "PROMOVIDO" if self.active_model == "challenger"
                else "EM TESTE PARALELO"
            ),
            "challenger_samples": promotion["samples"],
            "minimum_promotion_samples": promotion["minimum_samples"],
            "baseline_brier": _average(baseline_losses),
            "challenger_brier": _average(challenger_losses),
            "mean_brier_improvement": mean_improvement,
            "improvement_lower_95": promotion["lower_95"],
            "improvement_upper_95": promotion["upper_95"],
            "promotion_standard_error": promotion.get("standard_error"),
            "promotion_confidence_method": promotion.get("confidence_method", "Newey-West HAC (Bartlett)"),
            "promotion_reason": promotion["reason"],
            "regime_status": self.regime_status,
            "regime_brier_delta": self.regime_delta,
            "regime_changed_at": self.regime_changed_at,
            "last_diagnosis": self.last_diagnosis,
            "last_audit_at": self.last_audit_at,
            "experience_memory": list(self.memory)[:20],
            "promotion_history": list(self.promotion_events)[-10:],
            "trades": {
                "count": n_trades,
                "wins": int(trade["wins"]),
                "losses": int(trade["losses"]),
                "breakeven": int(trade["breakeven"]),
                "win_rate": (int(trade["wins"]) / n_trades) if n_trades else None,
                "net_profit": float(trade["profit"]),
                "total_stake": float(trade["stake"]),
                "return_on_stake": (float(trade["profit"]) / float(trade["stake"])) if float(trade["stake"]) else None,
                "average_expected_value": (
                    float(trade["expected_value_sum"]) / int(trade["expected_value_n"])
                    if int(trade["expected_value_n"]) else None
                ),
                "executed_contract_brier": (
                    float(trade["brier_sum"]) / int(trade["brier_n"])
                    if int(trade["brier_n"]) else None
                ),
                "confidence_buckets": self.trade_confidence_stats,
                "operation_prequential": {
                    "agent_samples": sum(int(stats.get("n", 0) or 0) for stats in self.trade_agent_stats.values()),
                    "agent_count": len(self.trade_agent_stats),
                    "processed_contracts": self.operation_feedback_total,
                    "scored_contracts": self.operation_feedback_scored_total,
                    "agent_brier": {
                        agent_id: (
                            float(stats.get("brier_sum", 0.0)) / int(stats["n"])
                            if int(stats.get("n", 0) or 0) else None
                        )
                        for agent_id, stats in self.trade_agent_stats.items()
                    },
                    "weights": self.operation_weight_multipliers(),
                    "method": "frozen_forecast_scored_only_after_settlement",
                },
                "context_performance": sorted(
                    [
                        {
                            **value,
                            "context": key.rsplit("|", 1)[0],
                            "direction": key.rsplit("|", 1)[-1],
                            "roi": (float(value.get("profit", 0.0)) / float(value.get("stake", 0.0)))
                            if float(value.get("stake", 0.0)) else None,
                        }
                        for key, value in self.trade_context_stats.items()
                    ],
                    key=lambda row: (float(row.get("roi") or 0.0), int(row.get("n", 0))),
                    reverse=True,
                )[:10],
                "recent": list(self.trade_history)[:15],
            },
            "meta_audit": {
                "promotion_decisions": len(self.promotion_events),
                "self_review": "Toda promocao ou reversao usa comparacao pareada; o Professor permanece auditado pelas metricas fora da amostra.",
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "agent_stats": self.agent_stats,
            "context_stats": self.context_stats,
            "paired": list(self.paired),
            "memory": list(self.memory),
            "trade_history": list(self.trade_history),
            "trade_agent_stats": self.trade_agent_stats,
            "operation_feedback_ids": list(self.operation_feedback_ids),
            "operation_feedback_total": self.operation_feedback_total,
            "operation_feedback_scored_total": self.operation_feedback_scored_total,
            "seen_trade_ids": list(self.seen_trade_ids),
            "trade_totals": self.trade_totals,
            "trade_context_stats": self.trade_context_stats,
            "trade_confidence_stats": self.trade_confidence_stats,
            "active_model": self.active_model,
            "regime_status": self.regime_status,
            "regime_delta": self.regime_delta,
            "regime_changed_at": self.regime_changed_at,
            "total_evaluated": self.total_evaluated,
            "promotion_events": list(self.promotion_events),
            "last_diagnosis": self.last_diagnosis,
            "last_audit_at": self.last_audit_at,
            "last_context_key": self.last_context_key,
            "last_digit_statistician": self.last_digit_statistician,
            "last_regime_feedback": self.last_regime_feedback,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        saved_agents = data.get("agent_stats", {})
        if isinstance(saved_agents, dict):
            for agent_id in self.agent_stats:
                saved = saved_agents.get(agent_id)
                if not isinstance(saved, dict):
                    continue
                n = max(0, int(saved.get("n", 0) or 0))
                correct = max(0, int(saved.get("correct", 0) or 0))
                brier_sum = float(saved.get("brier_sum", 0.0) or 0.0)
                if correct > n or not math.isfinite(brier_sum) or brier_sum < 0:
                    continue
                recent = saved.get("recent", [])
                valid_recent = [
                    {"hit": int(x["hit"]), "brier": float(x["brier"]), "p_even": float(x.get("p_even", 0.5))}
                    for x in recent[-MAX_AGENT_RECENT:]
                    if isinstance(x, dict) and x.get("hit") in (0, 1)
                    and _finite(x.get("brier")) and 0 <= float(x["brier"]) <= 1
                    and _finite(x.get("p_even")) and 0 <= float(x.get("p_even", 0.5)) <= 1
                ] if isinstance(recent, list) else []
                self.agent_stats[agent_id] = {"n": n, "correct": correct, "brier_sum": brier_sum, "recent": valid_recent}
        contexts = data.get("context_stats", {})
        if isinstance(contexts, dict):
            for key, value in list(contexts.items())[-MAX_CONTEXT_ENTRIES:]:
                if not isinstance(value, dict):
                    continue
                n = max(0, int(value.get("n", 0) or 0))
                correct = max(0, int(value.get("correct", 0) or 0))
                brier_sum = float(value.get("brier_sum", 0.0) or 0.0)
                if correct <= n and math.isfinite(brier_sum) and brier_sum >= 0:
                    self.context_stats[str(key)[:300] ] = {"n": n, "correct": correct, "brier_sum": brier_sum}
        for row in data.get("paired", [])[-MAX_PAIRED:] if isinstance(data.get("paired", []), list) else []:
            if isinstance(row, dict) and all(_finite(row.get(k)) and 0 <= float(row[k]) <= 1 for k in ("baseline_brier", "challenger_brier")):
                restored_pair = {
                    "baseline_brier": float(row["baseline_brier"]),
                    "challenger_brier": float(row["challenger_brier"]),
                    "baseline_hit": int(row.get("baseline_hit", 0)),
                    "challenger_hit": int(row.get("challenger_hit", 0)),
                    "active_model": row.get("active_model", "baseline"),
                    "timestamp": float(row.get("timestamp", time.time())),
                }
                for key in (
                    "p_even", "decision", "decision_probability", "actual_parity",
                    "agent_predictions", "council_p_even", "council_weight",
                    "baseline_p_even", "challenger_p_even", "agent_weights",
                    "digit_statistician",
                ):
                    if key in row:
                        restored_pair[key] = row[key]
                self.paired.append(restored_pair)
        for row in data.get("memory", [])[-MAX_MEMORY:] if isinstance(data.get("memory", []), list) else []:
            if isinstance(row, dict):
                self.memory.appendleft(dict(row))
        for row in data.get("trade_history", [])[-MAX_TRADES:] if isinstance(data.get("trade_history", []), list) else []:
            if isinstance(row, dict):
                self.trade_history.append(dict(row))
        saved_trade_agent_stats = data.get("trade_agent_stats", {})
        if isinstance(saved_trade_agent_stats, dict):
            for agent_id in self.trade_agent_stats:
                saved = saved_trade_agent_stats.get(agent_id)
                if not isinstance(saved, dict):
                    continue
                n = max(0, int(saved.get("n", 0) or 0))
                correct = max(0, int(saved.get("correct", 0) or 0))
                brier_sum = float(saved.get("brier_sum", 0.0) or 0.0)
                log_loss_sum = float(saved.get("log_loss_sum", 0.0) or 0.0)
                if (
                    correct > n or not math.isfinite(brier_sum) or not 0 <= brier_sum <= n + 1e-9
                    or not math.isfinite(log_loss_sum) or log_loss_sum < 0
                ):
                    continue
                recent = [
                    dict(item) for item in saved.get("recent", [])[-MAX_AGENT_RECENT:]
                    if isinstance(item, dict)
                    and _finite(item.get("p_win")) and 0 <= float(item["p_win"]) <= 1
                    and item.get("target") in (0, 1)
                    and _finite(item.get("brier")) and 0 <= float(item["brier"]) <= 1
                    and _finite(item.get("log_loss")) and float(item["log_loss"]) >= 0
                ] if isinstance(saved.get("recent"), list) else []
                self.trade_agent_stats[agent_id] = {
                    "n": n, "correct": correct, "brier_sum": brier_sum,
                    "log_loss_sum": log_loss_sum, "recent": recent,
                }
        for item in data.get("operation_feedback_ids", [])[-MAX_TRADES:] if isinstance(data.get("operation_feedback_ids", []), list) else []:
            self.operation_feedback_ids.append(str(item)[:80])
        self.operation_feedback_total = max(
            len(self.operation_feedback_ids),
            int(data.get("operation_feedback_total", len(self.operation_feedback_ids)) or 0),
        )
        self.operation_feedback_scored_total = max(
            0, int(data.get("operation_feedback_scored_total", 0) or 0)
        )
        for item in data.get("seen_trade_ids", [])[-1000:] if isinstance(data.get("seen_trade_ids", []), list) else []:
            self.seen_trade_ids.append(str(item)[:80])
        totals = data.get("trade_totals", {})
        if isinstance(totals, dict):
            for key in self.trade_totals:
                value = totals.get(key, 0)
                if _finite(value):
                    self.trade_totals[key] = float(value) if key in ("profit", "stake", "expected_value_sum", "brier_sum") else max(0, int(value))
        for source, destination in (
            ("trade_context_stats", self.trade_context_stats),
            ("trade_confidence_stats", self.trade_confidence_stats),
        ):
            saved_groups = data.get(source, {})
            if isinstance(saved_groups, dict):
                for key, value in list(saved_groups.items())[-MAX_CONTEXT_ENTRIES:]:
                    if isinstance(value, dict):
                        destination[str(key)[:400]] = {
                            k: (float(v) if k in ("profit", "stake", "expected_value_sum", "brier_sum") else max(0, int(v)))
                            for k, v in value.items()
                            if k in ("n", "wins", "losses", "breakeven", "profit", "stake", "expected_value_sum", "expected_value_n", "brier_sum", "brier_n") and _finite(v)
                        }
        self.active_model = data.get("active_model") if data.get("active_model") in ("baseline", "challenger") else "baseline"
        self.regime_status = data.get("regime_status") if data.get("regime_status") in ("WARMUP", "STABLE", "WATCH", "DRIFT_ALERT") else "WARMUP"
        self.regime_delta = float(data["regime_delta"]) if _finite(data.get("regime_delta")) else None
        self.regime_changed_at = float(data.get("regime_changed_at", time.time()))
        self.total_evaluated = max(0, int(data.get("total_evaluated", 0) or 0))
        for row in data.get("promotion_events", [])[-30:] if isinstance(data.get("promotion_events", []), list) else []:
            if isinstance(row, dict):
                self.promotion_events.append(dict(row))
        if isinstance(data.get("last_diagnosis"), str):
            self.last_diagnosis = data["last_diagnosis"][:1000]
        self.last_audit_at = float(data["last_audit_at"]) if _finite(data.get("last_audit_at")) else None
        self.last_context_key = str(data["last_context_key"])[:300] if isinstance(data.get("last_context_key"), str) else None
        saved_statistician = data.get("last_digit_statistician")
        self.last_digit_statistician = dict(saved_statistician) if isinstance(saved_statistician, dict) else {}
        saved_regime_feedback = data.get("last_regime_feedback")
        self.last_regime_feedback = (
            dict(saved_regime_feedback) if isinstance(saved_regime_feedback, dict) else {}
        )
