"""Analista estatístico prequential de dígitos para o Albert Einstein AI.

Todas as previsões são registradas antes do tick-alvo e avaliadas somente
quando o resultado real chega. Os diagnósticos de distribuição são descritivos;
não presumem que frequências passadas determinem o próximo tick.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Any

WINDOWS = (25, 50, 75, 100, 250, 1000)
HISTORY_LIMIT = 1000
MAX_VALIDATION_ROWS = 500
MIN_PROMOTION_SAMPLES = 250
MIN_TRANSITION_PREDICTION_SAMPLES = 30
MIN_TRANSITION_REPORT_SAMPLES = 30
PRIOR_STRENGTH = 20.0
MAX_BLEND_WEIGHT = 0.05


def _valid_digit(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 9


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _clamp_probability(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _entropy(probabilities: list[float]) -> float:
    return -math.fsum(p * math.log2(p) for p in probabilities if p > 0.0)


def _streak(values: list[int], parity: bool) -> int:
    length = 0
    for value in reversed(values):
        if (value % 2 == 0) != parity:
            break
        length += 1
    return length


def _longest_parity_streak(values: list[int]) -> int:
    if not values:
        return 0
    longest = current = 1
    previous = values[0] % 2
    for value in values[1:]:
        parity = value % 2
        current = current + 1 if parity == previous else 1
        longest = max(longest, current)
        previous = parity
    return longest


def _newey_west_standard_error(values: list[float], max_lag: int = 10) -> float | None:
    """Erro-padrão HAC que considera autocorrelação nas diferenças pareadas."""
    n = len(values)
    if n < 2:
        return None
    mean = statistics.fmean(values)
    centered = [float(value) - mean for value in values]
    lag_limit = min(max(0, int(max_lag)), n - 1)
    long_run_variance = math.fsum(value * value for value in centered) / n
    for lag in range(1, lag_limit + 1):
        covariance = math.fsum(
            centered[index] * centered[index - lag]
            for index in range(lag, n)
        ) / n
        bartlett_weight = 1.0 - lag / float(lag_limit + 1)
        long_run_variance += 2.0 * bartlett_weight * covariance
    return math.sqrt(max(0.0, long_run_variance) / n)


class DigitStatisticalAnalyst:
    """Distribuição, comparação de janelas, transições e entropia com teste OOS."""

    VERSION = 2

    def __init__(self) -> None:
        self.transition_pairs: deque[tuple[int, int]] = deque(maxlen=HISTORY_LIMIT - 1)
        self.last_digit: int | None = None
        self.pending_forecast: dict[str, Any] | None = None
        self.paired: deque[dict[str, Any]] = deque(maxlen=MAX_VALIDATION_ROWS)
        self.total_evaluated = 0
        self.blend_active = False
        self.promotion_events: deque[dict[str, Any]] = deque(maxlen=20)
        self.last_evaluation: dict[str, Any] | None = None

    def synchronize_history(self, digits: list[int]) -> None:
        """Reconstrói transições do histórico já observado sem apagar a validação."""
        clean = [int(value) for value in digits[-HISTORY_LIMIT:] if _valid_digit(value)]
        self.transition_pairs = deque(
            zip(clean[:-1], clean[1:]),
            maxlen=HISTORY_LIMIT - 1,
        )
        self.last_digit = clean[-1] if clean else None
        self.pending_forecast = None

    def clear_pending(self) -> None:
        """Descarta uma previsão cujo tick seguinte ficou ausente."""
        self.pending_forecast = None

    def reset_validation_window(self) -> None:
        """Inicia uma janela OOS nova, preservando o treino e a previsão pendente."""
        self.paired.clear()
        self.total_evaluated = 0
        self.blend_active = False
        self.last_evaluation = None

    def observe_digit(self, digit: int, *, continuity: bool = True) -> None:
        if not _valid_digit(digit):
            raise ValueError("O analista recebeu um dígito inválido.")
        if self.last_digit is not None and continuity:
            self.transition_pairs.append((self.last_digit, int(digit)))
        self.last_digit = int(digit)

    def _transition_row(self, previous_digit: int | None) -> list[int]:
        counts = [0] * 10
        if previous_digit is None:
            return counts
        for previous, following in self.transition_pairs:
            if previous == previous_digit:
                counts[following] += 1
        return counts

    @staticmethod
    def _smoothed_even_probability(counts: list[int]) -> float:
        total = sum(counts)
        even = sum(counts[digit] for digit in range(0, 10, 2))
        # Prior Beta(10, 10): reduz extremos produzidos por poucas transições.
        return _clamp_probability((even + PRIOR_STRENGTH / 2.0) / (total + PRIOR_STRENGTH))

    def _validation_summary(self) -> dict[str, Any]:
        rows = list(self.paired)
        # A aprovação mede a mistura candidata de 5%, exatamente o peso máximo
        # que poderá entrar no ensemble; o modelo estatístico isolado é diagnóstico.
        improvements = [float(row["base_brier"]) - float(row["challenger_brier"]) for row in rows]
        n = len(improvements)
        mean = statistics.fmean(improvements) if improvements else None
        standard_error = _newey_west_standard_error(improvements, max_lag=10)
        lower = mean - 1.96 * standard_error if mean is not None and standard_error is not None else None
        upper = mean + 1.96 * standard_error if mean is not None and standard_error is not None else None
        base_brier = statistics.fmean(float(row["base_brier"]) for row in rows) if rows else None
        analyst_brier = statistics.fmean(float(row["analyst_brier"]) for row in rows) if rows else None
        challenger_brier = statistics.fmean(float(row["challenger_brier"]) for row in rows) if rows else None
        blended_brier = statistics.fmean(float(row["blended_brier"]) for row in rows) if rows else None

        action = "HOLD"
        reason = "Aguardando ao menos 250 previsões avaliadas em ordem cronológica."
        if self.blend_active and n < MIN_PROMOTION_SAMPLES:
            self.blend_active = False
            action = "ROLLBACK"
            reason = "A validação persistida ficou abaixo da amostra mínima; influência removida por segurança."
        elif n >= MIN_PROMOTION_SAMPLES and mean is not None and lower is not None and upper is not None:
            if not self.blend_active and mean >= 0.002 and lower > 0.001:
                self.blend_active = True
                action = "PROMOTE"
                reason = "A mistura candidata de 5% com o analista superou a probabilidade-base em teste pareado fora da amostra."
            elif self.blend_active and mean <= -0.002 and upper < -0.001:
                self.blend_active = False
                action = "ROLLBACK"
                reason = "A evidência contra a mistura aumentou; a influência do analista foi desativada."
            elif self.blend_active:
                reason = "A mistura de 5% mantém os critérios de validação; desempenho continua sob monitoramento."
            else:
                reason = "Amostra suficiente, mas a evidência não justifica ativar influência adicional."
        if action in ("PROMOTE", "ROLLBACK"):
            self.promotion_events.append({
                "action": action,
                "samples": n,
                "mean_brier_improvement": mean,
                "lower_95": lower,
                "upper_95": upper,
                "reason": reason,
            })
        status = (
            "VALIDATED" if self.blend_active
            else "WARMUP" if n < MIN_PROMOTION_SAMPLES
            else "NOT_VALIDATED"
        )
        summary = {
            "status": status,
            "influence_active": self.blend_active,
            "samples": n,
            "minimum_samples": MIN_PROMOTION_SAMPLES,
            "mean_brier_improvement": mean,
            "lower_95": lower,
            "upper_95": upper,
            "base_brier": base_brier,
            "analyst_brier": analyst_brier,
            "challenger_brier": challenger_brier,
            "blended_brier": blended_brier,
            "maximum_blend_weight": MAX_BLEND_WEIGHT,
            "active_blend_weight": MAX_BLEND_WEIGHT if self.blend_active else 0.0,
            "action": action,
            "reason": reason,
            "method": "prequential_paired_rolling",
            "confidence_method": "Newey-West HAC with Bartlett weights (up to 10 lags)",
        }
        self.last_evaluation = summary
        return summary

    def resolve(self, actual_digit: int) -> dict[str, Any] | None:
        """Pontua uma previsão estatística apenas depois da chegada do alvo real."""
        if not _valid_digit(actual_digit):
            raise ValueError("O resultado recebido pelo analista é inválido.")
        pending = self.pending_forecast
        self.pending_forecast = None
        if not isinstance(pending, dict):
            return None
        target = 1.0 if actual_digit % 2 == 0 else 0.0
        base_probability = float(pending["base_p_even"])
        analyst_probability = float(pending["analyst_p_even"])
        candidate_probability = float(pending["candidate_p_even"])
        blended_probability = float(pending["combined_p_even"])
        row = {
            "base_brier": (base_probability - target) ** 2,
            "analyst_brier": (analyst_probability - target) ** 2,
            "challenger_brier": (candidate_probability - target) ** 2,
            "blended_brier": (blended_probability - target) ** 2,
            "actual_digit": int(actual_digit),
        }
        if not all(_finite(row[key]) and 0.0 <= float(row[key]) <= 1.0 for key in ("base_brier", "analyst_brier", "challenger_brier", "blended_brier")):
            raise ArithmeticError("A avaliação estatística produziu uma métrica inválida.")
        self.paired.append(row)
        self.total_evaluated += 1
        return self._validation_summary()

    def stage_forecast(self, base_probability: float, history: list[int], *, tick_gaps: int = 0) -> dict[str, Any]:
        """Calcula e registra uma previsão sem acesso ao dígito seguinte."""
        if not _finite(base_probability) or not 0.0 <= float(base_probability) <= 1.0:
            raise ArithmeticError("A probabilidade-base do analista é inválida.")
        valid_history = [int(value) for value in history[-HISTORY_LIMIT:] if _valid_digit(value)]
        previous_digit = valid_history[-1] if valid_history else self.last_digit
        counts = self._transition_row(previous_digit)
        transition_samples = sum(counts)
        analyst_probability = (
            self._smoothed_even_probability(counts)
            if previous_digit is not None else 0.5
        )
        candidate_blend_weight = (
            MAX_BLEND_WEIGHT
            if transition_samples >= MIN_TRANSITION_PREDICTION_SAMPLES
            else 0.0
        )
        blend_weight = candidate_blend_weight if self.blend_active else 0.0
        base = float(base_probability)
        candidate = _clamp_probability(
            (1.0 - candidate_blend_weight) * base
            + candidate_blend_weight * analyst_probability
        )
        combined = _clamp_probability(
            (1.0 - blend_weight) * base + blend_weight * analyst_probability
        )
        self.pending_forecast = {
            "base_p_even": base,
            "analyst_p_even": analyst_probability,
            "candidate_p_even": candidate,
            "combined_p_even": combined,
            "candidate_blend_weight": candidate_blend_weight,
            "blend_weight": blend_weight,
            "condition_digit": previous_digit,
            "transition_samples": transition_samples,
        }
        report = self.analyze(valid_history, tick_gaps=tick_gaps)
        report["forecast"] = {
            "base_p_even": base,
            "analyst_p_even": analyst_probability,
            "candidate_p_even": candidate,
            "candidate_blend_weight": candidate_blend_weight,
            "combined_p_even": combined,
            "blend_weight": blend_weight,
            "condition_digit": previous_digit,
            "transition_samples": transition_samples,
            "influence_active": blend_weight > 0.0,
        }
        return report

    def analyze(self, history: list[int], *, tick_gaps: int = 0) -> dict[str, Any]:
        """Lê seis distribuições, compara janelas e calcula entropia/transições."""
        digits = [int(value) for value in history[-HISTORY_LIMIT:] if _valid_digit(value)]
        distributions: list[dict[str, Any]] = []
        for window in WINDOWS:
            sample = digits[-window:]
            counts = [0] * 10
            for digit in sample:
                counts[digit] += 1
            total = len(sample)
            probabilities = [count / total for count in counts] if total else [0.0] * 10
            entropy_bits = _entropy(probabilities)
            parity_counts = {
                "even": sum(counts[digit] for digit in range(0, 10, 2)),
                "odd": sum(counts[digit] for digit in range(1, 10, 2)),
            }
            parity_probabilities = (
                [parity_counts["even"] / total, parity_counts["odd"] / total]
                if total else [0.0, 0.0]
            )
            distributions.append({
                "window": window,
                "samples": total,
                "counts": counts,
                "percentages": [round(value * 100.0, 4) for value in probabilities],
                "entropy_bits": entropy_bits,
                "normalized_entropy": entropy_bits / math.log2(10.0) if total else None,
                "parity_entropy": _entropy(parity_probabilities) if total else None,
                "max_digit_deviation_pp": max(
                    (abs(value - 0.10) * 100.0 for value in probabilities),
                    default=None,
                ) if total else None,
                "current_parity_streak": (
                    _streak(sample, sample[-1] % 2 == 0) if sample else 0
                ),
                "longest_parity_streak": _longest_parity_streak(sample) if sample else 0,
            })

        reference = next((row for row in distributions if row["window"] == 1000), None)
        if not reference or reference["samples"] == 0:
            reference = max(distributions, key=lambda row: row["samples"], default=None)
        comparisons: list[dict[str, Any]] = []
        if reference and reference["samples"]:
            ref_total = int(reference["samples"])
            ref_counts = reference["counts"]
            ref_distribution = [count / ref_total for count in ref_counts]
            for row in distributions:
                if row["window"] == reference["window"] or not row["samples"]:
                    continue
                sample_total = int(row["samples"])
                sample_distribution = [count / sample_total for count in row["counts"]]
                tv_distance = 0.5 * math.fsum(
                    abs(left - right)
                    for left, right in zip(sample_distribution, ref_distribution)
                )
                level = (
                    "SIMILAR" if tv_distance < 0.08
                    else "MODERATE" if tv_distance < 0.15
                    else "NOTABLE"
                )
                comparisons.append({
                    "window": int(row["window"]),
                    "reference_window": int(reference["window"]),
                    "samples": sample_total,
                    "total_variation": tv_distance,
                    "difference_level": level,
                    "independent_samples": False,
                    "interpretation": "Diferença descritiva; janelas móveis se sobrepõem e não representam teste de significância.",
                })

        previous_digit = digits[-1] if digits else self.last_digit
        matrix = [[0 for _ in range(10)] for _ in range(10)]
        for previous, following in self.transition_pairs:
            matrix[previous][following] += 1
        row_counts = matrix[previous_digit] if previous_digit is not None else [0] * 10
        row_total = sum(row_counts)
        even_count = sum(row_counts[digit] for digit in range(0, 10, 2))
        odd_count = row_total - even_count
        smoothed_probability = (
            self._smoothed_even_probability(row_counts)
            if previous_digit is not None else 0.5
        )
        transition_status = (
            "INSUFFICIENT" if row_total < MIN_TRANSITION_REPORT_SAMPLES
            else "DESCRIPTIVE"
        )
        current_digit_streak = 0
        if digits:
            last = digits[-1]
            for value in reversed(digits):
                if value != last:
                    break
                current_digit_streak += 1

        return {
            "version": self.VERSION,
            "status": "READY" if len(digits) >= 25 else "WARMUP",
            "history_samples": len(digits),
            "windows": distributions,
            "comparisons": comparisons,
            "transitions": {
                "matrix": matrix,
                "condition_digit": previous_digit,
                "samples": row_total,
                "digit_counts": row_counts,
                "even_count": even_count,
                "odd_count": odd_count,
                "empirical_p_even": even_count / row_total if row_total else None,
                "smoothed_p_even": smoothed_probability,
                "status": transition_status,
                "minimum_descriptive_samples": MIN_TRANSITION_REPORT_SAMPLES,
                "note": "Frequências condicionais são descritivas; amostras curtas são suavizadas em direção a 50%.",
            },
            "irregularities": {
                "current_digit_streak": current_digit_streak,
                "current_parity_streak": distributions[-1]["current_parity_streak"] if distributions else 0,
                "longest_parity_streak": distributions[-1]["longest_parity_streak"] if distributions else 0,
                "max_digit_deviation_pp": distributions[-1]["max_digit_deviation_pp"] if distributions else None,
                "tick_gaps": max(0, int(tick_gaps)),
            },
            "learning": self._validation_summary(),
            "warnings": [
                "Distribuições e diferenças entre janelas não provam tendência para o próximo tick.",
                "As janelas móveis se sobrepõem; comparações são descritivas, não testes de significância.",
                "A influência estatística só é ativada após teste pareado prequential com pelo menos 250 resultados e limite conservador de confiança.",
            ],
        }

    def performance_snapshot(self) -> dict[str, Any]:
        summary = self._validation_summary()
        summary["total_evaluated_lifetime"] = self.total_evaluated
        summary["promotion_events"] = list(self.promotion_events)
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "transition_pairs": [list(pair) for pair in self.transition_pairs],
            "last_digit": self.last_digit,
            "pending_forecast": self.pending_forecast,
            "paired": list(self.paired),
            "total_evaluated": self.total_evaluated,
            "blend_active": bool(self.blend_active),
            "promotion_events": list(self.promotion_events),
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise ValueError("Estado do analista estatístico inválido.")
        version = int(data.get("version", 0) or 0)
        if version != self.VERSION:
            raise ValueError("Versão do analista estatístico incompatível; o histórico será reconstruído.")
        pairs_source = data.get("transition_pairs", [])
        if not isinstance(pairs_source, list):
            raise ValueError("Histórico de transições inválido.")
        pairs: deque[tuple[int, int]] = deque(maxlen=HISTORY_LIMIT - 1)
        for pair in pairs_source[-(HISTORY_LIMIT - 1):]:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not _valid_digit(pair[0])
                or not _valid_digit(pair[1])
            ):
                raise ValueError("Par de transição persistido inválido.")
            pairs.append((int(pair[0]), int(pair[1])))
        self.transition_pairs = pairs

        last_digit = data.get("last_digit")
        if last_digit is not None and not _valid_digit(last_digit):
            raise ValueError("Último dígito persistido inválido.")
        self.last_digit = int(last_digit) if last_digit is not None else None

        pending = data.get("pending_forecast")
        if pending is not None:
            if not isinstance(pending, dict):
                raise ValueError("Previsão estatística pendente inválida.")
            for key in ("base_p_even", "analyst_p_even", "candidate_p_even", "combined_p_even", "candidate_blend_weight", "blend_weight"):
                if not _finite(pending.get(key)):
                    raise ValueError("Probabilidade estatística pendente inválida.")
            if any(not 0.0 <= float(pending[key]) <= 1.0 for key in ("base_p_even", "analyst_p_even", "combined_p_even", "blend_weight")):
                raise ValueError("Probabilidade estatística pendente fora dos limites.")
            pending_digit = pending.get("condition_digit")
            if pending_digit is not None and not _valid_digit(pending_digit):
                raise ValueError("Dígito condicionante persistido inválido.")
            self.pending_forecast = dict(pending)
        else:
            self.pending_forecast = None

        paired_source = data.get("paired", [])
        if not isinstance(paired_source, list):
            raise ValueError("Validação estatística persistida inválida.")
        self.paired.clear()
        for row in paired_source[-MAX_VALIDATION_ROWS:]:
            if not isinstance(row, dict):
                raise ValueError("Linha de validação estatística inválida.")
            cleaned = {}
            for key in ("base_brier", "analyst_brier", "challenger_brier", "blended_brier"):
                if not _finite(row.get(key)) or not 0.0 <= float(row[key]) <= 1.0:
                    raise ValueError("Brier estatístico persistido inválido.")
                cleaned[key] = float(row[key])
            actual_digit = row.get("actual_digit")
            if not _valid_digit(actual_digit):
                raise ValueError("Resultado estatístico persistido inválido.")
            cleaned["actual_digit"] = int(actual_digit)
            self.paired.append(cleaned)
        self.total_evaluated = max(0, int(data.get("total_evaluated", len(self.paired)) or 0))
        events = data.get("promotion_events", [])
        self.promotion_events = deque(
            [dict(event) for event in events[-20:] if isinstance(event, dict)],
            maxlen=20,
        ) if isinstance(events, list) else deque(maxlen=20)
        self.blend_active = bool(data.get("blend_active", False))
        self.last_evaluation = None
        self._validation_summary()
