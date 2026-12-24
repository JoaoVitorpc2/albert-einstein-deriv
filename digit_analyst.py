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



STATISTICIAN_WINDOWS = (20, 50, 100, 250, 500, 1000)
STATISTICIAN_PRIOR_ALPHA = 1.0
STATISTICIAN_TRANSITION_PRIOR = 20.0


def _gamma_regularized_q(shape: float, value: float) -> float:
    """Regularized upper incomplete gamma Q(shape, value), stdlib only."""
    if shape <= 0.0 or value < 0.0 or not math.isfinite(shape + value):
        return 1.0
    if value == 0.0:
        return 1.0
    log_factor = -value + shape * math.log(value) - math.lgamma(shape)
    if value < shape + 1.0:
        term = total = 1.0 / shape
        denominator = shape
        for _ in range(1, 300):
            denominator += 1.0
            term *= value / denominator
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        lower = total * math.exp(log_factor)
        return max(0.0, min(1.0, 1.0 - lower))

    tiny = 1e-300
    b = value + 1.0 - shape
    c = 1.0 / tiny
    d = 1.0 / max(tiny, b)
    result = d
    for index in range(1, 300):
        coefficient = -float(index) * (float(index) - shape)
        b += 2.0
        d = coefficient * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return max(0.0, min(1.0, math.exp(log_factor) * result))


def _digit_distribution_metrics(sample: list[int], window: int) -> dict[str, Any]:
    counts = [0] * 10
    for digit in sample:
        counts[digit] += 1
    total = len(sample)
    alpha = STATISTICIAN_PRIOR_ALPHA
    posterior = [
        (count + alpha) / (total + 10.0 * alpha)
        for count in counts
    ] if total else [0.1] * 10
    raw = [count / total for count in counts] if total else [0.1] * 10
    even_count = sum(counts[::2])
    parity_p = (
        (even_count + 5.0 * alpha) / (total + 10.0 * alpha)
        if total else 0.5
    )
    entropy = -math.fsum(p * math.log2(p) for p in raw if p > 0.0)
    expected = total / 10.0
    chi_square = (
        math.fsum((count - expected) ** 2 / expected for count in counts)
        if total else None
    )
    # A chi-square p-value is only interpreted when every expected cell >= 5.
    p_value = (
        _gamma_regularized_q(4.5, float(chi_square) / 2.0)
        if chi_square is not None and total >= 50 else None
    )
    return {
        "window": int(window),
        "samples": total,
        "counts": counts,
        "observed_probabilities": raw,
        "posterior_digit_probabilities": posterior,
        "observed_p_even": even_count / total if total else None,
        "posterior_p_even": parity_p,
        "entropy_bits": entropy,
        "normalized_entropy": entropy / math.log2(10.0) if total else None,
        "pearson_chi_square": chi_square,
        "chi_square_df": 9,
        "chi_square_p_value": p_value,
        "chi_square_status": (
            "TESTABLE" if total >= 50 else "INSUFFICIENT_EXPECTED_COUNTS"
        ),
        "max_digit_deviation_pp": (
            max(abs(value - 0.10) * 100.0 for value in raw)
            if total else None
        ),
    }


def _digit_total_variation(left: list[float], right: list[float]) -> float:
    return 0.5 * math.fsum(abs(a - b) for a, b in zip(left, right))


def _digit_js_divergence(left: list[float], right: list[float]) -> float:
    midpoint = [(a + b) / 2.0 for a, b in zip(left, right)]
    def kl(source: list[float], target: list[float]) -> float:
        return math.fsum(
            p * math.log2(p / q)
            for p, q in zip(source, target)
            if p > 0.0 and q > 0.0
        )
    return 0.5 * kl(left, midpoint) + 0.5 * kl(right, midpoint)


def _digit_autocorrelation(values: list[int], lag: int) -> float | None:
    if lag <= 0 or len(values) <= lag + 1:
        return None
    series = [1.0 if value % 2 == 0 else -1.0 for value in values]
    left = series[:-lag]
    right = series[lag:]
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        math.fsum(value * value for value in left_centered)
        * math.fsum(value * value for value in right_centered)
    )
    if denominator <= 1e-12:
        return None
    value = math.fsum(
        a * b for a, b in zip(left_centered, right_centered)
    ) / denominator
    return max(-1.0, min(1.0, value))


class DigitStatistician:
    """Agente estatístico de dígitos; analisa o histórico e nunca altera compras.

    O agente calcula distribuições multinomiais suavizadas, testes de aderência,
    entropia, transições 10x10, lacunas entre aparições, autocorrelação e mudanças
    entre janelas. A previsão própria é enviada ao Professor para feedback
    prequential, mas não participa do ensemble nem do quorum 4/6.
    """

    VERSION = 1

    def analyze(self, history: list[int] | deque[int]) -> dict[str, Any]:
        raw_history = list(history)
        if any(not _valid_digit(value) for value in raw_history):
            raise ValueError("O Digit Statistician recebeu um histórico com dígito inválido.")
        digits = [int(value) for value in raw_history[-1000:]]
        distributions: list[dict[str, Any]] = []

        for window in STATISTICIAN_WINDOWS:
            sample = digits[-window:]
            distributions.append(_digit_distribution_metrics(sample, window))

        reference = distributions[-1]
        if not reference["samples"]:
            reference_distribution = [0.1] * 10
        else:
            reference_distribution = reference["observed_probabilities"]

        comparisons: list[dict[str, Any]] = []
        for row in distributions:
            if row["window"] == reference["window"] or not row["samples"]:
                continue
            sample_distribution = row["observed_probabilities"]
            tv = _digit_total_variation(sample_distribution, reference_distribution)
            js = _digit_js_divergence(sample_distribution, reference_distribution)
            comparisons.append({
                "window": row["window"],
                "reference_window": reference["window"],
                "samples": row["samples"],
                "total_variation": tv,
                "jensen_shannon_divergence_bits": js,
                "overlapping_windows": True,
                "interpretation": (
                    "Diferença descritiva entre janelas móveis; não é teste "
                    "de significância nem evidência independente."
                ),
            })

        transition_matrix = [[0] * 10 for _ in range(10)]
        for previous, following in zip(digits[:-1], digits[1:]):
            transition_matrix[previous][following] += 1
        condition_digit = digits[-1] if digits else None
        transition_counts = (
            list(transition_matrix[condition_digit])
            if condition_digit is not None else [0] * 10
        )
        transition_samples = sum(transition_counts)
        transition_even = sum(transition_counts[::2])
        parent_even = float(reference["posterior_p_even"])
        transition_probability = (
            (transition_even + STATISTICIAN_TRANSITION_PRIOR * parent_even)
            / (transition_samples + STATISTICIAN_TRANSITION_PRIOR)
            if condition_digit is not None else 0.5
        )
        transition_probability = max(0.0, min(1.0, transition_probability))
        transition_probabilities = [
            (count + 1.0) / (transition_samples + 10.0)
            for count in transition_counts
        ]

        gaps = []
        for digit in range(10):
            distance = next(
                (offset for offset, value in enumerate(reversed(digits)) if value == digit),
                len(digits) + 1,
            )
            gaps.append(int(distance))

        autocorrelation = {
            str(lag): _digit_autocorrelation(digits, lag)
            for lag in (1, 2, 3, 5, 10)
        }
        parity_switch_rate = (
            sum(a % 2 != b % 2 for a, b in zip(digits[:-1], digits[1:]))
            / (len(digits) - 1)
            if len(digits) > 1 else None
        )
        current_digit_streak = 0
        if digits:
            last = digits[-1]
            for value in reversed(digits):
                if value != last:
                    break
                current_digit_streak += 1
        current_parity_streak = 0
        if digits:
            last_parity = digits[-1] % 2
            for value in reversed(digits):
                if value % 2 != last_parity:
                    break
                current_parity_streak += 1

        by_window = [
            float(row["posterior_p_even"])
            for row in distributions if row["samples"] >= 20
        ]
        marginal_probability = (
            statistics.median(by_window) if by_window else 0.5
        )
        transition_weight = (
            0.30 * transition_samples / (transition_samples + 30.0)
            if transition_samples else 0.0
        )
        raw_probability = (
            (1.0 - transition_weight) * marginal_probability
            + transition_weight * transition_probability
        )
        history_confidence = len(digits) / (len(digits) + 100.0) if digits else 0.0
        p_even = 0.5 + (raw_probability - 0.5) * history_confidence
        p_even = max(0.0, min(1.0, p_even))
        vote = (
            "EVEN" if p_even > 0.505
            else "ODD" if p_even < 0.495
            else "NEUTRAL"
        )

        comparison_50 = next(
            (row for row in comparisons if row["window"] == 50), None
        )
        if len(digits) < 50:
            regime_status = "WARMUP"
        elif comparison_50 and comparison_50["total_variation"] >= 0.15:
            regime_status = "NOTABLE_DISTRIBUTION_SHIFT"
        elif comparison_50 and comparison_50["total_variation"] >= 0.08:
            regime_status = "MODERATE_DISTRIBUTION_SHIFT"
        else:
            regime_status = "STABLE_DISTRIBUTION"

        normalized_entropy = float(reference["normalized_entropy"] or 0.0)
        shift = float(comparison_50["total_variation"]) if comparison_50 else 0.0
        lag_one = autocorrelation["1"]
        context_features = {
            "regime_status": regime_status,
            "entropy_bucket": int(round(normalized_entropy * 4.0)),
            "parity_probability_bucket": int(round(p_even * 10.0)),
            "distribution_shift_bucket": int(round(shift * 10.0)),
            "autocorrelation_lag1_bucket": (
                int(round((float(lag_one) + 1.0) * 5.0))
                if lag_one is not None else 5
            ),
        }

        feature_vector: list[float] = []
        for row in distributions:
            feature_vector.extend(
                max(-1.0, min(1.0, 2.0 * value - 1.0))
                for value in row["posterior_digit_probabilities"]
            )
            feature_vector.extend([
                max(-1.0, min(1.0, 2.0 * float(row["posterior_p_even"]) - 1.0)),
                max(-1.0, min(1.0, 2.0 * float(row["normalized_entropy"] or 0.0) - 1.0)),
                max(-1.0, min(1.0, float(row["max_digit_deviation_pp"] or 0.0) / 50.0 - 1.0)),
                max(-1.0, min(1.0, float(row["pearson_chi_square"] or 0.0) / 100.0 - 1.0)),
            ])
        # Inclui a matriz de transição 10x10 inteira no vetor enviado ao Professor.
        for transition_row in transition_matrix:
            row_total = sum(transition_row)
            posterior_row = [
                (count + 1.0) / (row_total + 10.0)
                for count in transition_row
            ]
            feature_vector.extend(
                max(-1.0, min(1.0, 2.0 * probability - 1.0))
                for probability in posterior_row
            )
        # A linha condicionada ao último dígito também fica explícita.
        for row in transition_probabilities:
            feature_vector.append(max(-1.0, min(1.0, 2.0 * row - 1.0)))
        feature_vector.extend(max(-1.0, min(1.0, gap / 500.0 - 1.0)) for gap in gaps)
        feature_vector.extend(
            float(value) if value is not None else 0.0
            for value in autocorrelation.values()
        )
        feature_vector.extend([
            max(-1.0, min(1.0, (parity_switch_rate or 0.5) * 2.0 - 1.0)),
            max(-1.0, min(1.0, current_digit_streak / 20.0 - 1.0)),
            max(-1.0, min(1.0, current_parity_streak / 20.0 - 1.0)),
        ])
        if not all(math.isfinite(value) for value in feature_vector):
            raise ArithmeticError("O vetor de features do Digit Statistician contém valor não finito.")

        agent_prediction = {
            "agent_id": "statistician:0",
            "group": "statistician",
            "window": 0,
            "p_even": p_even,
            "vote": vote,
        }
        return {
            "version": self.VERSION,
            "name": "Digit Statistician",
            "status": "READY" if len(digits) >= 50 else "WARMUP",
            "history_samples": len(digits),
            "windows": distributions,
            "comparisons": comparisons,
            "transition": {
                "matrix": transition_matrix,
                "condition_digit": condition_digit,
                "samples": transition_samples,
                "digit_counts": transition_counts,
                "even_count": transition_even,
                "odd_count": transition_samples - transition_even,
                "empirical_p_even": (
                    transition_even / transition_samples if transition_samples else None
                ),
                "smoothed_p_even": transition_probability,
                "smoothed_next_digit_probabilities": transition_probabilities,
                "prior_strength": STATISTICIAN_TRANSITION_PRIOR,
            },
            "gaps_since_digit": gaps,
            "sequence": {
                "current_digit_streak": current_digit_streak,
                "current_parity_streak": current_parity_streak,
                "parity_switch_rate": parity_switch_rate,
                "parity_autocorrelation": autocorrelation,
            },
            "regime": {
                "status": regime_status,
                "short_vs_long_total_variation": shift,
                "reference_window": reference["window"],
                "comparison_is_independent": False,
            },
            "prediction": {
                "agent_id": agent_prediction["agent_id"],
                "p_even": p_even,
                "p_odd": 1.0 - p_even,
                "vote": vote,
                "marginal_probability": marginal_probability,
                "transition_probability": transition_probability,
                "transition_weight": transition_weight,
                "history_confidence": history_confidence,
            },
            "agent_prediction": agent_prediction,
            "context_features": context_features,
            "feature_vector": feature_vector,
            "feature_count": len(feature_vector),
            "role": "PROFESSOR_FEEDBACK_ONLY",
            "decision_effect": "DIAGNOSTIC_ONLY",
            "warnings": [
                "Janelas móveis se sobrepõem; comparações são descritivas e não independentes.",
                "O qui-quadrado só recebe p-valor quando há pelo menos 50 observações.",
                "Frequências e lacunas passadas não tornam um dígito atrasado mais provável.",
                "A previsão do especialista é pontuada pelo Professor somente após o próximo resultado.",
                "Este agente não entra no ensemble, não altera o quorum 4/6 e não autoriza compras.",
            ],
        }

