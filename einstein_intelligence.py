"""Evidence-first statistical and economic supervision for Albert Einstein AI.

This module contains diagnostics only. It never predicts parity, changes the
4/6 quorum, or learns from a result before that result is observed.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Iterable

EPSILON = 1e-12
DEFAULT_HAC_LAGS = 10
DEFAULT_CALIBRATION_NEIGHBORS = 50
DEFAULT_CALIBRATION_MIN_SAMPLES = 30
DEFAULT_EV_MARGIN_RATE = 0.02
GROUP_WEIGHTS = {"core": 0.60, "direction": 0.20, "counter": 0.20}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _mean(values: Iterable[float]) -> float | None:
    rows = [float(value) for value in values if _finite(value)]
    return math.fsum(rows) / len(rows) if rows else None


def newey_west_standard_error(values: list[float], max_lag: int = DEFAULT_HAC_LAGS) -> float | None:
    """Bartlett-kernel Newey-West HAC standard error for a sample mean."""
    clean = [float(value) for value in values if _finite(value)]
    n = len(clean)
    if n < 2:
        return None
    mean = statistics.fmean(clean)
    centered = [value - mean for value in clean]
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


def mean_confidence_interval(
    values: list[float], *, z: float = 1.96, max_lag: int = DEFAULT_HAC_LAGS
) -> dict[str, Any]:
    clean = [float(value) for value in values if _finite(value)]
    if not clean:
        return {"n": 0, "mean": None, "standard_error": None, "lower": None, "upper": None,
                "method": "Newey-West HAC (Bartlett)"}
    mean = statistics.fmean(clean)
    se = newey_west_standard_error(clean, max_lag=max_lag)
    if se is None:
        lower = upper = None
    else:
        lower, upper = mean - float(z) * se, mean + float(z) * se
    return {
        "n": len(clean), "mean": mean, "standard_error": se,
        "lower": lower, "upper": upper,
        "method": "Newey-West HAC (Bartlett)",
        "max_lag": min(max(0, int(max_lag)), max(0, len(clean) - 1)),
    }


def wilson_interval(successes: int, samples: int, *, z: float = 1.96) -> dict[str, Any]:
    """Wilson score interval for a Bernoulli proportion."""
    n = int(samples)
    k = int(successes)
    if n <= 0 or k < 0 or k > n:
        return {"lower": None, "upper": None, "estimate": None, "samples": max(0, n)}
    p = k / n
    z2 = float(z) ** 2
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    radius = (
        float(z) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denominator
    )
    return {
        "lower": _clamp(center - radius, 0.0, 1.0),
        "upper": _clamp(center + radius, 0.0, 1.0),
        "estimate": p,
        "samples": n,
        "successes": k,
        "confidence_level": 0.95 if abs(float(z) - 1.96) < 1e-9 else None,
        "method": "Wilson score interval",
    }


def _decision_row(row: dict[str, Any]) -> dict[str, Any] | None:
    decision = row.get("decision", row.get("prediction"))
    actual = row.get("actual_parity")
    if decision not in ("EVEN", "ODD") or actual not in ("EVEN", "ODD"):
        return None
    probability = row.get("decision_probability")
    if not _finite(probability):
        p_even = row.get("p_even")
        if not _finite(p_even):
            return None
        probability = float(p_even) if decision == "EVEN" else 1.0 - float(p_even)
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        return None
    success = int(decision == actual)
    p_even_value = row.get("p_even")
    if not _finite(p_even_value):
        p_even_value = probability if decision == "EVEN" else 1.0 - probability
    return {
        "decision": decision,
        "actual_parity": actual,
        "probability": probability,
        "success": success,
        "p_even": float(p_even_value),
        "brier": (probability - success) ** 2,
    }


def calibration_report(rows: list[dict[str, Any]], *, bins: int = 5) -> dict[str, Any]:
    """Reliability report using only resolved, non-WAIT chronological forecasts."""
    clean = [_decision_row(row) for row in rows if isinstance(row, dict)]
    records = [row for row in clean if row is not None]
    n = len(records)
    if n == 0:
        return {
            "status": "INSUFFICIENT_DATA", "samples": 0, "accuracy": None,
            "brier": None, "log_loss": None, "ece": None, "mce": None, "bins": [],
            "method": "prequential reliability bins + Wilson intervals",
        }
    bin_count = max(2, min(20, int(bins)))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(bin_count)]
    for row in records:
        index = min(bin_count - 1, max(0, int((row["probability"] - 0.5) / 0.5 * bin_count)))
        buckets[index].append(row)

    reports = []
    weighted_calibration_error = 0.0
    maximum_calibration_error = 0.0
    for index, bucket in enumerate(buckets):
        if not bucket:
            reports.append({
                "lower_probability": 0.5 + 0.5 * index / bin_count,
                "upper_probability": 0.5 + 0.5 * (index + 1) / bin_count,
                "samples": 0, "mean_probability": None, "observed_accuracy": None,
                "calibration_error": None, "wilson": wilson_interval(0, 0),
            })
            continue
        mean_probability = statistics.fmean(row["probability"] for row in bucket)
        observed = statistics.fmean(row["success"] for row in bucket)
        error = abs(mean_probability - observed)
        weighted_calibration_error += len(bucket) / n * error
        maximum_calibration_error = max(maximum_calibration_error, error)
        reports.append({
            "lower_probability": 0.5 + 0.5 * index / bin_count,
            "upper_probability": 0.5 + 0.5 * (index + 1) / bin_count,
            "samples": len(bucket),
            "mean_probability": mean_probability,
            "observed_accuracy": observed,
            "calibration_error": error,
            "wilson": wilson_interval(sum(row["success"] for row in bucket), len(bucket)),
        })
    accuracy = statistics.fmean(row["success"] for row in records)
    brier = statistics.fmean(row["brier"] for row in records)
    log_loss = statistics.fmean(
        -math.log(max(EPSILON, row["probability"] if row["success"] else 1.0 - row["probability"]))
        for row in records
    )
    return {
        "status": "MEASURED",
        "samples": n,
        "accuracy": accuracy,
        "brier": brier,
        "log_loss": log_loss,
        "ece": weighted_calibration_error,
        "mce": maximum_calibration_error,
        "bins": reports,
        "method": "prequential reliability bins + Wilson intervals",
        "warning": "Calibration describes past resolved forecasts; it does not guarantee future calibration.",
    }


def expected_value_reference(
    rows: list[dict[str, Any]],
    predicted_probability: float | None,
    *,
    predicted_decision: str | None = None,
    neighbors: int = DEFAULT_CALIBRATION_NEIGHBORS,
    minimum_samples: int = DEFAULT_CALIBRATION_MIN_SAMPLES,
) -> dict[str, Any]:
    """Conservative local success-rate estimate from nearest historical forecasts."""
    if not _finite(predicted_probability) or not 0.5 <= float(predicted_probability) <= 1.0:
        return {
            "ready": False, "reason": "Probabilidade da direção ausente ou inválida.",
            "samples": 0, "minimum_samples": int(minimum_samples),
            "lower_probability": None, "point_probability": None,
        }
    if predicted_decision is not None and predicted_decision not in ("EVEN", "ODD"):
        return {
            "ready": False, "reason": "Direção prevista ausente ou inválida.",
            "samples": 0, "minimum_samples": int(minimum_samples),
            "lower_probability": None, "point_probability": None,
        }
    records = []
    for chronological_index, source_row in enumerate(rows):
        if not isinstance(source_row, dict):
            continue
        resolved = _decision_row(source_row)
        if resolved is not None and (
            predicted_decision is None or resolved["decision"] == predicted_decision
        ):
            records.append((chronological_index, resolved))
    # Seleciona os vizinhos pela confiança prevista, mas restaura a ordem
    # temporal antes do HAC. HAC sobre registros ordenados por distância de
    # probabilidade destruiria a autocorrelação que a correção deve medir.
    ranked = sorted(
        records,
        key=lambda item: abs(item[1]["probability"] - float(predicted_probability)),
    )
    selected_ranked = ranked[:max(1, min(10_000, int(neighbors)))]
    selected = [item[1] for item in sorted(selected_ranked, key=lambda item: item[0])]
    n = len(selected)
    if n < int(minimum_samples):
        return {
            "ready": False,
            "reason": f"Evidência cronológica insuficiente: {n}/{int(minimum_samples)} previsões comparáveis.",
            "samples": n, "minimum_samples": int(minimum_samples),
            "lower_probability": None, "point_probability": None,
        }
    successes = sum(row["success"] for row in selected)
    wilson = wilson_interval(successes, n, z=1.96)
    success_values = [float(row["success"]) for row in selected]
    hac = mean_confidence_interval(success_values, z=1.96, max_lag=10)
    point = float(wilson["estimate"])
    # Combina a proteção finita da Wilson com a incerteza HAC por dependência
    # temporal. Usa o maior erro-padrão entre HAC e IID e o menor limite inferior.
    iid_se = math.sqrt(max(0.0, point * (1.0 - point) / n))
    conservative_se = max(iid_se, float(hac["standard_error"] or 0.0))
    hac_lower = _clamp(point - 1.96 * conservative_se, 0.0, 1.0)
    lower_probability = min(float(wilson["lower"]), hac_lower)
    upper_probability = max(float(wilson["upper"]), _clamp(point + 1.96 * conservative_se, 0.0, 1.0))
    interval = {
        "lower": lower_probability, "upper": upper_probability,
        "estimate": point, "samples": n, "successes": successes,
        "method": "conservative envelope: Wilson score + Newey-West HAC",
        "wilson_lower": wilson["lower"], "hac_lower": hac_lower,
        "hac_standard_error": hac["standard_error"], "iid_standard_error": iid_se,
        "hac_max_lag": hac.get("max_lag", 0),
    }
    return {
        "ready": True,
        "reason": "Estimativa conservadora calculada com previsões resolvidas e comparáveis.",
        "samples": n,
        "minimum_samples": int(minimum_samples),
        "neighbors": n,
        "target_probability": float(predicted_probability),
        "target_decision": predicted_decision,
        "mean_neighbor_probability": statistics.fmean(row["probability"] for row in selected),
        "point_probability": point,
        "lower_probability": lower_probability,
        "upper_probability": upper_probability,
        "wilson_lower_probability": wilson["lower"],
        "hac_lower_probability": hac_lower,
        "hac_standard_error": hac["standard_error"],
        "confidence_interval": interval,
        "method": "nearest-neighbor empirical hit rate + conservative Wilson/HAC lower bound",
    }


def expected_value_gate(
    reference: dict[str, Any],
    ask_price: float,
    gross_payout: float,
    *,
    minimum_margin_rate: float = DEFAULT_EV_MARGIN_RATE,
) -> dict[str, Any]:
    """EV in account currency: p * gross_payout - ask_price."""
    ask = float(ask_price) if _finite(ask_price) else math.nan
    payout = float(gross_payout) if _finite(gross_payout) else math.nan
    lower_p = reference.get("lower_probability") if isinstance(reference, dict) else None
    if not _finite(ask) or not _finite(payout) or ask <= 0.0 or payout <= 0.0:
        return {"passed": False, "status": "INVALID_QUOTE", "expected_value": None,
                "required_margin": None, "reason": "Preço ou pagamento ofertado inválido."}
    if not isinstance(reference, dict) or reference.get("ready") is not True or not _finite(lower_p):
        return {"passed": False, "status": "INSUFFICIENT_CALIBRATION", "expected_value": None,
                "required_margin": ask * minimum_margin_rate,
                "reason": str(reference.get("reason", "Calibração insuficiente.")) if isinstance(reference, dict) else "Calibração insuficiente."}
    if not 0.0 <= float(lower_p) <= 1.0:
        return {"passed": False, "status": "INVALID_CALIBRATION", "expected_value": None,
                "required_margin": ask * minimum_margin_rate,
                "reason": "Limite inferior de probabilidade fora do intervalo válido."}
    conservative_ev = float(lower_p) * payout - ask
    required_margin = ask * max(0.0, float(minimum_margin_rate))
    passed = math.isfinite(conservative_ev) and conservative_ev > required_margin
    return {
        "passed": bool(passed),
        "status": "PASS" if passed else "NON_POSITIVE_MARGIN",
        "ask_price": ask,
        "gross_payout": payout,
        "lower_probability": float(lower_p),
        "expected_value": conservative_ev,
        "required_margin": required_margin,
        "expected_value_per_stake": conservative_ev / ask,
        "margin_rate": max(0.0, float(minimum_margin_rate)),
        "reason": (
            "EV conservador acima da margem mínima."
            if passed else "EV conservador não superou a margem mínima; compra bloqueada."
        ),
        "formula": "EV = p_inferior * payout_bruto - preço_de_entrada",
    }


def _agent_groups(row: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    agents = row.get("agent_predictions")
    groups: dict[str, list[dict[str, Any]]] = {key: [] for key in GROUP_WEIGHTS}
    if not isinstance(agents, list):
        return groups
    for item in agents:
        if not isinstance(item, dict):
            continue
        agent_id = str(item.get("agent_id", "")).strip()
        group = str(item.get("group", ""))
        probability = item.get("p_even")
        if (
            agent_id and group in groups and _finite(probability)
            and 0.0 <= float(probability) <= 1.0
        ):
            groups[group].append({
                "agent_id": agent_id,
                "p_even": float(probability),
                "ensemble_weight": (
                    float(item.get("ensemble_weight"))
                    if _finite(item.get("ensemble_weight")) else None
                ),
            })
    return groups


def _ablation_snapshot_issues(row: dict[str, Any]) -> list[str]:
    """Validate the exact per-forecast inputs needed by the ablation estimator."""
    issues: set[str] = set()
    raw_agents = row.get("agent_predictions")
    if not isinstance(raw_agents, list) or not raw_agents:
        issues.add("MISSING_AGENT_SNAPSHOT")
        raw_agents = []

    seen_ids: set[str] = set()
    grouped_ids: dict[str, list[str]] = {key: [] for key in GROUP_WEIGHTS}
    core_weights: list[float] = []
    for item in raw_agents:
        if not isinstance(item, dict):
            issues.add("INVALID_AGENT_RECORD")
            continue
        agent_id = str(item.get("agent_id", "")).strip()
        group = str(item.get("group", ""))
        probability = item.get("p_even")
        if not agent_id:
            issues.add("MISSING_AGENT_ID")
            continue
        if agent_id in seen_ids:
            issues.add("DUPLICATE_AGENT_ID")
            continue
        seen_ids.add(agent_id)
        if group == "statistician":
            if agent_id != "statistician:0":
                issues.add("INVALID_STATISTICIAN_AGENT_ID")
            if not _finite(probability) or not 0.0 <= float(probability) <= 1.0:
                issues.add("INVALID_AGENT_PROBABILITY")
            # O especialista recebe feedback independente do Professor, mas
            # permanece fora dos pesos baseline/challenger nesta fase.
            continue
        if group not in GROUP_WEIGHTS:
            issues.add("INVALID_AGENT_GROUP")
            continue
        grouped_ids[group].append(agent_id)
        if not _finite(probability) or not 0.0 <= float(probability) <= 1.0:
            issues.add("INVALID_AGENT_PROBABILITY")
        if group == "core":
            weight = item.get("ensemble_weight")
            if not _finite(weight) or float(weight) <= 0.0:
                issues.add("INVALID_CORE_ENSEMBLE_WEIGHT")
            else:
                core_weights.append(float(weight))

    if not any(grouped_ids.values()):
        issues.add("EMPTY_AGENT_GROUPS")

    teacher_weights = row.get("agent_weights")
    if not isinstance(teacher_weights, dict):
        issues.add("MISSING_TEACHER_WEIGHTS")
        teacher_weights = {}

    # O Professor also audits the isolated statistician agent, but it has no
    # ensemble teacher weight until an independent promotion is deliberately made.
    weighted_agent_ids = {
        agent_id for rows_in_group in grouped_ids.values() for agent_id in rows_in_group
    }
    # The live snapshot stores zero-weight placeholders for direction agents
    # that were not ready yet. Accept only those harmless extra placeholders.
    missing_weights = weighted_agent_ids - set(str(key) for key in teacher_weights)
    extra_weights = set(str(key) for key in teacher_weights) - weighted_agent_ids
    if missing_weights:
        issues.add("MISSING_TEACHER_AGENT_WEIGHT")
    for extra_id in extra_weights:
        value = teacher_weights.get(extra_id)
        if not extra_id.startswith("direction:") or not _finite(value) or float(value) != 0.0:
            issues.add("UNEXPECTED_TEACHER_AGENT_WEIGHT")

    for group, agent_ids in grouped_ids.items():
        if not agent_ids:
            continue
        values = [teacher_weights.get(agent_id) for agent_id in agent_ids]
        if any(not _finite(value) or float(value) <= 0.0 for value in values):
            issues.add(f"INVALID_{group.upper()}_TEACHER_WEIGHT")
        elif abs(math.fsum(float(value) for value in values) - 1.0) > 1e-6:
            issues.add(f"UNNORMALIZED_{group.upper()}_TEACHER_WEIGHTS")

    if grouped_ids["core"] and (
        len(core_weights) != len(grouped_ids["core"])
        or abs(math.fsum(core_weights) - 1.0) > 1e-6
    ):
        issues.add("UNNORMALIZED_CORE_ENSEMBLE_WEIGHTS")

    if str(row.get("active_model", "")).lower() not in ("baseline", "challenger"):
        issues.add("INVALID_ACTIVE_MODEL")

    for key in ("p_even", "baseline_p_even", "challenger_p_even", "council_p_even"):
        value = row.get(key)
        if not _finite(value) or not 0.0 <= float(value) <= 1.0:
            issues.add(f"INVALID_{key.upper()}")

    council_weight = row.get("council_weight")
    if not _finite(council_weight) or not 0.0 <= float(council_weight) <= 0.35:
        issues.add("INVALID_COUNCIL_WEIGHT")
    if not _finite(row.get("digit_analyst_delta")):
        issues.add("MISSING_OR_INVALID_ANALYST_DELTA")
    return sorted(issues)


def _core_quorum_direction(groups: dict[str, list[dict[str, Any]]]) -> tuple[str, float]:
    """Reconstruct the live 4/6 direction and median confirmation."""
    core = groups.get("core", [])
    votes_even = 0
    votes_odd = 0
    for item in core:
        vote = str(item.get("vote") or (
            "EVEN" if item["p_even"] > 0.5
            else "ODD" if item["p_even"] < 0.5
            else "NEUTRAL"
        ))
        votes_even += int(vote == "EVEN")
        votes_odd += int(vote == "ODD")
    median_probability = (
        float(statistics.median(item["p_even"] for item in core))
        if core else 0.5
    )
    candidate = "EVEN" if votes_even >= 4 else "ODD" if votes_odd >= 4 else "WAIT"
    if (
        (candidate == "EVEN" and median_probability <= 0.5)
        or (candidate == "ODD" and median_probability >= 0.5)
    ):
        candidate = "WAIT"
    return candidate, median_probability


def _apply_analyst_delta_with_quorum_guard(
    row: dict[str, Any], professor_probability: float, digit_delta: float
) -> float:
    """Reapply the live analyst blend and preserve the original 4/6 side."""
    combined = _clamp(professor_probability + digit_delta, 0.0, 1.0)
    candidate, _ = _core_quorum_direction(_agent_groups(row))
    if (
        (candidate == "EVEN" and combined < 0.5)
        or (candidate == "ODD" and combined > 0.5)
    ):
        return _clamp(professor_probability, 0.0, 1.0)
    return combined


def _ensemble_probability_from_snapshot(
    row: dict[str, Any],
    *,
    active_model: str,
    omit_agent: str | None = None,
    omit_group: str | None = None,
) -> float | None:
    """Rebuild the median baseline or the gated 18-agent challenger."""
    if active_model not in ("baseline", "challenger"):
        return None
    groups = _agent_groups(row)
    if active_model == "baseline":
        if omit_group == "core":
            # Sem os seis agentes-base, o comparador neutro é 0.5.
            return 0.5
        core_members = [
            item for item in groups["core"]
            if item["agent_id"] != omit_agent
        ]
        if not core_members:
            return 0.5
        return float(statistics.median(item["p_even"] for item in core_members))

    teacher_weights = row.get("agent_weights", {})
    if not isinstance(teacher_weights, dict):
        return None

    components: list[tuple[float, float]] = []
    for group, group_weight in GROUP_WEIGHTS.items():
        if omit_group == group:
            continue
        members = [item for item in groups[group] if item["agent_id"] != omit_agent]
        if not members:
            continue
        member_weights: list[tuple[float, float]] = []
        for item in members:
            value = teacher_weights.get(item["agent_id"])
            if not _finite(value) or float(value) <= 0.0:
                return None
            member_weights.append((item["p_even"], float(value)))
        member_total = math.fsum(weight for _, weight in member_weights)
        if not math.isfinite(member_total) or member_total <= EPSILON:
            return None
        probability = math.fsum(
            value * weight for value, weight in member_weights
        ) / member_total
        components.append((probability, group_weight))

    if not components:
        combined_agents = 0.5
    else:
        component_total = math.fsum(weight for _, weight in components)
        combined_agents = math.fsum(
            probability * weight for probability, weight in components
        ) / component_total
    council_p = row.get("council_p_even")
    council_weight = row.get("council_weight")
    if not _finite(council_p) or not _finite(council_weight):
        return None
    combined = (
        (1.0 - float(council_weight)) * combined_agents
        + float(council_weight) * float(council_p)
    )

    # Recreate the live direction guard against the full, unablated 4/6 core quorum.
    candidate, core_median = _core_quorum_direction(groups)
    if (
        (candidate == "EVEN" and combined < 0.5)
        or (candidate == "ODD" and combined > 0.5)
    ):
        combined = core_median
    return _clamp(combined, 0.0, 1.0)


def _ablated_probability(
    row: dict[str, Any],
    *,
    omit_agent: str | None = None,
    omit_group: str | None = None,
) -> float | None:
    active_model = str(row.get("active_model", "")).lower()
    professor_probability = _ensemble_probability_from_snapshot(
        row,
        active_model=active_model,
        omit_agent=omit_agent,
        omit_group=omit_group,
    )
    digit_delta = row.get("digit_analyst_delta")
    if professor_probability is None or not _finite(digit_delta):
        return None
    # Keep the analyst's exact residual fixed while removing one agent/group,
    # and apply the same final-direction guard as the live prediction path.
    return _apply_analyst_delta_with_quorum_guard(
        row, professor_probability, float(digit_delta)
    )


def contribution_report(rows: list[dict[str, Any]], *, minimum_samples: int = 30) -> dict[str, Any]:
    """Chronological leave-one-agent/group-out diagnostics with strict reconstruction."""
    resolved_rows = [
        row for row in rows
        if isinstance(row, dict) and row.get("actual_parity") in ("EVEN", "ODD")
    ]
    full_losses: list[float] = []
    reconstruction_errors: list[float] = []
    baseline_errors: list[float] = []
    challenger_errors: list[float] = []
    active_errors: list[float] = []
    agent_deltas: dict[str, list[float]] = {}
    group_deltas: dict[str, list[float]] = {}
    reconstruction_samples = 0
    reconstruction_verified_samples = 0
    reconstruction_missing_samples = 0
    reconstruction_mismatched_samples = 0
    invalid_agent_rows = 0
    issue_counts: dict[str, int] = {}
    tolerance = 1e-6

    for row in resolved_rows:
        issues = _ablation_snapshot_issues(row)
        if issues:
            reconstruction_missing_samples += 1
            invalid_agent_rows += 1
            for issue in issues:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
            continue

        baseline_probability = _ensemble_probability_from_snapshot(
            row, active_model="baseline"
        )
        challenger_probability = _ensemble_probability_from_snapshot(
            row, active_model="challenger"
        )
        active_model = str(row["active_model"]).lower()
        active_professor_probability = (
            baseline_probability if active_model == "baseline"
            else challenger_probability
        )
        digit_delta = float(row["digit_analyst_delta"])
        active_probability = (
            _apply_analyst_delta_with_quorum_guard(
                row, active_professor_probability, digit_delta
            )
            if active_professor_probability is not None else None
        )
        if baseline_probability is None or challenger_probability is None or active_probability is None:
            reconstruction_missing_samples += 1
            issue_counts["RECONSTRUCTION_UNAVAILABLE"] = (
                issue_counts.get("RECONSTRUCTION_UNAVAILABLE", 0) + 1
            )
            continue

        row_errors = {
            "baseline": abs(baseline_probability - float(row["baseline_p_even"])),
            "challenger": abs(challenger_probability - float(row["challenger_p_even"])),
            "active_final": abs(active_probability - float(row["p_even"])),
        }
        reconstruction_samples += 1
        baseline_errors.append(row_errors["baseline"])
        challenger_errors.append(row_errors["challenger"])
        active_errors.append(row_errors["active_final"])
        reconstruction_errors.extend(row_errors.values())

        if max(row_errors.values()) > tolerance:
            reconstruction_mismatched_samples += 1
            continue
        reconstruction_verified_samples += 1

        target = 1.0 if row["actual_parity"] == "EVEN" else 0.0
        full_probability = active_probability
        full_loss = (full_probability - target) ** 2
        full_losses.append(full_loss)

        agents = [item for group in _agent_groups(row).values() for item in group]
        for item in agents:
            probability = _ablated_probability(row, omit_agent=item["agent_id"])
            if probability is not None:
                agent_deltas.setdefault(item["agent_id"], []).append(
                    (probability - target) ** 2 - full_loss
                )
        for group in GROUP_WEIGHTS:
            probability = _ablated_probability(row, omit_group=group)
            if probability is not None:
                group_deltas.setdefault(group, []).append(
                    (probability - target) ** 2 - full_loss
                )

    def summarize(deltas: dict[str, list[float]]) -> list[dict[str, Any]]:
        output = []
        for name, values in sorted(deltas.items()):
            interval = mean_confidence_interval(values)
            lower, upper = interval["lower"], interval["upper"]
            status = "INSUFFICIENT" if len(values) < minimum_samples else (
                "INCREMENTAL_VALUE" if lower is not None and lower > 0.0 else
                "NEGATIVE_CONTRIBUTION" if upper is not None and upper < 0.0 else
                "NO_CLEAR_EVIDENCE"
            )
            output.append({
                "id": name, "samples": len(values),
                "mean_brier_increase_when_removed": interval["mean"],
                "hac_lower_95": lower, "hac_upper_95": upper, "status": status,
            })
        return output

    sample_count = len(full_losses)
    if not resolved_rows:
        reconstruction_status = "NOT_AVAILABLE"
    elif (
        reconstruction_samples > 0
        and reconstruction_missing_samples == 0
        and reconstruction_mismatched_samples == 0
        and reconstruction_verified_samples == len(resolved_rows)
    ):
        reconstruction_status = "MATCHED"
    else:
        reconstruction_status = "CHECK_REQUIRED"

    overall_status = "MEASURED" if sample_count else "INSUFFICIENT_DATA"
    if reconstruction_status == "CHECK_REQUIRED":
        overall_status = "RECONSTRUCTION_CHECK_REQUIRED"

    def error_summary(values: list[float]) -> dict[str, Any]:
        return {
            "samples": len(values),
            "mae": _mean(values),
            "max_abs_error": max(values) if values else None,
        }

    return {
        "status": overall_status,
        "samples": sample_count,
        "candidate_rows": len(resolved_rows),
        "minimum_samples_for_evidence": int(minimum_samples),
        "full_reference_brier": _mean(full_losses),
        "reconstruction_samples": reconstruction_samples,
        "reconstruction_verified_samples": reconstruction_verified_samples,
        "reconstruction_missing_samples": reconstruction_missing_samples,
        "reconstruction_mismatched_samples": reconstruction_mismatched_samples,
        "reconstruction_coverage": (
            reconstruction_verified_samples / len(resolved_rows) if resolved_rows else None
        ),
        "reconstruction_mae": _mean(reconstruction_errors),
        "reconstruction_max_abs_error": max(reconstruction_errors) if reconstruction_errors else None,
        "reconstruction_tolerance": tolerance,
        "reconstruction_status": reconstruction_status,
        "reconstruction_by_model": {
            "baseline": error_summary(baseline_errors),
            "challenger": error_summary(challenger_errors),
            "active_final": error_summary(active_errors),
        },
        "invalid_agent_rows": invalid_agent_rows,
        "reconstruction_issue_counts": issue_counts,
        "agents": summarize(agent_deltas),
        "groups": summarize(group_deltas),
        "method": (
            "leave-one-agent/group-out; independently reconstructs baseline and challenger "
            "from stored per-agent snapshots, validates active final probability after the "
            "fixed statistical-analyst residual, checks normalized weights and Council blend, "
            "then computes Brier deltas; 60/20/20 groups; Newey-West HAC intervals"
        ),
        "decision_effect": "DIAGNOSTIC_ONLY",
        "warning": (
            "Incomplete or inconsistent snapshots are excluded from contribution estimates. "
            "A component is not removed or reweighted from this report; evidence must be "
            "confirmed on a separate chronological test and DEMO."
        ),
    }


def regime_report(rows: list[dict[str, Any]], *, block_size: int = 30) -> dict[str, Any]:
    losses = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get("brier")
        if _finite(value) and 0.0 <= float(value) <= 1.0:
            losses.append(float(value))
        elif row.get("actual_parity") in ("EVEN", "ODD") and _finite(row.get("p_even")):
            target = 1.0 if row["actual_parity"] == "EVEN" else 0.0
            losses.append((float(row["p_even"]) - target) ** 2)
    size = max(10, int(block_size))
    if len(losses) < size * 2:
        return {
            "status": "WARMUP", "samples": len(losses), "baseline_brier": None,
            "recent_brier": None, "delta": None, "hac_lower_95": None, "hac_upper_95": None,
            "method": "non-overlapping Brier blocks + Newey-West HAC",
        }
    previous = losses[-2 * size:-size]
    recent = losses[-size:]
    baseline_mean = statistics.fmean(previous)
    recent_mean = statistics.fmean(recent)
    delta = recent_mean - baseline_mean
    se_previous = newey_west_standard_error(previous)
    se_recent = newey_west_standard_error(recent)
    se = math.sqrt((se_previous or 0.0) ** 2 + (se_recent or 0.0) ** 2)
    lower, upper = delta - 1.96 * se, delta + 1.96 * se
    if delta >= 0.035 and lower > 0.010:
        status = "DRIFT_ALERT"
    elif delta >= 0.020 and lower > 0.0:
        status = "WATCH"
    else:
        status = "STABLE"
    return {
        "status": status, "samples": len(losses), "block_size": size,
        "baseline_brier": baseline_mean, "recent_brier": recent_mean,
        "delta": delta, "standard_error": se,
        "hac_lower_95": lower, "hac_upper_95": upper,
        "method": "non-overlapping Brier blocks + Newey-West HAC",
        "decision_effect": "ADVISORY_ONLY",
    }


def uncertainty_report(agent_predictions: list[dict[str, Any]], *, decision: str = "WAIT",
                       p_even: float | None = None) -> dict[str, Any]:
    rows = []
    for item in agent_predictions if isinstance(agent_predictions, list) else []:
        if not isinstance(item, dict) or not _finite(item.get("p_even")):
            continue
        probability = float(item["p_even"])
        if 0.0 <= probability <= 1.0:
            rows.append({"group": str(item.get("group", "")), "p_even": probability})
    if not rows:
        return {"status": "INSUFFICIENT_DATA", "agents": 0, "decision_effect": "ADVISORY_ONLY"}
    probabilities = [row["p_even"] for row in rows]
    standard_deviation = statistics.pstdev(probabilities) if len(probabilities) > 1 else 0.0
    votes_even = sum(value > 0.5 for value in probabilities)
    votes_odd = sum(value < 0.5 for value in probabilities)
    active_votes = votes_even + votes_odd
    agreement = max(votes_even, votes_odd) / active_votes if active_votes else 0.0
    margin = abs(float(p_even) - 0.5) if _finite(p_even) else 0.0
    entropy = statistics.fmean(
        -(
            _clamp(p, EPSILON, 1.0 - EPSILON) * math.log2(_clamp(p, EPSILON, 1.0 - EPSILON))
            + (1.0 - _clamp(p, EPSILON, 1.0 - EPSILON))
            * math.log2(1.0 - _clamp(p, EPSILON, 1.0 - EPSILON))
        )
        for p in probabilities
    )
    if standard_deviation >= 0.18 or (active_votes and agreement < 0.60) or margin < 0.05:
        status = "HIGH_UNCERTAINTY"
    elif standard_deviation >= 0.10 or (active_votes and agreement < 0.75) or margin < 0.12:
        status = "MODERATE_UNCERTAINTY"
    else:
        status = "LOWER_UNCERTAINTY"
    group_counts = {
        group: sum(row["group"] == group for row in rows)
        for group in ("core", "direction", "counter")
    }
    return {
        "status": status, "agents": len(rows), "probability_stddev": standard_deviation,
        "vote_agreement": agreement, "votes_even": votes_even, "votes_odd": votes_odd,
        "mean_binary_entropy": entropy, "ensemble_margin_from_neutral": margin,
        "groups_present": group_counts, "current_decision": decision,
        "would_flag_for_review": status == "HIGH_UNCERTAINTY",
        "decision_effect": "ADVISORY_ONLY",
        "warning": "Este agente mede incerteza; não inverte nem substitui a votação principal 4/6.",
    }


def economic_report(trades: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in trades if isinstance(row, dict)]
    count = len(rows)
    profit = math.fsum(float(row.get("profit", 0.0)) for row in rows if _finite(row.get("profit")))
    stake = math.fsum(float(row.get("stake", 0.0)) for row in rows if _finite(row.get("stake")) and float(row.get("stake")) > 0)
    evs = [float(row["expected_value"]) for row in rows if _finite(row.get("expected_value"))]
    pnl_minus_ev = [
        float(row["profit"]) - float(row["expected_value"])
        for row in rows if _finite(row.get("profit")) and _finite(row.get("expected_value"))
    ]
    return {
        "trades": count, "net_profit": profit, "total_stake": stake,
        "return_on_stake": profit / stake if stake > 0 else None,
        "mean_expected_value": _mean(evs),
        "positive_expected_value_share": _mean([1.0 if value > 0.0 else 0.0 for value in evs]),
        "realized_profit_minus_expected_value_mean": _mean(pnl_minus_ev),
        "expected_value_samples": len(evs),
        "method": "reported settled P/L compared with ex-ante expected value",
    }


def data_integrity_report(trades: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in trades if isinstance(row, dict)]
    identifiers = [str(row.get("trade_id", "")) for row in rows if row.get("trade_id")]
    duplicate_count = len(identifiers) - len(set(identifiers))
    issues = []
    checked = 0
    for row in rows:
        profit = row.get("profit")
        stake = row.get("stake")
        ask = row.get("ask_price")
        payout = row.get("payout")
        probability = row.get("prediction_probability")
        expected = row.get("expected_value")
        if not _finite(profit) or not _finite(stake) or float(stake) <= 0.0:
            issues.append("invalid_profit_or_stake")
            continue
        if probability is not None and not ( _finite(probability) and 0.0 <= float(probability) <= 1.0):
            issues.append("invalid_probability")
            continue
        if ask is not None and (not _finite(ask) or float(ask) <= 0.0):
            issues.append("invalid_ask_price")
            continue
        if payout is not None and (not _finite(payout) or float(payout) <= 0.0):
            issues.append("invalid_gross_payout")
            continue
        if _finite(probability) and _finite(ask) and _finite(payout) and _finite(expected):
            checked += 1
            recomputed = float(probability) * float(payout) - float(ask)
            if abs(recomputed - float(expected)) > 0.01:
                issues.append("expected_value_mismatch")
    if duplicate_count:
        issues.append("duplicate_trade_identifiers")
    return {
        "status": "INTERNAL_CHECKS_PASSED_WITH_SOURCE_LIMIT" if not issues else "INCONSISTENCIES_FOUND",
        "trade_records": len(rows), "unique_trade_ids": len(set(identifiers)),
        "duplicate_trade_ids": duplicate_count, "ev_recalculations": checked,
        "issues": sorted(set(issues)),
        "deriv_reconciled": False,
        "source_limitation": "P/L recebido do cliente/worker; não foi reconsultado diretamente à Deriv pelo backend.",
    }


def build_intelligence_report(
    rows: list[dict[str, Any]], trades: list[dict[str, Any]] | None = None,
    *, current_probability: float | None = None, current_agents: list[dict[str, Any]] | None = None,
    current_decision: str = "WAIT", p_even: float | None = None,
) -> dict[str, Any]:
    trade_rows = trades or []
    calibration = calibration_report(rows)
    reference = expected_value_reference(
        rows, current_probability, predicted_decision=current_decision
    )
    contributions = contribution_report(rows)
    regime = regime_report(rows)
    uncertainty = uncertainty_report(current_agents or [], decision=current_decision, p_even=p_even)
    economics = economic_report(trade_rows)
    integrity = data_integrity_report(trade_rows)
    gate_ready = bool(reference.get("ready"))
    supervisor_status = (
        "EVIDENCE_READY_FOR_QUOTE_CHECK" if gate_ready else
        "OBSERVATION_ONLY"
    )
    return {
        "version": 1,
        "status": supervisor_status,
        "calibration": calibration,
        "contribution": contributions,
        "regime": regime,
        "uncertainty": uncertainty,
        "economics": economics,
        "data_integrity": integrity,
        "ev_reference": reference,
        "supervisor": {
            "status": supervisor_status,
            "ev_gate_can_be_evaluated": gate_ready,
            "new_modules_change_direction": False,
            "core_quorum_required": "4/6",
            "contribution_changes_weights": False,
            "regime_detector_blocks_entries": False,
            "uncertainty_agent_blocks_entries": False,
            "financial_source_independently_verified": False,
            "improvement_claim_allowed": False,
            "validation_policy": "A evolução só pode ser chamada de melhoria após teste cronológico independente e validação DEMO prospectiva.",
        },
    }
