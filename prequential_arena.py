"""Arena Prequential do Albert Einstein AI.

Camada observadora independente: congela previsoes antes do resultado,
resolve somente no tick imediatamente seguinte e nunca altera o sinal,
o quorum, os pesos dos agentes ou a autorizacao de operacao.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import deque
from copy import deepcopy
from typing import Any

RECENT_LIMIT = 250
ERROR_MEMORY_LIMIT = 100
RESOLVED_ID_LIMIT = 5000
CALIBRATION_BINS = 10
DEFAULT_EXPECTED_AGENTS = 18
DEFAULT_QUALIFICATION_SAMPLES = 250
_EPSILON = 1e-15


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _valid_probability(value: Any) -> bool:
    return _finite(value) and 0.0 <= float(value) <= 1.0


def _log_loss(probability: float, target: int) -> float:
    p = min(1.0 - _EPSILON, max(_EPSILON, float(probability)))
    return -math.log(p if target else 1.0 - p)


def _empty_bins() -> list[dict[str, float | int]]:
    return [{"n": 0, "probability_sum": 0.0, "outcome_sum": 0.0}
            for _ in range(CALIBRATION_BINS)]


def _newey_west_mean_interval(
    values: list[float], *, max_lag: int = 10
) -> dict[str, Any]:
    """Newey-West HAC interval for the mean of chronological paired losses."""
    clean = [float(value) for value in values if _finite(value)]
    n = len(clean)
    if n < 2:
        return {
            "samples": n,
            "mean": (clean[0] if n == 1 else None),
            "standard_error": None,
            "lower_95": None,
            "upper_95": None,
            "max_lag": 0,
            "method": "Newey-West HAC (Bartlett)",
        }
    mean = math.fsum(clean) / n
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
    long_run_variance = max(0.0, long_run_variance)
    degenerate_variance = long_run_variance <= _EPSILON
    standard_error = (
        None if degenerate_variance else math.sqrt(long_run_variance / n)
    )
    margin = 1.96 * standard_error if standard_error is not None else None
    return {
        "samples": n,
        "mean": mean,
        "standard_error": standard_error,
        "lower_95": mean - margin if margin is not None else None,
        "upper_95": mean + margin if margin is not None else None,
        "max_lag": lag_limit,
        "degenerate_variance": degenerate_variance,
        "method": "Newey-West HAC (Bartlett)",
    }


def _calibration_report(bins: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    total = 0
    ece_sum = 0.0
    for index, bucket in enumerate(bins):
        n = int(bucket.get("n", 0))
        if n <= 0:
            continue
        mean_probability = float(bucket.get("probability_sum", 0.0)) / n
        observed_frequency = float(bucket.get("outcome_sum", 0.0)) / n
        gap = abs(mean_probability - observed_frequency)
        total += n
        ece_sum += n * gap
        rows.append({
            "bin": index,
            "lower": index / CALIBRATION_BINS,
            "upper": (index + 1) / CALIBRATION_BINS,
            "samples": n,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "absolute_gap": gap,
        })
    return {
        "samples": total,
        "expected_calibration_error": ece_sum / total if total else None,
        "bins": rows,
    }


class PrequentialArena:
    """Avalia previsoes congeladas por agente, estritamente fora da amostra."""

    VERSION = 1

    def __init__(
        self,
        *,
        expected_agent_count: int = DEFAULT_EXPECTED_AGENTS,
        qualification_samples: int = DEFAULT_QUALIFICATION_SAMPLES,
    ) -> None:
        self.expected_agent_count = max(1, int(expected_agent_count))
        self.qualification_samples = max(1, int(qualification_samples))
        self.pending: dict[str, Any] | None = None
        self.last_forecast_seq = 0
        self.last_resolved_seq = 0
        self.sequence_epoch = 0
        self.total_staged = 0
        self.total_resolved = 0
        self.complete_coverage_forecasts = 0
        self.incomplete_coverage_forecasts = 0
        self.total_unpaired = 0
        self.invalid_forecasts = 0
        self.core_aggregation_stats: dict[str, Any] = {
            "n": 0,
            "median_correct": 0,
            "mean_correct": 0,
            "median_brier_sum": 0.0,
            "mean_brier_sum": 0.0,
            "median_wins": 0,
            "mean_wins": 0,
            "ties": 0,
        }
        self.core_aggregation_recent: deque[dict[str, Any]] = deque(maxlen=RECENT_LIMIT)
        self.agent_stats: dict[str, dict[str, Any]] = {}
        self.context_stats: dict[str, dict[str, Any]] = {}
        self.error_memory: deque[dict[str, Any]] = deque(maxlen=ERROR_MEMORY_LIMIT)
        self.resolved_ids: deque[str] = deque(maxlen=RESOLVED_ID_LIMIT)
        self.last_resolution: dict[str, Any] | None = None
        self.event_digest = "0" * 64

    @staticmethod
    def _clean_agent_rows(rows: Any) -> list[dict[str, Any]]:
        if not isinstance(rows, list):
            raise ValueError("agent_predictions precisa ser uma lista.")
        clean: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            agent_id = str(row.get("agent_id", "")).strip()[:120]
            group = str(row.get("group", "")).strip()[:40]
            probability = row.get("p_even")
            if not agent_id or group not in ("core", "direction", "counter"):
                continue
            if not _valid_probability(probability):
                continue
            if agent_id in seen:
                raise ValueError("A previsão contém agent_id duplicado.")
            seen.add(agent_id)
            window = row.get("window", 0)
            clean.append({
                "agent_id": agent_id,
                "group": group,
                "window": int(window) if isinstance(window, int) and not isinstance(window, bool) else 0,
                "p_even": float(probability),
                "vote": str(row.get("vote", "NEUTRAL"))[:12],
            })
        return clean

    def stage_forecast(self, forecast: dict[str, Any]) -> dict[str, Any]:
        """Congela uma única previsão antes de conhecer o resultado-alvo."""
        if not isinstance(forecast, dict):
            self.invalid_forecasts += 1
            return {"status": "REJECTED", "reason": "FORECAST_NOT_OBJECT"}
        forecast_id = str(forecast.get("forecast_id", "")).strip()[:120]
        seq = forecast.get("seq")
        if not forecast_id or not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
            self.invalid_forecasts += 1
            return {"status": "REJECTED", "reason": "INVALID_FORECAST_ID_OR_SEQUENCE"}
        if forecast_id in self.resolved_ids or (
            self.pending is not None and forecast_id == self.pending.get("forecast_id")
        ):
            return {"status": "DUPLICATE", "forecast_id": forecast_id}
        if seq <= self.last_forecast_seq:
            self.invalid_forecasts += 1
            return {"status": "REJECTED", "reason": "NON_MONOTONIC_FORECAST_SEQUENCE"}
        try:
            agent_rows = self._clean_agent_rows(forecast.get("agent_predictions", []))
        except (TypeError, ValueError, OverflowError):
            self.invalid_forecasts += 1
            return {"status": "REJECTED", "reason": "INVALID_AGENT_SNAPSHOT"}
        if not agent_rows:
            self.invalid_forecasts += 1
            return {"status": "REJECTED", "reason": "EMPTY_AGENT_SNAPSHOT"}
        if self.pending is not None:
            self.total_unpaired += 1
            self.pending = None
        self.pending = {
            "forecast_id": forecast_id,
            "seq": int(seq),
            "created_at": float(forecast.get("created_at", 0.0))
                if _finite(forecast.get("created_at")) else None,
            "context_key": str(forecast.get("context_key") or "unknown")[:300],
            "agents": deepcopy(agent_rows),
            "agent_count": len(agent_rows),
            "snapshot_hash": hashlib.sha256(json.dumps(
                agent_rows, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")).hexdigest(),
        }
        self.last_forecast_seq = int(seq)
        self.total_staged += 1
        return {
            "status": "STAGED",
            "forecast_id": forecast_id,
            "seq": int(seq),
            "agent_count": len(agent_rows),
            "expected_agent_count": self.expected_agent_count,
            "snapshot_hash": self.pending["snapshot_hash"],
        }

    def begin_sequence_epoch(self, reason: str = "SEQUENCE_RESYNC") -> dict[str, Any]:
        """Reinicia os números locais de tick sem apagar a evidência acumulada."""
        abandoned = self.discard_pending(reason)
        self.last_forecast_seq = 0
        self.last_resolved_seq = 0
        self.sequence_epoch += 1
        return {
            "sequence_epoch": self.sequence_epoch,
            "abandoned_forecast": abandoned,
            "total_resolved_preserved": self.total_resolved,
        }

    def discard_pending(self, reason: str = "DISCONTINUITY") -> dict[str, Any] | None:
        """Abandona previsão sem pontuá-la quando não há sucessor válido."""
        if self.pending is None:
            return None
        abandoned = {
            "forecast_id": self.pending["forecast_id"],
            "seq": self.pending["seq"],
            "reason": str(reason)[:80],
        }
        self.pending = None
        self.total_unpaired += 1
        self.last_resolution = {"status": "UNPAIRED", **abandoned}
        return abandoned

    def resolve(self, observed_seq: int, actual_digit: int) -> dict[str, Any] | None:
        """Pontua a previsão somente após o tick sucessor; repetição não duplica."""
        if not isinstance(observed_seq, int) or isinstance(observed_seq, bool):
            return None
        if not isinstance(actual_digit, int) or isinstance(actual_digit, bool) or not 0 <= actual_digit <= 9:
            return None
        pending = self.pending
        if pending is None:
            return None
        forecast_id = str(pending["forecast_id"])
        if forecast_id in self.resolved_ids:
            self.pending = None
            return {"status": "DUPLICATE", "forecast_id": forecast_id}
        expected_seq = int(pending["seq"]) + 1
        if observed_seq != expected_seq:
            skipped = self.discard_pending("NON_SUCCESSOR_TICK")
            return {"status": "UNPAIRED", **(skipped or {})}

        target = 1 if actual_digit % 2 == 0 else 0
        context_key = str(pending.get("context_key") or "unknown")
        scored: list[dict[str, Any]] = []

        # Comparação pareada: mediana do core (baseline atual) contra a média
        # aritmética (controle antigo), usando os mesmos 6 snapshots e o mesmo alvo.
        core_predictions = [
            float(item["p_even"]) for item in pending["agents"]
            if item.get("group") == "core" and _valid_probability(item.get("p_even"))
        ]
        if len(core_predictions) == 6:
            median_probability = float(statistics.median(core_predictions))
            mean_probability = math.fsum(core_predictions) / 6.0
            median_brier = (median_probability - target) ** 2
            mean_brier = (mean_probability - target) ** 2
            median_hit = int((median_probability >= 0.5) == bool(target))
            mean_hit = int((mean_probability >= 0.5) == bool(target))
            aggregate = self.core_aggregation_stats
            aggregate["n"] = int(aggregate.get("n", 0)) + 1
            aggregate["median_correct"] = int(aggregate.get("median_correct", 0)) + median_hit
            aggregate["mean_correct"] = int(aggregate.get("mean_correct", 0)) + mean_hit
            aggregate["median_brier_sum"] = float(aggregate.get("median_brier_sum", 0.0)) + median_brier
            aggregate["mean_brier_sum"] = float(aggregate.get("mean_brier_sum", 0.0)) + mean_brier
            if median_brier < mean_brier - 1e-15:
                aggregate["median_wins"] = int(aggregate.get("median_wins", 0)) + 1
            elif mean_brier < median_brier - 1e-15:
                aggregate["mean_wins"] = int(aggregate.get("mean_wins", 0)) + 1
            else:
                aggregate["ties"] = int(aggregate.get("ties", 0)) + 1
            self.core_aggregation_recent.append({
                "forecast_id": forecast_id,
                "seq": int(pending["seq"]),
                "median_p_even": median_probability,
                "mean_p_even": mean_probability,
                "median_brier": median_brier,
                "mean_brier": mean_brier,
                "median_hit": median_hit,
                "mean_hit": mean_hit,
            })
        for item in pending["agents"]:
            agent_id = str(item["agent_id"])
            group = str(item["group"])
            probability = float(item["p_even"])
            hit = int((probability >= 0.5) == bool(target))
            brier = (probability - target) ** 2
            loss = _log_loss(probability, target)
            bucket_index = min(CALIBRATION_BINS - 1, int(probability * CALIBRATION_BINS))
            stats = self.agent_stats.setdefault(agent_id, {
                "group": group,
                "window": int(item.get("window", 0)),
                "n": 0,
                "correct": 0,
                "brier_sum": 0.0,
                "log_loss_sum": 0.0,
                "recent": [],
                "calibration_bins": _empty_bins(),
            })
            stats["n"] = int(stats.get("n", 0)) + 1
            stats["correct"] = int(stats.get("correct", 0)) + hit
            stats["brier_sum"] = float(stats.get("brier_sum", 0.0)) + brier
            stats["log_loss_sum"] = float(stats.get("log_loss_sum", 0.0)) + loss
            recent = list(stats.get("recent", []))
            recent.append({"hit": hit, "brier": brier, "log_loss": loss, "p_even": probability})
            stats["recent"] = recent[-RECENT_LIMIT:]
            bins = stats.get("calibration_bins")
            if not isinstance(bins, list) or len(bins) != CALIBRATION_BINS:
                bins = _empty_bins()
                stats["calibration_bins"] = bins
            bins[bucket_index]["n"] = int(bins[bucket_index].get("n", 0)) + 1
            bins[bucket_index]["probability_sum"] = float(bins[bucket_index].get("probability_sum", 0.0)) + probability
            bins[bucket_index]["outcome_sum"] = float(bins[bucket_index].get("outcome_sum", 0.0)) + target

            context_id = f"{context_key}|{agent_id}"
            context = self.context_stats.setdefault(context_id, {
                "agent_id": agent_id, "group": group, "context_key": context_key,
                "n": 0, "correct": 0, "brier_sum": 0.0, "log_loss_sum": 0.0,
            })
            context["n"] = int(context.get("n", 0)) + 1
            context["correct"] = int(context.get("correct", 0)) + hit
            context["brier_sum"] = float(context.get("brier_sum", 0.0)) + brier
            context["log_loss_sum"] = float(context.get("log_loss_sum", 0.0)) + loss

            confidence = max(probability, 1.0 - probability)
            if not hit:
                self.error_memory.appendleft({
                    "forecast_id": forecast_id,
                    "seq": int(pending["seq"]),
                    "target_seq": int(observed_seq),
                    "agent_id": agent_id,
                    "group": group,
                    "context_key": context_key,
                    "p_even": probability,
                    "predicted_side": "EVEN" if probability >= 0.5 else "ODD",
                    "actual_side": "EVEN" if target else "ODD",
                    "confidence": confidence,
                    "brier": brier,
                    "high_confidence_error": confidence >= 0.80,
                })
            scored.append({
                "agent_id": agent_id,
                "group": group,
                "window": int(item.get("window", 0)),
                "hit": bool(hit),
                "brier": brier,
                "log_loss": loss,
                "p_even": probability,
            })

        resolution = {
            "status": "EVALUATED",
            "forecast_id": forecast_id,
            "seq": int(pending["seq"]),
            "target_seq": int(observed_seq),
            "actual_digit": int(actual_digit),
            "actual_parity": "EVEN" if target else "ODD",
            "agent_count": len(scored),
            "expected_agent_count": self.expected_agent_count,
            "coverage_complete": len(scored) == self.expected_agent_count,
            "agent_results": scored,
            "snapshot_hash": str(pending["snapshot_hash"]),
            "context_key": context_key,
        }
        self.total_resolved += 1
        if resolution["coverage_complete"]:
            self.complete_coverage_forecasts += 1
        else:
            self.incomplete_coverage_forecasts += 1
        self.last_resolved_seq = int(observed_seq)
        self.resolved_ids.append(forecast_id)
        self.pending = None
        digest_payload = {
            "forecast_id": forecast_id,
            "seq": int(resolution["seq"]),
            "target_seq": int(observed_seq),
            "actual_digit": int(actual_digit),
            "context_key": context_key,
            "snapshot_hash": str(resolution["snapshot_hash"]),
            "agent_results": scored,
        }
        encoded = json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.event_digest = hashlib.sha256((self.event_digest + encoded).encode("utf-8")).hexdigest()
        self.last_resolution = {
            "status": resolution["status"],
            "forecast_id": forecast_id,
            "seq": int(resolution["seq"]),
            "target_seq": int(observed_seq),
            "agent_count": len(scored),
            "coverage_complete": resolution["coverage_complete"],
            "snapshot_hash": resolution["snapshot_hash"],
        }
        return resolution

    def agent_report(self) -> list[dict[str, Any]]:
        rows = []
        for agent_id, stats in self.agent_stats.items():
            n = int(stats.get("n", 0))
            recent = stats.get("recent", []) if isinstance(stats.get("recent"), list) else []
            calibration = _calibration_report(
                stats.get("calibration_bins", _empty_bins())
                if isinstance(stats.get("calibration_bins"), list) else _empty_bins()
            )
            rows.append({
                "agent_id": agent_id,
                "group": str(stats.get("group", "unknown")),
                "window": int(stats.get("window", 0)),
                "samples": n,
                "recent_samples": len(recent),
                "accuracy": int(stats.get("correct", 0)) / n if n else None,
                "brier": float(stats.get("brier_sum", 0.0)) / n if n else None,
                "log_loss": float(stats.get("log_loss_sum", 0.0)) / n if n else None,
                "calibration": calibration,
                "evidence_status": (
                    "INDEPENDENTLY_EVALUATED" if n >= self.qualification_samples
                    else "INSUFFICIENT_EVIDENCE"
                ),
                "influence": "NOT_GRANTED",
            })
        return sorted(rows, key=lambda row: (row["group"], row["window"], row["agent_id"]))

    def context_report(self) -> list[dict[str, Any]]:
        rows = []
        for item in self.context_stats.values():
            n = int(item.get("n", 0))
            rows.append({
                "agent_id": str(item.get("agent_id", "")),
                "group": str(item.get("group", "unknown")),
                "context_key": str(item.get("context_key", "unknown")),
                "samples": n,
                "accuracy": int(item.get("correct", 0)) / n if n else None,
                "brier": float(item.get("brier_sum", 0.0)) / n if n else None,
                "log_loss": float(item.get("log_loss_sum", 0.0)) / n if n else None,
                "evidence_status": (
                    "INDEPENDENTLY_EVALUATED" if n >= self.qualification_samples
                    else "INSUFFICIENT_EVIDENCE"
                ),
            })
        return sorted(rows, key=lambda row: (row["context_key"], row["agent_id"]))

    def core_aggregation_report(self) -> dict[str, Any]:
        stats = self.core_aggregation_stats
        n = int(stats.get("n", 0))
        recent = list(self.core_aggregation_recent)
        recent_n = len(recent)
        # O intervalo usa as últimas 250 diferenças pareadas em ordem temporal.
        # O histórico completo pode ser reconstituído no endpoint de replay.
        recent_hac = _newey_west_mean_interval(
            [
                float(row["mean_brier"]) - float(row["median_brier"])
                for row in self.core_aggregation_recent
                if _finite(row.get("mean_brier")) and _finite(row.get("median_brier"))
            ],
            max_lag=10,
        )
        recent_median_brier = (
            math.fsum(float(row["median_brier"]) for row in recent) / recent_n
            if recent_n else None
        )
        recent_mean_brier = (
            math.fsum(float(row["mean_brier"]) for row in recent) / recent_n
            if recent_n else None
        )
        return {
            "samples": n,
            "required_for_evidence_label": self.qualification_samples,
            "status": "PAIRED_MONITORING" if n else "WARMUP",
            "evidence_status": (
                "MINIMUM_SAMPLES_REACHED" if recent_n >= self.qualification_samples
                else "INSUFFICIENT_EVIDENCE"
            ),
            "baseline_aggregation": "median_of_six_core_agents",
            "control_aggregation": "arithmetic_mean_of_six_core_agents",
            "median_accuracy": int(stats.get("median_correct", 0)) / n if n else None,
            "mean_accuracy": int(stats.get("mean_correct", 0)) / n if n else None,
            "median_brier": float(stats.get("median_brier_sum", 0.0)) / n if n else None,
            "mean_brier": float(stats.get("mean_brier_sum", 0.0)) / n if n else None,
            "mean_brier_minus_median_brier": (
                (float(stats.get("mean_brier_sum", 0.0)) - float(stats.get("median_brier_sum", 0.0))) / n
                if n else None
            ),
            "paired_hac_95_recent": recent_hac,
            "paired_hac_scope": "latest_250_paired_ticks",
            "paired_evidence_status": (
                "MEDIAN_LOWER_BRIER_SUPPORTED"
                if recent_n >= self.qualification_samples and recent_hac.get("lower_95") is not None and recent_hac["lower_95"] > 0.0
                else "MEAN_LOWER_BRIER_SUPPORTED"
                if recent_n >= self.qualification_samples and recent_hac.get("upper_95") is not None and recent_hac["upper_95"] < 0.0
                else "NO_CLEAR_DIFFERENCE"
                if recent_n >= self.qualification_samples
                else "INSUFFICIENT_EVIDENCE"
            ),
            "median_wins": int(stats.get("median_wins", 0)),
            "mean_wins": int(stats.get("mean_wins", 0)),
            "ties": int(stats.get("ties", 0)),
            "recent_samples": recent_n,
            "recent_median_brier": recent_median_brier,
            "recent_mean_brier": recent_mean_brier,
            "recent_mean_brier_minus_median_brier": (
                recent_mean_brier - recent_median_brier
                if recent_n else None
            ),
            "comparison": "PAIRED_ON_IDENTICAL_TICKS",
            "decision_effect": "DIAGNOSTIC_ONLY",
            "influence_enabled": False,
            "note": (
                "A comparação usa os mesmos 6 snapshots e o mesmo resultado futuro; "
                "é diagnóstica e não concede autoridade nem prova vantagem futura."
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        agent_rows = self.agent_report()
        complete_rows = [row for row in agent_rows if row["evidence_status"] == "INDEPENDENTLY_EVALUATED"]
        return {
            "version": self.VERSION,
            "name": "Arena Prequential",
            "status": "MONITORING" if self.total_resolved else "WARMUP",
            "sequence_epoch": self.sequence_epoch,
            "total_staged": self.total_staged,
            "total_resolved": self.total_resolved,
            "complete_coverage_forecasts": self.complete_coverage_forecasts,
            "incomplete_coverage_forecasts": self.incomplete_coverage_forecasts,
            "total_unpaired": self.total_unpaired,
            "invalid_forecasts": self.invalid_forecasts,
            "pending_forecast": (
                {
                    "forecast_id": self.pending["forecast_id"],
                    "seq": self.pending["seq"],
                    "agent_count": self.pending["agent_count"],
                    "snapshot_hash": self.pending["snapshot_hash"],
                } if self.pending else None
            ),
            "expected_agent_count": self.expected_agent_count,
            "qualification_samples": self.qualification_samples,
            "evaluated_agent_count": len(agent_rows),
            "qualified_agent_count": len(complete_rows),
            "agents": agent_rows,
            "contexts": self.context_report()[-100:],
            "core_aggregation_comparison": self.core_aggregation_report(),
            "error_memory": list(self.error_memory)[:25],
            "last_resolution": self.last_resolution,
            "event_digest": self.event_digest,
            "evaluation_method": "strict_next_tick_prequential",
            "evidence_source": "immutable_agent_forecast_snapshots",
            "decision_effect": "DIAGNOSTIC_ONLY",
            "influence_enabled": False,
            "note": (
                "A Arena mede os agentes; nao concede peso, nao altera a previsao, "
                "nao modifica o quorum 4/6 e nao autoriza nem bloqueia compras."
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "expected_agent_count": self.expected_agent_count,
            "qualification_samples": self.qualification_samples,
            "pending": deepcopy(self.pending),
            "last_forecast_seq": self.last_forecast_seq,
            "last_resolved_seq": self.last_resolved_seq,
            "sequence_epoch": self.sequence_epoch,
            "total_staged": self.total_staged,
            "total_resolved": self.total_resolved,
            "complete_coverage_forecasts": self.complete_coverage_forecasts,
            "incomplete_coverage_forecasts": self.incomplete_coverage_forecasts,
            "total_unpaired": self.total_unpaired,
            "invalid_forecasts": self.invalid_forecasts,
            "core_aggregation_stats": deepcopy(self.core_aggregation_stats),
            "core_aggregation_recent": list(self.core_aggregation_recent),
            "agent_stats": deepcopy(self.agent_stats),
            "context_stats": deepcopy(self.context_stats),
            "error_memory": list(self.error_memory),
            "resolved_ids": list(self.resolved_ids),
            "last_resolution": deepcopy(self.last_resolution),
            "event_digest": self.event_digest,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict) or int(data.get("version", 0)) != self.VERSION:
            return
        self.expected_agent_count = max(1, int(data.get("expected_agent_count", self.expected_agent_count)))
        self.qualification_samples = max(1, int(data.get("qualification_samples", self.qualification_samples)))
        pending = data.get("pending")
        if isinstance(pending, dict):
            try:
                rows = self._clean_agent_rows(pending.get("agents", []))
                seq = int(pending.get("seq", 0))
                forecast_id = str(pending.get("forecast_id", "")).strip()
                if seq > 0 and forecast_id:
                    self.pending = {
                        "forecast_id": forecast_id[:120],
                        "seq": seq,
                        "created_at": pending.get("created_at"),
                        "context_key": str(pending.get("context_key") or "unknown")[:300],
                        "agents": rows,
                        "agent_count": len(rows),
                        "snapshot_hash": str(pending.get("snapshot_hash", ""))[:64],
                    }
            except (TypeError, ValueError, OverflowError):
                self.pending = None
        for key in ("last_forecast_seq", "last_resolved_seq", "sequence_epoch", "total_staged", "total_resolved", "complete_coverage_forecasts", "incomplete_coverage_forecasts", "total_unpaired", "invalid_forecasts"):
            try:
                setattr(self, key, max(0, int(data.get(key, 0))))
            except (TypeError, ValueError, OverflowError):
                setattr(self, key, 0)
        saved_aggregate = data.get("core_aggregation_stats")
        if isinstance(saved_aggregate, dict):
            n = max(0, int(saved_aggregate.get("n", 0) or 0))
            median_correct = max(0, int(saved_aggregate.get("median_correct", 0) or 0))
            mean_correct = max(0, int(saved_aggregate.get("mean_correct", 0) or 0))
            median_brier_sum = float(saved_aggregate.get("median_brier_sum", 0.0) or 0.0)
            mean_brier_sum = float(saved_aggregate.get("mean_brier_sum", 0.0) or 0.0)
            median_wins = max(0, int(saved_aggregate.get("median_wins", 0) or 0))
            mean_wins = max(0, int(saved_aggregate.get("mean_wins", 0) or 0))
            ties = max(0, int(saved_aggregate.get("ties", 0) or 0))
            if (
                median_correct <= n and mean_correct <= n
                and _finite(median_brier_sum) and 0 <= median_brier_sum <= n
                and _finite(mean_brier_sum) and 0 <= mean_brier_sum <= n
                and median_wins + mean_wins + ties <= n
            ):
                self.core_aggregation_stats = {
                    "n": n,
                    "median_correct": median_correct,
                    "mean_correct": mean_correct,
                    "median_brier_sum": median_brier_sum,
                    "mean_brier_sum": mean_brier_sum,
                    "median_wins": median_wins,
                    "mean_wins": mean_wins,
                    "ties": ties,
                }
        aggregate_recent = data.get("core_aggregation_recent", [])
        if isinstance(aggregate_recent, list):
            clean_aggregate_recent = []
            for row in aggregate_recent[-RECENT_LIMIT:]:
                if not isinstance(row, dict):
                    continue
                try:
                    median_p = float(row["median_p_even"])
                    mean_p = float(row["mean_p_even"])
                    median_brier = float(row["median_brier"])
                    mean_brier = float(row["mean_brier"])
                    median_hit = int(row["median_hit"])
                    mean_hit = int(row["mean_hit"])
                    if (
                        _valid_probability(median_p) and _valid_probability(mean_p)
                        and _finite(median_brier) and 0 <= median_brier <= 1
                        and _finite(mean_brier) and 0 <= mean_brier <= 1
                        and median_hit in (0, 1) and mean_hit in (0, 1)
                    ):
                        clean_aggregate_recent.append({
                            "forecast_id": str(row.get("forecast_id", ""))[:120],
                            "seq": max(0, int(row.get("seq", 0) or 0)),
                            "median_p_even": median_p,
                            "mean_p_even": mean_p,
                            "median_brier": median_brier,
                            "mean_brier": mean_brier,
                            "median_hit": median_hit,
                            "mean_hit": mean_hit,
                        })
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            self.core_aggregation_recent.extend(clean_aggregate_recent)
        saved_agents = data.get("agent_stats")
        if isinstance(saved_agents, dict):
            for agent_id, raw in list(saved_agents.items())[:self.expected_agent_count * 4]:
                if not isinstance(raw, dict):
                    continue
                n = max(0, int(raw.get("n", 0) or 0))
                correct = max(0, int(raw.get("correct", 0) or 0))
                brier_sum = float(raw.get("brier_sum", 0.0) or 0.0)
                log_loss_sum = float(raw.get("log_loss_sum", 0.0) or 0.0)
                if correct > n or not _finite(brier_sum) or not 0 <= brier_sum <= n or not _finite(log_loss_sum) or log_loss_sum < 0:
                    continue
                bins = raw.get("calibration_bins", _empty_bins())
                if not isinstance(bins, list) or len(bins) != CALIBRATION_BINS:
                    bins = _empty_bins()
                clean_bins = _empty_bins()
                for index, bucket in enumerate(bins):
                    if not isinstance(bucket, dict):
                        continue
                    bn = max(0, int(bucket.get("n", 0) or 0))
                    ps = float(bucket.get("probability_sum", 0.0) or 0.0)
                    osum = float(bucket.get("outcome_sum", 0.0) or 0.0)
                    if _finite(ps) and _finite(osum) and 0 <= ps <= bn and 0 <= osum <= bn:
                        clean_bins[index] = {"n": bn, "probability_sum": ps, "outcome_sum": osum}
                recent = raw.get("recent", [])
                clean_recent = [
                    {
                        "hit": int(row["hit"]),
                        "brier": float(row["brier"]),
                        "log_loss": float(row["log_loss"]),
                        "p_even": float(row["p_even"]),
                    }
                    for row in recent[-RECENT_LIMIT:]
                    if isinstance(row, dict) and row.get("hit") in (0, 1)
                    and _finite(row.get("brier")) and 0 <= float(row["brier"]) <= 1
                    and _finite(row.get("log_loss")) and float(row["log_loss"]) >= 0
                    and _valid_probability(row.get("p_even"))
                ] if isinstance(recent, list) else []
                self.agent_stats[str(agent_id)[:120]] = {
                    "group": str(raw.get("group", "unknown"))[:40],
                    "window": max(0, int(raw.get("window", 0) or 0)),
                    "n": n,
                    "correct": correct,
                    "brier_sum": brier_sum,
                    "log_loss_sum": log_loss_sum,
                    "recent": clean_recent,
                    "calibration_bins": clean_bins,
                }
        saved_contexts = data.get("context_stats")
        if isinstance(saved_contexts, dict):
            for key, raw in list(saved_contexts.items())[-12000:]:
                if not isinstance(raw, dict):
                    continue
                n = max(0, int(raw.get("n", 0) or 0))
                correct = max(0, int(raw.get("correct", 0) or 0))
                brier_sum = float(raw.get("brier_sum", 0.0) or 0.0)
                log_loss_sum = float(raw.get("log_loss_sum", 0.0) or 0.0)
                if correct <= n and _finite(brier_sum) and 0 <= brier_sum <= n and _finite(log_loss_sum) and log_loss_sum >= 0:
                    self.context_stats[str(key)[:400]] = {
                        "agent_id": str(raw.get("agent_id", ""))[:120],
                        "group": str(raw.get("group", "unknown"))[:40],
                        "context_key": str(raw.get("context_key", "unknown"))[:300],
                        "n": n, "correct": correct,
                        "brier_sum": brier_sum, "log_loss_sum": log_loss_sum,
                    }
        errors = data.get("error_memory", [])
        if isinstance(errors, list):
            clean_errors = deepcopy(
                [row for row in errors[-ERROR_MEMORY_LIMIT:] if isinstance(row, dict)]
            )
            # to_dict() exporta do mais novo para o mais antigo; restaura a mesma ordem.
            self.error_memory.extendleft(reversed(clean_errors))
        ids = data.get("resolved_ids", [])
        if isinstance(ids, list):
            self.resolved_ids.extend(str(value)[:120] for value in ids[-RESOLVED_ID_LIMIT:])
        self.last_resolution = deepcopy(data.get("last_resolution")) if isinstance(data.get("last_resolution"), dict) else None
        digest = data.get("event_digest")
        self.event_digest = digest if isinstance(digest, str) and len(digest) == 64 else "0" * 64

    @classmethod
    def replay(
        cls,
        records: list[dict[str, Any]],
        *,
        expected_agent_count: int = DEFAULT_EXPECTED_AGENTS,
        qualification_samples: int = DEFAULT_QUALIFICATION_SAMPLES,
    ) -> dict[str, Any]:
        """Reexecuta eventos históricos em ordem, sem entregar o alvo ao stage."""
        arena = cls(
            expected_agent_count=expected_agent_count,
            qualification_samples=qualification_samples,
        )
        last_seq = 0
        for row in records:
            if not isinstance(row, dict):
                continue
            seq = row.get("seq")
            if not isinstance(seq, int) or isinstance(seq, bool) or seq <= last_seq:
                raise ValueError("Replay exige sequências de previsão estritamente crescentes.")
            last_seq = seq
            forecast = {
                "forecast_id": row.get("forecast_id") or f"replay-{seq}",
                "seq": seq,
                "created_at": row.get("created_at"),
                "context_key": row.get("context_key", "unknown"),
                "agent_predictions": row.get("agent_predictions", []),
            }
            staged = arena.stage_forecast(forecast)
            if staged.get("status") != "STAGED":
                continue
            actual_digit = row.get("actual_digit")
            target_seq = row.get("target_seq", seq + 1)
            if not isinstance(target_seq, int) or isinstance(target_seq, bool):
                arena.discard_pending("INVALID_REPLAY_TARGET_SEQUENCE")
                continue
            arena.resolve(target_seq, actual_digit)
        return arena.snapshot()


__all__ = ["PrequentialArena"]
