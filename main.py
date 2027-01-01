"""Albert Einstein AI - Deriv Even/Odd: seis MLPs principais, doze agentes sombra,
Conselho Einstein e Máquina do Tempo.

Compatibilidade:
- Mantem os endpoints /api/accounts e /api/otp usados pelo painel atual.
- Serve a interface em /static/index.html.
- Disponibiliza a API neural em /api/neural/seed, /tick, /state, /settings, /forecasts e /reset.
- O motor estatistico/neural e executado no servidor, sem negociar por conta propria.
- As operacoes continuam sendo iniciadas pelo painel e devem permanecer em DEMO.

IMPORTANTE:
O painel precisa enviar o historico e cada tick para /api/neural/* para utilizar
as seis redes. Apenas substituir este main.py nao liga automaticamente o fluxo
WebSocket do navegador ao motor neural; use a versao de index.html integrada.

Persistencia:
- Pesos, metricas e historico recente sao salvos em JSON local.
- Em hospedagem com sistema de arquivos efemero, uma nova instancia/deploy pode
  apagar esse arquivo. Para persistencia duravel, configure um Render Disk ou DB.
- Nenhum PAT, senha ou OTP e persistido neste arquivo.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import ipaddress
import hmac
import json
import secrets
import math
import os
import random
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from cryptography.fernet import Fernet, InvalidToken

from einstein_auditor import ProfessorEinstein
from prequential_arena import PrequentialArena
from digit_analyst import DigitStatisticalAnalyst, DigitStatistician
from regime_intelligence import RegimeIntelligence
from einstein_intelligence import (
    build_intelligence_report,
    expected_value_gate,
    expected_value_reference,
    uncertainty_report,
)


# =============================================================================
# Configuracao geral
# =============================================================================

API_BASE = "https://api.derivws.com"
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

WINDOWS: tuple[int, ...] = (10, 25, 50, 75, 100, 1000)
SYMBOLS = {"R_10", "R_25", "R_50", "R_75", "R_100"}
FEATURE_COUNT = 19
HIDDEN_UNITS = 8
MIN_EVALUATIONS = 250  # referencia para relatorios estatisticos
MAJORITY_VOTES_REQUIRED = 4
DECISION_POLICY_VERSION = 6
TRADE_POLICY_VERSION = 9
ENSEMBLE_POLICY_VERSION = 2
ROLLING_SIZE = 250
# Evidência prequential recente para diagnósticos; o arquivo completo permanece intacto.
EV_EVIDENCE_LIMIT = 5_000
EV_REFERENCE_NEIGHBORS = 5_000
EV_REFERENCE_MINIMUM_SAMPLES = 100
EV_REFERENCE_REFRESH_EVERY = 5
# Relatórios caros de ablação/regime/economia são diagnósticos, não precisam
# ser recalculados em todos os ticks. O limite inferior do EV é atualizado a cada tick.
INTELLIGENCE_DIAGNOSTICS_REFRESH_EVERY = 10
MIN_CORRELATION_SAMPLES = 100
CORRELATION_REFRESH_EVERY = 10
ARCHITECTURE_VERSION = 3
MAX_CLIENTS = 64
MAX_TICKS_PER_SEED = 1000
MAX_TICK_BATCH = 30
MIN_HISTORY_CONTEXT = 25
COUNCIL_FEATURE_COUNT = len(WINDOWS) + 2
TIME_MACHINE_MIN_TRAIN_FEEDBACK = 100
TIME_MACHINE_REPLAY_TICKS = 600

# Cada janela recebe escalas internas e hiperparametros próprios. As entradas
# usam 19 dimensoes, com mascaras de caracteristicas especificas por janela.
# horizontes usados para construir as características são diferentes.
WINDOW_PROFILES: dict[int, dict[str, Any]] = {
    10: {"scales": (2, 5, 10), "features": (0, 1, 4, 7, 8, 9, 10, 13, 18), "name": "microestrutura e transições imediatas", "lr": 0.0090, "l2": 0.0008, "momentum": 0.76},
    25: {"scales": (3, 10, 25), "features": (0, 1, 2, 4, 5, 7, 8, 9, 10, 12, 18), "name": "transições e sequências curtas", "lr": 0.0095, "l2": 0.0007, "momentum": 0.79},
    50: {"scales": (5, 20, 50), "features": (0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 16, 17), "name": "estrutura intermediária e distribuição", "lr": 0.0100, "l2": 0.0006, "momentum": 0.82},
    75: {"scales": (5, 25, 75), "features": (0, 2, 3, 5, 6, 10, 11, 12, 13, 16, 18), "name": "mudança de regime e dispersão", "lr": 0.0085, "l2": 0.0007, "momentum": 0.84},
    100: {"scales": (10, 40, 100), "features": (0, 2, 3, 5, 6, 11, 12, 13, 14, 15, 16, 17, 18), "name": "estabilidade e distribuição ampla", "lr": 0.0080, "l2": 0.0008, "momentum": 0.86},
    1000: {"scales": (25, 100, 1000), "features": (0, 3, 6, 11, 12, 13, 14, 15, 16, 17, 18), "name": "contexto histórico e regime longo", "lr": 0.0060, "l2": 0.0010, "momentum": 0.88},
}

APP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
ACCOUNT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
HTTP_TIMEOUT = httpx.Timeout(20.0, connect=8.0)

STATE_FILE = Path(
    os.getenv("NEURAL_STATE_PATH", "/var/data/deriv_evenodd_neural_state.json")
)
FALLBACK_STATE_FILE = Path("/tmp/deriv_evenodd_neural_state.json")
PREDICTION_DB_FILE = Path(
    os.getenv("NEURAL_DB_PATH", "/var/data/deriv_evenodd_predictions.sqlite3")
)
FALLBACK_PREDICTION_DB_FILE = Path("/tmp/deriv_evenodd_predictions.sqlite3")
MAX_FORECAST_PAGE = 100
ARENA_REPLAY_MAX_ROWS = 20_000

if not STATIC_DIR.is_dir():
    raise RuntimeError(
        f"Pasta obrigatoria nao encontrada: {STATIC_DIR}. "
        "Coloque index.html dentro de static/."
    )

app = FastAPI(
    title="Albert Einstein AI - Deriv Even/Odd",
    version="5.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# Eventos de compra e diagnóstico por tick ficam no mesmo diário sequenciado.
# Os resultados liquidados continuam sendo consultados separadamente.
RUNNER_PURCHASE_EVENT_TYPES = {
    "TICK_AUDIT",
    "TICK_GAP",
    "CONTRACT_STREAM_ATTACHED",
    "CONTRACT_STREAM_ERROR",
    "CONTRACT_TRACKING_RETRY",
    "ENTRY_SKIPPED",
    "PROPOSAL_SUBMITTED",
    "PROPOSAL_DELAYED",
    "PROPOSAL_REJECTED",
    "PROPOSAL_UNCONFIRMED",
    "ENTRY_REJECTED",
    "ENTRY_UNCONFIRMED",
    "TRADE_OPENED",
}
RUNNER_RESULT_EVENT_TYPES = {"TRADE_SETTLED"}
_runner_stream_lock = threading.Lock()
_runner_stream_clients: dict[str, set[asyncio.Queue]] = {}
_runner_stream_loop: asyncio.AbstractEventLoop | None = None


def _broadcast_runner_stream(runner_id: str, message: dict[str, Any]) -> None:
    """Publica um evento compacto no WebSocket do painel, sem bloquear o motor neural."""
    loop = _runner_stream_loop
    if loop is None or not loop.is_running():
        return

    def deliver() -> None:
        with _runner_stream_lock:
            queues = list(_runner_stream_clients.get(str(runner_id), set()))
        for queue in queues:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                pass

    try:
        loop.call_soon_threadsafe(deliver)
    except RuntimeError:
        pass


def _runner_live_message(
    runner_id: str,
    symbol: str,
    response: dict[str, Any] | None,
    timing: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(response, dict):
        return None
    ensemble = response.get("ensemble") if isinstance(response.get("ensemble"), dict) else {}
    professor = ensemble.get("professor") if isinstance(ensemble.get("professor"), dict) else {}
    forecast = response.get("new_forecast") if isinstance(response.get("new_forecast"), dict) else {}
    return {
        "type": "prediction",
        "runner_id": str(runner_id),
        "symbol": str(symbol),
        "seq": int(response.get("seq", 0) or 0),
        "digit": response.get("digit"),
        "decision": str(ensemble.get("decision", "WAIT")),
        "p_even": ensemble.get("p_even"),
        "p_odd": ensemble.get("p_odd"),
        "votes_even": int(ensemble.get("votes_even", 0) or 0),
        "votes_odd": int(ensemble.get("votes_odd", 0) or 0),
        "votes_neutral": int(ensemble.get("votes_neutral", 0) or 0),
        "decision_probability": ensemble.get("decision_probability"),
        "forecast_id": forecast.get("forecast_id"),
        "context_key": professor.get("context_key"),
        "forecast_count": int(response.get("forecast_count", 0) or 0),
        "timing": timing or {},
    }


# =============================================================================
# Modelos de validacao de entrada
# =============================================================================

class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    token: str = Field(min_length=10, max_length=4096)
    app_id: str = Field(min_length=1, max_length=128)

    @field_validator("token")
    @classmethod
    def validate_token(cls, value: str) -> str:
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("O token PAT nao pode estar vazio nem conter espacos.")
        return value

    @field_validator("app_id")
    @classmethod
    def validate_app_id(cls, value: str) -> str:
        if not APP_ID_PATTERN.fullmatch(value):
            raise ValueError("Formato de App ID invalido. Use o ID da aplicacao Deriv, sem espacos.")
        return value


class OTPRequest(Credentials):
    account_id: str = Field(min_length=4, max_length=64)

    @field_validator("account_id")
    @classmethod
    def validate_account_id(cls, value: str) -> str:
        if not ACCOUNT_ID_PATTERN.fullmatch(value):
            raise ValueError("Formato do identificador da conta invalido.")
        return value


class NeuralBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    client_id: str = Field(min_length=8, max_length=80)
    symbol: str = Field(min_length=2, max_length=16)

    @field_validator("client_id")
    @classmethod
    def validate_client_id(cls, value: str) -> str:
        if not CLIENT_ID_PATTERN.fullmatch(value):
            raise ValueError("Identificador de sessao invalido.")
        return value

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        if value not in SYMBOLS:
            raise ValueError("Ativo nao permitido neste projeto.")
        return value


class NeuralSeedRequest(NeuralBase):
    digits: list[StrictInt] = Field(min_length=1, max_length=MAX_TICKS_PER_SEED)

    @field_validator("digits")
    @classmethod
    def validate_digits(cls, values: list[int]) -> list[int]:
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 9 for v in values):
            raise ValueError("O historico deve conter somente digitos inteiros de 0 a 9.")
        return values


class NeuralTickRequest(NeuralBase):
    seq: int = Field(strict=True, ge=1, le=2**63 - 1)
    digit: int = Field(strict=True, ge=0, le=9)
    # Present only for ticks forwarded by the authenticated cloud worker.
    runner_id: str | None = Field(default=None, min_length=32, max_length=64)
    deriv_epoch: int | None = Field(default=None, ge=0, le=2**63 - 1)
    deriv_tick_id: str | None = Field(default=None, max_length=128)
    deriv_tick_source: str | None = Field(default=None, max_length=40)
    worker_received_at: float | None = Field(default=None, ge=0)
    worker_tick_interval_ms: float | None = Field(default=None, ge=0)
    # Used by the local browser/Termux path; derived from consecutive Deriv tick epochs.
    # Negative values are allowed through validation so they fail closed as invalid cadence.
    deriv_tick_interval_ms: float | None = None
    # Browser clock diagnostics sampled against the official Deriv time endpoint.
    tick_received_at: float | None = Field(default=None, ge=0)
    tick_received_monotonic_ms: float | None = Field(default=None, ge=0)
    tick_received_monotonic_source: str | None = Field(default=None, max_length=40)
    deriv_server_time: int | None = Field(default=None, ge=0)
    deriv_server_time_at_tick: float | None = Field(default=None, ge=0)
    tick_age_ms: float | None = None
    local_clock_offset_ms: float | None = None
    clock_sync_rtt_ms: float | None = Field(default=None, ge=0)
    # O endpoint time tem precisão de segundos; a incerteza documenta a quantização
    # e a latência da amostra, sem substituir o epoch oficial de cada tick.
    clock_sync_uncertainty_ms: float | None = Field(default=None, ge=0)
    neural_queue_delay_ms: float | None = Field(default=None, ge=0)
    worker_queue_wait_ms: float | None = Field(default=None, ge=0)
    worker_arrival_interval_ms: float | None = Field(default=None, ge=0)
    worker_websocket_dispatch_wait_ms: float | None = Field(default=None, ge=0)
    worker_processor_queue_wait_ms: float | None = Field(default=None, ge=0)
    worker_queue_depth_at_enqueue: int | None = Field(default=None, ge=0)

    @field_validator("digit")
    @classmethod
    def validate_digit(cls, value: int) -> int:
        if isinstance(value, bool):
            raise ValueError("Digito invalido.")
        return value


class NeuralTickBatchRequest(NeuralBase):
    seq_start: int = Field(strict=True, ge=1, le=2**63 - MAX_TICK_BATCH)
    digits: list[StrictInt] = Field(min_length=1, max_length=MAX_TICK_BATCH)

    @field_validator("digits")
    @classmethod
    def validate_digits(cls, values: list[int]) -> list[int]:
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 9 for v in values):
            raise ValueError("O lote deve conter somente dígitos inteiros de 0 a 9.")
        return values


class NeuralStateRequest(NeuralBase):
    pass


class NeuralResetRequest(NeuralBase):
    reset_weights: bool = False


class NeuralSettingsRequest(NeuralBase):
    require_brier_improvement: bool = False


class NeuralForecastRequest(NeuralBase):
    limit: int = Field(default=25, ge=1, le=MAX_FORECAST_PAGE)



class RunnerStartRequest(Credentials):
    account_id: str = Field(min_length=4, max_length=64)
    client_id: str = Field(min_length=8, max_length=80)
    symbol: str = Field(min_length=2, max_length=16)
    stake: float = Field(default=0.35, ge=0.35, le=100000)
    max_loss: float = Field(default=35.0, ge=0.35, le=1000000)
    martingale_multiplier: float = Field(default=2.20, ge=1.01, le=10.0)
    max_martingale_levels: int | None = Field(default=5, ge=0, le=5)
    require_brier_improvement: bool = False

    @field_validator("account_id")
    @classmethod
    def validate_runner_account_id(cls, value: str) -> str:
        if not ACCOUNT_ID_PATTERN.fullmatch(value):
            raise ValueError("Formato do identificador da conta invalido.")
        return value

    @field_validator("client_id")
    @classmethod
    def validate_runner_client_id(cls, value: str) -> str:
        if not CLIENT_ID_PATTERN.fullmatch(value):
            raise ValueError("Identificador de sessao invalido.")
        return value

    @field_validator("symbol")
    @classmethod
    def validate_runner_symbol(cls, value: str) -> str:
        if value not in SYMBOLS:
            raise ValueError("Ativo nao permitido neste projeto.")
        return value


class RunnerControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    runner_id: str = Field(min_length=32, max_length=64)
    control_token: str = Field(min_length=32, max_length=160)
    action: str

    @field_validator("action")
    @classmethod
    def validate_runner_action(cls, value: str) -> str:
        if value not in {"start", "pause", "disconnect"}:
            raise ValueError("Acao de controle invalida.")
        return value


class RunnerStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    runner_id: str = Field(min_length=32, max_length=64)
    control_token: str = Field(min_length=32, max_length=160)
    since_event_seq: int = Field(default=0, ge=0)
    include_neural: bool = Field(default=False)


class RunnerWorkerLeaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    worker_id: str = Field(min_length=1, max_length=128)
    runner_id: str | None = Field(default=None, min_length=32, max_length=64)


class RunnerWorkerUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    runner_id: str = Field(min_length=32, max_length=64)
    worker_id: str = Field(min_length=1, max_length=128)
    status: str = Field(min_length=2, max_length=32)
    desired_state: str | None = Field(default=None, max_length=16)
    state: dict[str, Any] | None = None
    last_error: str | None = Field(default=None, max_length=240)
    last_tick_at: float | None = None
    balance: float | None = None
    currency: str | None = Field(default=None, max_length=8)
    active_contract: str | None = Field(default=None, max_length=80)

    @field_validator("status")
    @classmethod
    def validate_runner_status(cls, value: str) -> str:
        allowed = {
            "CONNECTING", "RUNNING", "PAUSED", "RECONNECTING", "NEEDS_AUTH",
            "BUYING", "CONTRACT_OPEN", "MANUAL_REVIEW", "SETTLEMENT_REVIEW", "STOPPED",
        }
        if value not in allowed:
            raise ValueError("Estado do worker invalido.")
        return value

    @field_validator("desired_state")
    @classmethod
    def validate_runner_desired_state(cls, value: str | None) -> str | None:
        if value is not None and value not in {"RUNNING", "PAUSED", "DISCONNECT", "STOPPED"}:
            raise ValueError("Estado de controle invalido.")
        return value


class TradeOutcomeRequest(NeuralBase):
    contract_id: str = Field(min_length=1, max_length=80)
    forecast_id: str | None = Field(default=None, max_length=80)
    direction: str
    stake: float = Field(gt=0, le=100000)
    profit: float = Field(ge=-100000, le=100000)
    context_key: str | None = Field(default=None, max_length=300)
    prediction_probability: float | None = Field(default=None, ge=0, le=1)
    ask_price: float | None = Field(default=None, gt=0, le=100000)
    payout: float | None = Field(default=None, gt=0, le=100000)
    votes_for: int | None = Field(default=None, ge=0, le=6)
    prediction_epoch: float | None = Field(default=None, ge=0)
    purchase_epoch: float | None = Field(default=None, ge=0)
    proposal_spot_epoch: float | None = Field(default=None, ge=0)
    deriv_tick_id: str | None = Field(default=None, max_length=128)
    tick_source: str | None = Field(default=None, max_length=40)
    entry_epoch: float | None = Field(default=None, ge=0)
    settled_epoch: float | None = Field(default=None, ge=0)

    @field_validator("contract_id")
    @classmethod
    def validate_contract_id(cls, value: str) -> str:
        if not value.strip() or any(ch.isspace() for ch in value):
            raise ValueError("Identificador de contrato invalido.")
        return value.strip()

    @field_validator("direction")
    @classmethod
    def validate_direction(cls, value: str) -> str:
        if value not in ("EVEN", "ODD"):
            raise ValueError("Direcao de contrato invalida.")
        return value


# =============================================================================
# API REST Deriv - preserva o fluxo de autenticacao que ja funcionava
# =============================================================================


def _headers(token: str, app_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Deriv-App-ID": app_id,
        "Accept": "application/json",
    }


def _extract_error_message(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    errors = body.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        message = errors[0].get("message")
        if isinstance(message, str) and message.strip():
            return " ".join(message.split())[:220]
    return None


def _upstream_http_error(response: httpx.Response, body: Any) -> HTTPException:
    code = response.status_code
    message = _extract_error_message(body)
    if code == 401:
        detail = "A Deriv nao autorizou o pedido. Confira o Token PAT e o App ID da aplicacao."
    elif code == 403:
        detail = "A Deriv negou o acesso. Confira a permissao trade do Token PAT."
    elif code == 404:
        detail = "A conta ou o recurso nao foi encontrado na Deriv."
    elif code == 429:
        detail = "A Deriv limitou temporariamente as requisicoes. Aguarde e tente novamente."
    elif 400 <= code < 500:
        detail = message or f"A Deriv recusou os parametros (HTTP {code})."
    else:
        detail = "A API da Deriv apresentou uma falha temporaria."
    local_code = code if 400 <= code < 500 else status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=local_code, detail=detail)


def _parse_json_response(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A Deriv devolveu uma resposta que nao esta em JSON.",
        ) from exc


def _account_records(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        raise HTTPException(status_code=502, detail="Formato inesperado na resposta de contas da Deriv.")

    data = body.get("data", body)
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        if isinstance(data.get("accounts"), list):
            records = data["accounts"]
        elif isinstance(data.get("items"), list):
            records = data["items"]
        elif data.get("account_id") or data.get("id"):
            records = [data]
        elif isinstance(data.get("data"), list):
            records = data["data"]
        else:
            raise HTTPException(status_code=502, detail="A resposta de contas da Deriv nao contem uma lista reconhecivel.")
    else:
        raise HTTPException(status_code=502, detail="Formato inesperado na resposta de contas da Deriv.")

    return [item for item in records if isinstance(item, dict)]


def _is_demo_account(account: dict[str, Any]) -> bool:
    """Only active DEMO accounts from the New Options API are eligible for connection."""
    account_type = account.get("account_type")
    account_status = account.get("status")
    return (
        isinstance(account_type, str)
        and account_type.strip().lower() == "demo"
        and isinstance(account_status, str)
        and account_status.strip().lower() == "active"
    )


def _normalise_demo_accounts(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    demos: list[dict[str, str]] = []
    seen: set[str] = set()
    for account in records:
        if not _is_demo_account(account):
            continue
        raw_id = account.get("account_id") or account.get("id") or account.get("accountId")
        if raw_id is None:
            continue
        account_id = str(raw_id).strip()
        if not ACCOUNT_ID_PATTERN.fullmatch(account_id) or account_id in seen:
            continue
        seen.add(account_id)
        currency = account.get("currency") or ""
        name = account.get("account_name") or account.get("name") or account.get("label") or "Conta demonstracao"
        demos.append({
            "account_id": account_id,
            "account_type": "demo",
            "currency": str(currency),
            "name": str(name),
        })
    return demos


async def _fetch_accounts(token: str, app_id: str) -> list[dict[str, Any]]:
    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=False,
            trust_env=True,
        ) as client:
            response = await client.get(
                f"{API_BASE}/trading/v1/options/accounts",
                headers=_headers(token, app_id),
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="A Deriv demorou para responder. Tente novamente.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Nao foi possivel conectar a API da Deriv.") from exc

    body = _parse_json_response(response)
    if not response.is_success:
        raise _upstream_http_error(response, body)
    return _account_records(body)


# =============================================================================
# Rede neural multijanelas - 6 MLPs principais + 12 agentes sombra + ensemble adaptativo
# =============================================================================


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_valid_deriv_tick_interval(interval_ms: Any) -> bool:
    """Aceita qualquer intervalo positivo medido entre dois epochs reais da Deriv."""
    return _is_finite_number(interval_ms) and float(interval_ms) > 0.0


def _sigmoid(value: float) -> float:
    if not math.isfinite(value):
        raise ArithmeticError("Entrada nao finita na funcao sigmoid.")
    value = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return math.fsum(values) / len(values)


def _std(values: list[float], mean_value: float) -> float:
    if not values:
        return 0.0
    variance = math.fsum((x - mean_value) ** 2 for x in values) / len(values)
    return math.sqrt(max(0.0, variance))


def _pearson(values_a: list[float], values_b: list[float]) -> float | None:
    """Correlacao de Pearson; retorna None quando nao existe variacao suficiente."""
    if len(values_a) != len(values_b) or len(values_a) < 3:
        return None
    mean_a = _mean(values_a)
    mean_b = _mean(values_b)
    centered_a = [v - mean_a for v in values_a]
    centered_b = [v - mean_b for v in values_b]
    sum_a = math.fsum(v * v for v in centered_a)
    sum_b = math.fsum(v * v for v in centered_b)
    if sum_a <= 1e-15 or sum_b <= 1e-15:
        return None
    covariance = math.fsum(a * b for a, b in zip(centered_a, centered_b))
    value = covariance / math.sqrt(sum_a * sum_b)
    if not math.isfinite(value):
        return None
    return max(-1.0, min(1.0, value))


def _matrix_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcula diagnosticos pareados a partir de previsoes já resolvidas."""
    complete: list[dict[str, Any]] = []
    for row in rows:
        modules = row.get("modules")
        actual = row.get("actual_parity")
        if not isinstance(modules, list) or actual not in ("EVEN", "ODD"):
            continue
        by_window: dict[int, dict[str, Any]] = {}
        for item in modules:
            if not isinstance(item, dict):
                continue
            try:
                window = int(item.get("window"))
                probability = float(item.get("p_even"))
                weight = float(item.get("ensemble_weight", 0.0))
            except (TypeError, ValueError):
                continue
            if window in WINDOWS and math.isfinite(probability) and 0.0 <= probability <= 1.0 and math.isfinite(weight) and weight >= 0:
                by_window[window] = {"p_even": probability, "weight": weight}
        if all(window in by_window for window in WINDOWS):
            complete.append({
                "modules": by_window,
                "actual": 1 if actual == "EVEN" else 0,
                "ensemble_p_even": float(row.get("p_even", 0.5)),
            })

    sample_count = len(complete)
    probability_vectors = {
        window: [item["modules"][window]["p_even"] for item in complete]
        for window in WINDOWS
    }
    signal_vectors = {
        window: [1.0 if value >= 0.5 else 0.0 for value in probability_vectors[window]]
        for window in WINDOWS
    }
    error_vectors = {
        window: [1.0 if int(signal) != item["actual"] else 0.0
                 for signal, item in zip(signal_vectors[window], complete)]
        for window in WINDOWS
    }

    def build_matrix(vectors: dict[int, list[float]], mode: str) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for left in WINDOWS:
            values: list[float | None] = []
            for right in WINDOWS:
                a = vectors[left]
                b = vectors[right]
                if sample_count == 0:
                    value = None
                elif mode == "agreement":
                    value = _mean([1.0 if x == y else 0.0 for x, y in zip(a, b)])
                else:
                    value = _pearson(a, b)
                    if left == right and value is None and sample_count >= 3:
                        value = 1.0 if _std(a, _mean(a)) <= 1e-15 else 1.0
                values.append(value)
            output.append({"window": left, "values": values})
        return output

    probability_corr = build_matrix(probability_vectors, "pearson")
    signal_agreement = build_matrix(signal_vectors, "agreement")
    error_corr = build_matrix(error_vectors, "pearson")
    # Co-erro e uma estatistica conjunta: P(rede A erra E rede B erra).
    co_error = []
    for left in WINDOWS:
        values = []
        for right in WINDOWS:
            if sample_count:
                values.append(_mean([x * y for x, y in zip(error_vectors[left], error_vectors[right])]))
            else:
                values.append(None)
        co_error.append({"window": left, "values": values})

    module_metrics: list[dict[str, Any]] = []
    if sample_count:
        full_brier_values = [(item["ensemble_p_even"] - item["actual"]) ** 2 for item in complete]
        full_hit_values = [1.0 if ((item["ensemble_p_even"] >= 0.5) == (item["actual"] == 1)) else 0.0 for item in complete]
        full_brier = _mean(full_brier_values)
        full_accuracy = _mean(full_hit_values)
        for window in WINDOWS:
            probabilities = probability_vectors[window]
            errors = error_vectors[window]
            module_brier = _mean([(p - item["actual"]) ** 2 for p, item in zip(probabilities, complete)])
            module_accuracy = 1.0 - _mean(errors)
            loo_briers: list[float] = []
            loo_hits: list[float] = []
            for item in complete:
                other_items = [item["modules"][w] for w in WINDOWS if w != window]
                weight_total = math.fsum(max(0.0, x["weight"]) for x in other_items)
                if weight_total <= 1e-12:
                    leave_one_out_p = _mean([x["p_even"] for x in other_items])
                else:
                    leave_one_out_p = math.fsum(x["p_even"] * max(0.0, x["weight"]) for x in other_items) / weight_total
                loo_briers.append((leave_one_out_p - item["actual"]) ** 2)
                loo_hits.append(1.0 if ((leave_one_out_p >= 0.5) == (item["actual"] == 1)) else 0.0)
            pair_corr = [
                abs(probability_corr[WINDOWS.index(window)]["values"][j])
                for j, other in enumerate(WINDOWS)
                if other != window and probability_corr[WINDOWS.index(window)]["values"][j] is not None
            ]
            contribution_delta = _mean(loo_briers) - full_brier
            accuracy_delta = full_accuracy - _mean(loo_hits)
            module_metrics.append({
                "window": window,
                "accuracy": module_accuracy,
                "brier": module_brier,
                "samples": sample_count,
                "average_abs_probability_correlation": _mean(pair_corr) if pair_corr else None,
                "average_positive_probability_correlation": _mean([
                    max(0.0, float(probability_corr[WINDOWS.index(window)]["values"][j]))
                    for j, other in enumerate(WINDOWS)
                    if other != window and probability_corr[WINDOWS.index(window)]["values"][j] is not None
                ]) if pair_corr else None,
                "average_negative_probability_correlation": _mean([
                    abs(min(0.0, float(probability_corr[WINDOWS.index(window)]["values"][j])))
                    for j, other in enumerate(WINDOWS)
                    if other != window and probability_corr[WINDOWS.index(window)]["values"][j] is not None
                ]) if pair_corr else None,
                "leave_one_out_brier_delta": contribution_delta,
                "leave_one_out_accuracy_delta": accuracy_delta,
                "contribution": "helps" if contribution_delta > 1e-6 else "hurts" if contribution_delta < -1e-6 else "neutral",
            })

    off_diagonal_signed = [
        float(row["values"][j])
        for i, row in enumerate(probability_corr)
        for j in range(len(WINDOWS))
        if i != j and row["values"][j] is not None
    ]
    off_diagonal_abs = [abs(value) for value in off_diagonal_signed]
    # Correlação positiva indica movimentos no mesmo sentido e possível
    # redundância. Correlação negativa pode representar diversidade; não deve
    # ser penalizada como se fosse duplicação de sinal.
    off_diagonal_positive = [max(0.0, value) for value in off_diagonal_signed]
    average_abs_corr = _mean(off_diagonal_abs) if off_diagonal_abs else None
    off_diagonal_negative = [abs(value) for value in off_diagonal_signed if value < 0.0]
    average_positive_corr = _mean(off_diagonal_positive) if off_diagonal_positive else None
    average_negative_corr = _mean(off_diagonal_negative) if off_diagonal_negative else 0.0 if off_diagonal_signed else None
    average_signed_corr = _mean(off_diagonal_signed) if off_diagonal_signed else None
    status_label = "insufficient_samples"
    interpretation = f"Aguardando {MIN_CORRELATION_SAMPLES} previsoes completas para estimar correlacoes estaveis."
    if sample_count >= MIN_CORRELATION_SAMPLES:
        if average_abs_corr is None:
            status_label = "low_probability_variation"
            interpretation = "As probabilidades variaram pouco; Pearson nao pode ser estimado com estabilidade."
        elif (average_positive_corr or 0.0) >= 0.75:
            status_label = "high_redundancy"
            interpretation = "Redundancia positiva elevada: as probabilidades das janelas tendem a mover-se no mesmo sentido."
        elif (average_positive_corr or 0.0) >= 0.40:
            status_label = "moderate_redundancy"
            interpretation = "Redundancia positiva moderada. Correlacoes negativas podem indicar previsoes complementares."
        else:
            status_label = "lower_redundancy"
            interpretation = "Pouca redundancia positiva media; correlacao baixa nao prova independencia nem vantagem preditiva."
    return {
        "sample_count": sample_count,
        "minimum_samples": MIN_CORRELATION_SAMPLES,
        "ready": sample_count >= MIN_CORRELATION_SAMPLES,
        "status": status_label,
        "interpretation": interpretation,
        "average_absolute_probability_correlation": average_abs_corr,
        "average_positive_probability_correlation": average_positive_corr,
        "average_negative_probability_correlation": average_negative_corr,
        "average_signed_probability_correlation": average_signed_corr,
        "probability_correlation": probability_corr,
        "signal_agreement": signal_agreement,
        "error_correlation": error_corr,
        "co_error_rate": co_error,
        "modules": module_metrics,
    }


def _feature_vector(history: list[int], expected_window: int) -> list[float]:
    """Extrai 19 caracteristicas especializadas para o horizonte solicitado."""
    if expected_window not in WINDOW_PROFILES:
        raise ValueError("Perfil de janela neural desconhecido.")
    minimum = min(expected_window, MIN_HISTORY_CONTEXT)
    if len(history) < minimum:
        raise ValueError("Historico insuficiente para esta janela.")
    # A janela longa usa todo o contexto disponivel ate 1.000 ticks.
    # A janela longa inicia com o contexto mínimo de 25 ticks e cresce
    # progressivamente a cada novo resultado, sem exigir 250 ticks iniciais.
    data = history[-min(expected_window, len(history)):]
    if any(not isinstance(d, int) or isinstance(d, bool) or not 0 <= d <= 9 for d in data):
        raise ArithmeticError("Historico contem digito invalido.")

    parity = [1.0 if d % 2 == 0 else -1.0 for d in data]
    n = len(data)
    short_scale, medium_scale, long_scale = WINDOW_PROFILES[expected_window]["scales"]

    def parity_mean(length: int) -> float:
        return _mean(parity[-min(n, length):])

    def transition_rate(length: int) -> float:
        sample = parity[-min(n, length):]
        return sum(1 for i in range(1, len(sample)) if sample[i] != sample[i - 1]) / max(1, len(sample) - 1)

    lag_values = [parity[-k] if n >= k else 0.0 for k in (1, 2, 3)]

    run = 1
    while run < n and parity[-run - 1] == parity[-1]:
        run += 1
    run_signed = (run / max(1, min(n, short_scale))) * parity[-1]
    run_signed = max(-1.0, min(1.0, run_signed))

    longest = 1
    current = 1
    for i in range(1, n):
        if parity[i] == parity[i - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    longest_run = min(1.0, longest / max(1, min(n, long_scale)))

    digits = [float(d) for d in data]
    d_mean = _mean(digits)
    d_std = _std(digits, d_mean)
    deltas = [abs(digits[i] - digits[i - 1]) / 9.0 for i in range(1, n)]

    counts = [0] * 10
    for digit in data:
        counts[digit] += 1
    probabilities = [c / n for c in counts if c]
    entropy = -math.fsum(p * math.log(p) for p in probabilities) / math.log(10.0)

    quarter = max(1, n // 4)
    older = parity[:quarter]
    newer = parity[-quarter:]
    drift = _mean(newer) - _mean(older)
    blocks = [parity[i:min(n, i + quarter)] for i in range(0, n, quarter)]
    block_means = [_mean(block) for block in blocks if block]
    block_dispersion = _std(block_means, _mean(block_means)) if block_means else 0.0
    centered_left = parity[:-1]
    centered_right = parity[1:]
    auto_corr = _pearson(centered_left, centered_right)
    if auto_corr is None:
        auto_corr = 0.0

    features = [
        1.0,
        max(-1.0, min(1.0, parity_mean(short_scale))),
        max(-1.0, min(1.0, parity_mean(medium_scale))),
        max(-1.0, min(1.0, parity_mean(long_scale))),
        max(0.0, min(1.0, transition_rate(short_scale))),
        max(0.0, min(1.0, transition_rate(medium_scale))),
        max(0.0, min(1.0, transition_rate(long_scale))),
        *lag_values,
        run_signed,
        longest_run,
        max(-1.0, min(1.0, drift / 2.0)),
        max(0.0, min(1.0, block_dispersion)),
        max(-1.0, min(1.0, (d_mean - 4.5) / 4.5)),
        max(0.0, min(1.0, d_std / 4.5)),
        max(0.0, min(1.0, entropy)),
        max(0.0, min(1.0, _mean(deltas[-min(len(deltas), long_scale):]) if deltas else 0.0)),
        max(-1.0, min(1.0, auto_corr)),
    ]
    selected = set(WINDOW_PROFILES[expected_window]["features"])
    features = [value if index in selected else 0.0 for index, value in enumerate(features)]
    if len(features) != FEATURE_COUNT or not all(math.isfinite(v) for v in features):
        raise ArithmeticError("Vetor de caracteristicas falhou na validacao matematica.")
    return features


class OnlineMLP:
    """MLP pequena (19 entradas mascaradas por perfil, 8 neuronios, 1 saida).

    Treinamento online prequential: a predicao e criada antes do tick seguinte;
    somente quando o resultado real chega e que os pesos sao atualizados.
    """

    def __init__(self, window: int, seed_text: str) -> None:
        self.window = window
        self.profile = WINDOW_PROFILES[window]
        seed = int.from_bytes(hashlib.sha256(seed_text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-0.035, 0.035) for _ in range(FEATURE_COUNT)] for _ in range(HIDDEN_UNITS)]
        self.b1 = [0.0 for _ in range(HIDDEN_UNITS)]
        self.w2 = [rng.uniform(-0.035, 0.035) for _ in range(HIDDEN_UNITS)]
        self.b2 = 0.0
        self.vw1 = [[0.0 for _ in range(FEATURE_COUNT)] for _ in range(HIDDEN_UNITS)]
        self.vb1 = [0.0 for _ in range(HIDDEN_UNITS)]
        self.vw2 = [0.0 for _ in range(HIDDEN_UNITS)]
        self.vb2 = 0.0
        self.n = 0
        self.correct = 0
        self.rolling: deque[dict[str, float]] = deque(maxlen=ROLLING_SIZE)
        self.pending: dict[str, Any] | None = None

    def _validate_parameters(self) -> None:
        if len(self.w1) != HIDDEN_UNITS or any(len(row) != FEATURE_COUNT for row in self.w1):
            raise ArithmeticError("Dimensoes invalidas na matriz de pesos da rede.")
        if len(self.vw1) != HIDDEN_UNITS or any(len(row) != FEATURE_COUNT for row in self.vw1):
            raise ArithmeticError("Dimensoes invalidas na matriz de momentum da rede.")
        if (
            len(self.b1) != HIDDEN_UNITS
            or len(self.w2) != HIDDEN_UNITS
            or len(self.vb1) != HIDDEN_UNITS
            or len(self.vw2) != HIDDEN_UNITS
        ):
            raise ArithmeticError("Dimensoes invalidas nos vetores da rede.")
        numeric_groups: list[Any] = [self.b1, self.w2, self.vb1, self.vw2]
        for group in numeric_groups:
            if not all(_is_finite_number(v) for v in group):
                raise ArithmeticError("Peso ou momento nao finito.")
        if not _is_finite_number(self.b2) or not _is_finite_number(self.vb2):
            raise ArithmeticError("Bias nao finito.")
        for group in (self.w1, self.vw1):
            for row in group:
                if not all(_is_finite_number(v) for v in row):
                    raise ArithmeticError("Matriz contem valor nao finito.")
        if any(abs(v) > 5.0 for row in self.w1 for v in row) or any(abs(v) > 5.0 for v in self.w2):
            raise ArithmeticError("Peso neural excedeu o limite de seguranca.")

    def forward(self, features: list[float]) -> tuple[float, list[float]]:
        # Pesos sao validados ao carregar o estado e novamente apos cada treino.
        # Revarrer toda a matriz 8x19 em cada inferencia duplicava o custo por tick.
        if len(features) != FEATURE_COUNT or not all(_is_finite_number(v) for v in features):
            raise ArithmeticError("Entrada da rede neural invalida.")
        hidden: list[float] = []
        for i in range(HIDDEN_UNITS):
            z = self.b1[i] + math.fsum(self.w1[i][j] * features[j] for j in range(FEATURE_COUNT))
            hidden.append(math.tanh(max(-12.0, min(12.0, z))))
        z_out = self.b2 + math.fsum(self.w2[i] * hidden[i] for i in range(HIDDEN_UNITS))
        probability = _sigmoid(z_out)
        if not 0.0 <= probability <= 1.0 or not math.isfinite(probability):
            raise ArithmeticError("Probabilidade de saida fora do intervalo permitido.")
        return probability, hidden

    def train(self, features: list[float], target: int) -> None:
        if target not in (0, 1):
            raise ArithmeticError("Rotulo de treinamento precisa ser 0 ou 1.")
        probability, hidden = self.forward(features)
        error = probability - float(target)

        grad_b2 = error
        grad_w2 = [error * h for h in hidden]
        grad_b1: list[float] = []
        grad_w1: list[list[float]] = []
        for i in range(HIDDEN_UNITS):
            delta_hidden = error * self.w2[i] * (1.0 - hidden[i] * hidden[i])
            grad_b1.append(delta_hidden)
            grad_w1.append([delta_hidden * x for x in features])

        # Gradient clipping global: impede atualizacoes abruptas.
        grad_values = [grad_b2, *grad_w2, *grad_b1]
        for row in grad_w1:
            grad_values.extend(row)
        norm = math.sqrt(math.fsum(g * g for g in grad_values))
        if not math.isfinite(norm):
            raise ArithmeticError("Gradiente nao finito.")
        clip_scale = min(1.0, 2.0 / max(norm, 1e-12))
        lr = float(self.profile["lr"])
        momentum = float(self.profile["momentum"])
        l2 = float(self.profile["l2"])

        # Momentum SGD com regularizacao L2 e limites defensivos.
        self.vb2 = momentum * self.vb2 + clip_scale * grad_b2
        self.b2 = max(-5.0, min(5.0, self.b2 - lr * self.vb2))
        for i in range(HIDDEN_UNITS):
            g2 = clip_scale * grad_w2[i] + l2 * self.w2[i]
            self.vw2[i] = momentum * self.vw2[i] + g2
            self.w2[i] = max(-5.0, min(5.0, self.w2[i] - lr * self.vw2[i]))

            gb1 = clip_scale * grad_b1[i]
            self.vb1[i] = momentum * self.vb1[i] + gb1
            self.b1[i] = max(-5.0, min(5.0, self.b1[i] - lr * self.vb1[i]))
            for j in range(FEATURE_COUNT):
                gw = clip_scale * grad_w1[i][j] + l2 * self.w1[i][j]
                self.vw1[i][j] = momentum * self.vw1[i][j] + gw
                self.w1[i][j] = max(-5.0, min(5.0, self.w1[i][j] - lr * self.vw1[i][j]))

        self._validate_parameters()

    def record(self, p_even: float, target: int) -> None:
        hit = int((p_even >= 0.5) == (target == 1))
        brier = (p_even - float(target)) ** 2
        if not math.isfinite(brier):
            raise ArithmeticError("Brier Score nao finito.")
        self.n += 1
        self.correct += hit
        self.rolling.append({"hit": float(hit), "brier": float(brier)})

    def recent_metrics(self) -> dict[str, float | int | None]:
        values = list(self.rolling)
        if not values:
            return {"accuracy": None, "brier": None, "recent_n": 0}
        return {
            "accuracy": _mean([v["hit"] for v in values]),
            "brier": _mean([v["brier"] for v in values]),
            "recent_n": len(values),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "architecture_version": ARCHITECTURE_VERSION,
            "feature_count": FEATURE_COUNT,
            "w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2,
            "vw1": self.vw1, "vb1": self.vb1, "vw2": self.vw2, "vb2": self.vb2,
            "n": self.n, "correct": self.correct,
            "rolling": list(self.rolling), "pending": self.pending,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        # Validacao integral antes de aceitar um estado carregado do disco.
        if (
            int(data.get("feature_count", 0)) != FEATURE_COUNT
            or int(data.get("architecture_version", 0)) != ARCHITECTURE_VERSION
        ):
            raise ArithmeticError("Arquitetura ou dimensao de caracteristicas mudou; modelo precisa migrar.")
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.vw1 = data.get("vw1", [[0.0] * FEATURE_COUNT for _ in range(HIDDEN_UNITS)])
        self.vb1 = data.get("vb1", [0.0] * HIDDEN_UNITS)
        self.vw2 = data.get("vw2", [0.0] * HIDDEN_UNITS)
        self.vb2 = float(data.get("vb2", 0.0))
        self.n = max(0, int(data.get("n", 0)))
        self.correct = max(0, int(data.get("correct", 0)))
        self.rolling = deque(maxlen=ROLLING_SIZE)
        for row in data.get("rolling", [])[-ROLLING_SIZE:]:
            hit = float(row["hit"])
            brier = float(row["brier"])
            if not (math.isfinite(hit) and hit in (0.0, 1.0) and math.isfinite(brier) and 0 <= brier <= 1):
                raise ArithmeticError("Metricas persistidas invalidas.")
            self.rolling.append({"hit": hit, "brier": brier})
        self.pending = data.get("pending")
        self._validate_parameters()


class CouncilMeta:
    """Meta-agente que aprende como combinar as seis redes usando feedback real.

    Recebe somente probabilidades produzidas antes do tick-alvo. O alvo so e
    usado quando o proximo tick chega, evitando vazamento temporal.
    """

    def __init__(self) -> None:
        self.weights = [0.0 for _ in range(COUNCIL_FEATURE_COUNT)]
        self.bias = 0.0
        self.n = 0
        self.correct = 0
        self.rolling: deque[dict[str, float]] = deque(maxlen=ROLLING_SIZE)
        self.pending: dict[str, Any] | None = None
        self.learning_rate = 0.025
        self.l2 = 0.002

    @staticmethod
    def features_from_modules(modules: list[dict[str, Any]]) -> list[float]:
        by_window = {int(item["window"]): float(item["p_even"]) for item in modules if item.get("ready")}
        if any(window not in by_window for window in WINDOWS):
            raise ArithmeticError("O Conselho Einstein exige as seis previsoes validas.")
        centered = [max(-1.0, min(1.0, (by_window[w] - 0.5) * 2.0)) for w in WINDOWS]
        mean_value = _mean(centered)
        dispersion = _std(centered, mean_value)
        result = centered + [mean_value, max(0.0, min(1.0, dispersion))]
        if len(result) != COUNCIL_FEATURE_COUNT or not all(_is_finite_number(x) for x in result):
            raise ArithmeticError("Caracteristicas do Conselho Einstein invalidas.")
        return result

    def forward(self, features: list[float]) -> float:
        if len(features) != COUNCIL_FEATURE_COUNT or not all(_is_finite_number(x) for x in features):
            raise ArithmeticError("Entrada do Conselho Einstein invalida.")
        if len(self.weights) != COUNCIL_FEATURE_COUNT or not all(_is_finite_number(x) for x in self.weights):
            raise ArithmeticError("Pesos do Conselho Einstein invalidos.")
        probability = _sigmoid(self.bias + math.fsum(w * x for w, x in zip(self.weights, features)))
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ArithmeticError("Probabilidade do Conselho Einstein invalida.")
        return probability

    def train(self, features: list[float], target: int) -> None:
        if target not in (0, 1):
            raise ArithmeticError("Alvo do Conselho Einstein invalido.")
        probability = self.forward(features)
        error = probability - float(target)
        raw_gradients = [error * x + self.l2 * w for x, w in zip(features, self.weights)]
        norm = math.sqrt(math.fsum(g * g for g in raw_gradients) + error * error)
        if not math.isfinite(norm):
            raise ArithmeticError("Gradiente do Conselho Einstein nao finito.")
        clip = min(1.0, 1.5 / max(norm, 1e-12))
        for i, gradient in enumerate(raw_gradients):
            self.weights[i] = max(-3.0, min(3.0, self.weights[i] - self.learning_rate * clip * gradient))
        self.bias = max(-3.0, min(3.0, self.bias - self.learning_rate * clip * error))
        if not all(_is_finite_number(x) for x in [*self.weights, self.bias]):
            raise ArithmeticError("Atualizacao do Conselho Einstein produziu valor invalido.")

    def record(self, probability: float, target: int) -> None:
        hit = int((probability >= 0.5) == (target == 1))
        brier = (probability - float(target)) ** 2
        if not math.isfinite(brier):
            raise ArithmeticError("Brier do Conselho Einstein invalido.")
        self.n += 1
        self.correct += hit
        self.rolling.append({"hit": float(hit), "brier": float(brier)})

    def metrics(self) -> dict[str, Any]:
        rows = list(self.rolling)
        return {
            "samples": self.n,
            "recent_n": len(rows),
            "accuracy": _mean([x["hit"] for x in rows]) if rows else None,
            "brier": _mean([x["brier"] for x in rows]) if rows else None,
            "lifetime_accuracy": self.correct / self.n if self.n else None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights, "bias": self.bias, "n": self.n,
            "correct": self.correct, "rolling": list(self.rolling),
            "pending": self.pending, "learning_rate": self.learning_rate, "l2": self.l2,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        weights = data.get("weights")
        if not isinstance(weights, list) or len(weights) != COUNCIL_FEATURE_COUNT:
            return
        bias = data.get("bias", 0.0)
        if not all(_is_finite_number(x) for x in weights) or not _is_finite_number(bias):
            raise ArithmeticError("Estado do Conselho Einstein invalido.")
        self.weights = [max(-3.0, min(3.0, float(x))) for x in weights]
        self.bias = max(-3.0, min(3.0, float(bias)))
        self.n = max(0, int(data.get("n", 0) or 0))
        self.correct = max(0, int(data.get("correct", 0) or 0))
        self.rolling = deque(maxlen=ROLLING_SIZE)
        for row in data.get("rolling", [])[-ROLLING_SIZE:]:
            hit, brier = float(row["hit"]), float(row["brier"])
            if hit not in (0.0, 1.0) or not math.isfinite(brier) or not 0.0 <= brier <= 1.0:
                raise ArithmeticError("Metricas do Conselho Einstein invalidas.")
            self.rolling.append({"hit": hit, "brier": brier})
        self.pending = data.get("pending")
        self.learning_rate = float(data.get("learning_rate", 0.025))
        self.l2 = float(data.get("l2", 0.002))
        if not (math.isfinite(self.learning_rate) and 0.001 <= self.learning_rate <= 0.1):
            raise ArithmeticError("Taxa de aprendizado do Conselho Einstein invalida.")
        if not (math.isfinite(self.l2) and 0.0 <= self.l2 <= 0.1):
            raise ArithmeticError("Regularizacao do Conselho Einstein invalida.")


class ContextualBandit:
    """Bandido contextual linear com feedback contrafactual completo.

    Como o proximo digito revela o retorno de PAR e IMPAR simultaneamente,
    atualizamos as tres acoes sem explorar entradas aleatorias no mercado.
    WAIT recebe recompensa zero; PAR/IMPAR recebem +1 ou -1.
    """
    ACTIONS = ("EVEN", "ODD", "WAIT")
    CONTEXT_SIZE = 24
    MIN_SAMPLES = 250
    LEARNING_RATE = 0.015
    L2 = 0.0005

    def __init__(self) -> None:
        self.weights = {action: [0.0] * (self.CONTEXT_SIZE + 1) for action in self.ACTIONS}
        self.n = 0
        self.recent_rewards: deque[float] = deque(maxlen=ROLLING_SIZE)

    @staticmethod
    def _vector(context: list[float]) -> list[float]:
        if len(context) != ContextualBandit.CONTEXT_SIZE or not all(_is_finite_number(x) for x in context):
            raise ArithmeticError("Contexto invalido para o bandido contextual.")
        return [max(-1.0, min(1.0, float(x))) for x in context] + [1.0]

    def values(self, context: list[float]) -> dict[str, float]:
        vector = self._vector(context)
        return {
            action: max(-1.0, min(1.0, math.fsum(w * x for w, x in zip(self.weights[action], vector))))
            for action in self.ACTIONS
        }

    def update(self, context: list[float], actual_even: bool) -> None:
        vector = self._vector(context)
        rewards = {
            "EVEN": 1.0 if actual_even else -1.0,
            "ODD": -1.0 if actual_even else 1.0,
            "WAIT": 0.0,
        }
        # Mede a recompensa da politica antes da atualizacao (feedback prequential).
        before = self.values(context)
        chosen = max(self.ACTIONS, key=lambda action: before[action])
        policy_reward = rewards[chosen]
        for action, reward in rewards.items():
            weights = self.weights[action]
            prediction = math.fsum(w * x for w, x in zip(weights, vector))
            error = reward - prediction
            for index, value in enumerate(vector):
                gradient = error * value - self.L2 * weights[index]
                weights[index] += self.LEARNING_RATE * max(-2.0, min(2.0, gradient))
                if not math.isfinite(weights[index]):
                    raise ArithmeticError("Peso nao finito no bandido contextual.")
        self.n += 1
        self.recent_rewards.append(policy_reward)

    def to_dict(self) -> dict[str, Any]:
        return {"weights": self.weights, "n": self.n, "recent_rewards": list(self.recent_rewards)}

    def load_dict(self, data: dict[str, Any]) -> None:
        saved = data.get("weights")
        if not isinstance(saved, dict):
            return
        loaded: dict[str, list[float]] = {}
        for action in self.ACTIONS:
            row = saved.get(action)
            if not isinstance(row, list) or len(row) != self.CONTEXT_SIZE + 1 or not all(_is_finite_number(x) for x in row):
                raise ArithmeticError("Estado do bandido contextual invalido.")
            loaded[action] = [float(x) for x in row]
        self.weights = loaded
        self.n = max(0, int(data.get("n", 0)))
        rewards = data.get("recent_rewards", [])
        self.recent_rewards = deque(
            [float(x) for x in rewards if _is_finite_number(x)][-ROLLING_SIZE:],
            maxlen=ROLLING_SIZE,
        )

    def metrics(self, context: list[float] | None = None) -> dict[str, Any]:
        values = self.values(context) if context is not None else {"EVEN": 0.0, "ODD": 0.0, "WAIT": 0.0}
        return {
            "algorithm": "linear_full_feedback_contextual_bandit",
            "samples": self.n,
            "minimum_samples": self.MIN_SAMPLES,
            "trained": self.n >= self.MIN_SAMPLES,
            "q_even": values["EVEN"],
            "q_odd": values["ODD"],
            "q_wait": values["WAIT"],
            "recent_reward": _mean(list(self.recent_rewards)) if self.recent_rewards else None,
            "diagnostic_only_until_warmup": self.n < self.MIN_SAMPLES,
        }


class NeuralSession:
    def __init__(
        self, client_id: str, symbol: str, *, enable_shadow: bool = True,
        enable_live_time_machine_monitor: bool = True,
        enable_intelligence_monitor: bool = True,
    ) -> None:
        self.client_id = client_id
        self.symbol = symbol
        self.enable_live_time_machine_monitor = bool(enable_live_time_machine_monitor)
        self.enable_intelligence_monitor = bool(enable_intelligence_monitor)
        self.history: deque[int] = deque(maxlen=1000)
        self.models = {
            window: OnlineMLP(window, f"{client_id}:{symbol}:{window}:v3-specialized")
            for window in WINDOWS
        }
        # O replay completo mantém os 18 agentes para medir contribuição OOS;
        # a sessão ao vivo usa a mesma arquitetura e os pesos correspondentes.
        self.shadow_models = ({
            group: {
                window: OnlineMLP(
                    window,
                    f"{client_id}:{symbol}:{window}:shadow-{group}-v1"
                )
                for window in WINDOWS
            }
            for group in ("direction", "counter")
        } if enable_shadow else {})
        self.council = CouncilMeta()
        self.contextual_bandit = ContextualBandit()
        self.auditor = ProfessorEinstein()
        # Arena é auditoria independente; RIA é a camada adaptativa do ensemble.
        self.prequential_arena = PrequentialArena(expected_agent_count=18)
        self.digit_analyst = DigitStatisticalAnalyst()
        self.digit_statistician = DigitStatistician()
        self.digit_statistician_report: dict[str, Any] = self.digit_statistician.analyze([])
        self.regime_intelligence = RegimeIntelligence(symbol)
        self.time_machine_report: dict[str, Any] | None = None
        self.last_seq = 0
        self.ensemble_n = 0
        self.ensemble_correct = 0
        self.ensemble_rolling: deque[dict[str, Any]] = deque(maxlen=ROLLING_SIZE)
        self._correlation_cache: dict[str, Any] = _matrix_report([])
        self._correlation_dirty = True
        self._correlation_last_refresh_n = -1
        self.ensemble_pending: dict[str, Any] | None = None
        self.tick_gaps = 0
        self.math_errors = 0
        self.last_response: dict[str, Any] | None = None
        # Arquivo prequential em memória, hidratado uma única vez do PostgreSQL/SQLite.
        # Não é serializado no JSON do modelo; o banco de previsões é a fonte durável.
        self.ev_evidence_rows: deque[dict[str, Any]] = deque(maxlen=EV_EVIDENCE_LIMIT)
        self.ev_evidence_loaded = False
        self.ev_evidence_source = "active_session_rolling_fallback"
        self.ev_evidence_revision = 0
        self._ev_reference_cache: dict[tuple[str, int], dict[str, Any]] = {}
        # Cache para os relatórios caros; o EV e a incerteza do sinal continuam atuais por tick.
        self._intelligence_cache: dict[str, Any] | None = None
        self._intelligence_cache_ensemble_n = -1
        self._intelligence_cache_updated_at = 0.0
        self.require_brier_improvement = False
        self.brier_policy_initialized = False
        self.resync_count = 0
        self.legacy_model_metrics: dict[str, Any] = {}
        self.legacy_ensemble_metrics: dict[str, Any] = {}
        self.architecture_migrated = False
        self.ensemble_policy_version = ENSEMBLE_POLICY_VERSION
        self.ensemble_policy_migrated = False
        self.policy_interrupted_forecast_id: str | None = None
        self.updated_at = time.time()

    @staticmethod
    def _digit_statistician_context_key(symbol: str, report: dict[str, Any]) -> str:
        context = report.get("context_features", {}) if isinstance(report, dict) else {}
        return (
            f"{symbol}|digitstat:{context.get('regime_status', 'UNKNOWN')}"
            f"|e{int(context.get('entropy_bucket', 0) or 0)}"
            f"|p{int(context.get('parity_probability_bucket', 5) or 0)}"
            f"|s{int(context.get('distribution_shift_bucket', 0) or 0)}"
            f"|a{int(context.get('autocorrelation_lag1_bucket', 5) or 0)}"
        )

    def seed(
        self,
        digits: list[int],
        *,
        prepared_time_machine: dict[str, Any] | None = None,
        prepared_trainer: "NeuralSession | None" = None,
    ) -> dict[str, Any]:
        """Carrega o historico e executa replay cronologico sem olhar o futuro."""
        had_previous_state = bool(self.ensemble_n or self.council.n or any(m.n for m in self.models.values()) or self.last_response)
        interrupted_forecast_id = self.ensemble_pending.get("forecast_id") if self.ensemble_pending else None
        clean_digits = digits[-MAX_TICKS_PER_SEED:]
        if any(not isinstance(d, int) or isinstance(d, bool) or not 0 <= d <= 9 for d in clean_digits):
            raise ValueError("Historico inicial contem digito invalido.")

        # Em uma sessão já treinada, a Máquina do Tempo já possui relatório
        # persistido. Reexecutar 600 ticks-sombra em toda reconexão só atrasa a
        # recuperação e não melhora os pesos ativos; reutilize o relatório salvo.
        replay_started = time.perf_counter()
        cached_tm = self.time_machine_report
        replay_elapsed_ms: float | None = None
        if had_previous_state and isinstance(cached_tm, dict):
            tm = dict(cached_tm)
            tm["replay_skipped_on_restore"] = True
            tm["reused_cached_report"] = True
        elif isinstance(prepared_time_machine, dict):
            tm = dict(prepared_time_machine)
            tm["replay_skipped_on_restore"] = False
            tm["reused_cached_report"] = False
            replay_elapsed_ms = (
                float(tm["elapsed_ms"])
                if _is_finite_number(tm.get("elapsed_ms")) else None
            )
            if not had_previous_state and prepared_trainer is not None:
                self._adopt_initial_training(prepared_trainer, clean_digits)
        else:
            tm = self._run_time_machine(clean_digits, adopt=not had_previous_state)
            tm["replay_skipped_on_restore"] = False
            tm["reused_cached_report"] = False
            replay_elapsed_ms = (
                float(tm["elapsed_ms"])
                if _is_finite_number(tm.get("elapsed_ms")) else None
            )
        tm["validates_active_model"] = bool(
            not had_previous_state and tm.get("adopted_as_initial_training")
        )
        tm["validation_scope"] = (
            "walk_forward_adopted_as_active_model"
            if tm["validates_active_model"] else "historical_diagnostic_only"
        )
        self.time_machine_report = tm
        self._intelligence_cache = None
        self._intelligence_cache_ensemble_n = -1
        self._intelligence_cache_updated_at = 0.0

        self.history.clear()
        self.history.extend(clean_digits)
        for model in self.models.values():
            model.pending = None
        for group in self.shadow_models.values():
            for model in group.values():
                model.pending = None
        self.council.pending = None
        self.ensemble_pending = None
        # O navegador reinicia a sequência local ao ressincronizar o histórico.
        # A Arena abre um novo ciclo de sequência, mas preserva as métricas antigas.
        self.prequential_arena.begin_sequence_epoch("HISTORICAL_RESYNC")
        self.last_seq = 0
        self.tick_gaps = 0
        self.resync_count += 1
        self.last_response = None
        self.digit_analyst.synchronize_history(clean_digits)
        self.digit_statistician_report = self.digit_statistician.analyze(clean_digits)
        self.digit_statistician_report["context_key"] = (
            self._digit_statistician_context_key(self.symbol, self.digit_statistician_report)
        )
        # Disponibiliza as features históricas imediatamente no Professor.
        # A previsão só recebe feedback após o próximo tick observado.
        self.auditor.last_digit_statistician = dict(self.digit_statistician_report)
        self.regime_intelligence.begin_sequence_epoch("HISTORICAL_RESYNC")
        self.regime_intelligence.synchronize_history(clean_digits)
        self.auditor.last_regime_feedback = self.regime_intelligence.snapshot()
        # A calibracao inicial usa apenas o bloco OOS do replay walk-forward;
        # previsoes do bloco de treino nunca entram como evidencia de validacao.
        # Em uma sessao retomada, preservamos apenas o historico prequential
        # que ja pertencia ao modelo ativo e nao o substituimos por um replay.
        self.updated_at = time.time()
        return {
            "resumed": had_previous_state,
            "digit_analyst": self.digit_analyst.analyze(clean_digits, tick_gaps=self.tick_gaps),
            "digit_statistician": self.digit_statistician_report,
            "interrupted_forecast_id": interrupted_forecast_id,
            "time_machine": tm,
            "training_ms": round(
                replay_elapsed_ms
                if replay_elapsed_ms is not None
                else (time.perf_counter() - replay_started) * 1000.0,
                2,
            ),
        }

    def _adopt_initial_training(
        self, source: "NeuralSession", full_history: list[int]
    ) -> None:
        """Copia atomicamente o modelo walk-forward preparado fora do lock global."""
        self.history = deque(full_history, maxlen=MAX_TICKS_PER_SEED)
        self.models = source.models
        self.shadow_models = source.shadow_models
        self.council = source.council
        self.contextual_bandit = source.contextual_bandit
        self.auditor = source.auditor
        self.digit_analyst = source.digit_analyst
        self.ensemble_n = source.ensemble_n
        self.ensemble_correct = source.ensemble_correct
        self.ensemble_rolling = source.ensemble_rolling
        # O bloco OOS walk-forward é feedback prequential válido do modelo inicial.
        if not self.ev_evidence_rows:
            for row in self.ensemble_rolling:
                decision = row.get("decision")
                p_even = row.get("p_even")
                if decision not in ("EVEN", "ODD") or row.get("actual_parity") not in ("EVEN", "ODD"):
                    continue
                if not _is_finite_number(p_even) or not 0.0 <= float(p_even) <= 1.0:
                    continue
                probability = row.get("decision_probability")
                if not _is_finite_number(probability):
                    probability = float(p_even) if decision == "EVEN" else 1.0 - float(p_even)
                self.ev_evidence_rows.append({
                    "decision": decision,
                    "prediction": decision,
                    "decision_probability": float(probability),
                    "p_even": float(p_even),
                    "actual_parity": row["actual_parity"],
                    "brier": row.get("brier"),
                })
            self.ev_evidence_source = "walk_forward_prequential_seed"
            self.ev_evidence_loaded = True
            self.ev_evidence_revision = len(self.ev_evidence_rows)
        self._ev_reference_cache.clear()
        self._correlation_cache = source._correlation_cache
        self._correlation_dirty = source._correlation_dirty
        self._correlation_last_refresh_n = source._correlation_last_refresh_n
        self.tick_gaps = 0
        self.math_errors = 0

    def _run_time_machine(self, digits: list[int], *, adopt: bool) -> dict[str, Any]:
        started = time.perf_counter()
        full_history = digits[-MAX_TICKS_PER_SEED:]
        replay_digits = full_history[-TIME_MACHINE_REPLAY_TICKS:]
        total = len(replay_digits)
        # O replay separa treino e teste cronologicamente. A quantidade de
        # previsoes de teste depende apenas do historico disponivel: nao existe
        # minimo de 250 resultados nem bloqueio operacional ligado ao replay.
        can_validate = total > MIN_HISTORY_CONTEXT + TIME_MACHINE_MIN_TRAIN_FEEDBACK
        split = min(
            max(MIN_HISTORY_CONTEXT + TIME_MACHINE_MIN_TRAIN_FEEDBACK, int(total * 0.55)),
            total - 1,
        ) if can_validate else total
        shadow = NeuralSession(
            f"{self.client_id}-time-machine", self.symbol,
            enable_shadow=True, enable_live_time_machine_monitor=False,
            enable_intelligence_monitor=False,
        )
        oos_rows: list[dict[str, Any]] = []
        agent_stats: dict[int, dict[str, float]] = {w: {"n": 0.0, "hits": 0.0} for w in WINDOWS}
        for index, digit in enumerate(replay_digits):
            if index == split:
                # A janela OOS do analista comeca no primeiro alvo do bloco de teste.
                # A previsao pendente do tick anterior e mantida para avaliar esse alvo.
                shadow.digit_analyst.reset_validation_window()
                # Mantem pesos e contadores de treinamento, mas zera todas as
                # metricas que serao usadas exclusivamente para avaliar o teste.
                shadow.ensemble_n = 0
                shadow.ensemble_correct = 0
                shadow.ensemble_rolling.clear()
                shadow._correlation_cache = _matrix_report([])
                shadow._correlation_dirty = True
                shadow._correlation_last_refresh_n = -1
                for model in shadow.models.values():
                    model.rolling.clear()
                for group_models in shadow.shadow_models.values():
                    for model in group_models.values():
                        model.rolling.clear()
                shadow.council.rolling.clear()
                # A janela OOS começa sem métricas de avaliação herdadas do treino.
                # Os pesos neurais e o bandido continuam treinados apenas no passado.
                shadow.auditor = ProfessorEinstein()
            result = shadow.process_tick(index + 1, int(digit))
            resolved = result.get("resolved_forecast")
            if index >= split and isinstance(resolved, dict):
                actual = str(resolved.get("actual_parity", ""))
                target = 1 if actual == "EVEN" else 0
                p_even = float(resolved.get("p_even", 0.5))
                prediction = str(resolved.get("prediction", "WAIT"))
                modules = resolved.get("modules", [])
                row = {
                    "actual": actual,
                    "actual_parity": actual,
                    "p_even": p_even,
                    "brier": (p_even - target) ** 2,
                    "direction_hit": int((p_even >= 0.5) == (target == 1)),
                    "decision": prediction,
                    "decision_probability": resolved.get("decision_probability"),
                    "decision_hit": int(prediction == actual) if prediction in ("EVEN", "ODD") else None,
                    "agent_predictions": list(resolved.get("agent_predictions", [])),
                    "agent_weights": dict(resolved.get("agent_weights", {}))
                        if isinstance(resolved.get("agent_weights"), dict) else {},
                    "council_p_even": resolved.get("council_p_even", 0.5),
                    "council_weight": resolved.get("council_weight", 0.0),
                    "baseline_p_even": resolved.get("baseline_p_even", p_even),
                    "challenger_p_even": resolved.get("challenger_p_even", p_even),
                    "active_model": resolved.get("active_model", "baseline"),
                    "digit_analyst_delta": (
                        float(resolved.get("p_even", p_even))
                        - float(
                            resolved.get("challenger_p_even", p_even)
                            if resolved.get("active_model") == "challenger"
                            else resolved.get("baseline_p_even", p_even)
                        )
                    ),
                }
                oos_rows.append(row)
                for item in modules if isinstance(modules, list) else []:
                    if not isinstance(item, dict):
                        continue
                    try:
                        window = int(item.get("window"))
                        probability = float(item.get("p_even"))
                    except (TypeError, ValueError):
                        continue
                    if window not in agent_stats or not math.isfinite(probability):
                        continue
                    stats = agent_stats[window]
                    stats["n"] += 1
                    stats["hits"] += int((probability >= 0.5) == (target == 1))

        if not can_validate:
            # Sem bloco de teste independente, nenhuma influência estatística é promovida.
            shadow.digit_analyst.reset_validation_window()
        digit_analyst_oos = shadow.digit_analyst.performance_snapshot()
        test_n = len(oos_rows)
        intelligence_oos = build_intelligence_report(oos_rows)
        directional_accuracy = _mean([float(r["direction_hit"]) for r in oos_rows]) if oos_rows else None
        decisive = [r for r in oos_rows if r["decision"] in ("EVEN", "ODD")]
        decisive_n = len(decisive)
        decisive_hits = sum(int(r["decision_hit"] or 0) for r in decisive)
        decisive_accuracy = decisive_hits / decisive_n if decisive_n else None
        if not can_validate:
            reason = (
                "Histórico curto para separar treino e teste temporal; são necessários "
                f"mais de {MIN_HISTORY_CONTEXT + TIME_MACHINE_MIN_TRAIN_FEEDBACK} ticks. "
                "Isso não bloqueia as previsões nem as entradas DEMO."
            )
        elif not oos_rows:
            reason = "Replay temporal concluído sem previsões OOS suficientes para exibir métricas."
        else:
            reason = (
                f"Replay temporal concluído com {test_n} previsões fora da amostra e "
                f"{decisive_n} decisões 4/6. A Máquina do Tempo é diagnóstica e não bloqueia entradas."
            )
        # 'passed' indica apenas que o replay diagnóstico foi executado, não
        # uma aprovação estatística nem uma autorização de negociação.
        passed = bool(can_validate and test_n > 0)
        per_agent = {}
        for window, stats in agent_stats.items():
            n = int(stats["n"])
            per_agent[str(window)] = {
                "samples": n,
                "accuracy": stats["hits"] / n if n else None,
            }
        report = {
            "status": "ANALYZED" if passed else "PARTIAL",
            "passed": passed,
            "method": "walk_forward_prequential",
            "historical_ticks": len(full_history),
            "replay_ticks": total,
            "training_ticks": split if can_validate else total,
            "test_forecasts": test_n,
            "test_accuracy": directional_accuracy,
            "decisive_forecasts": decisive_n,
            "decisive_hits": decisive_hits,
            "decisive_accuracy": decisive_accuracy,
            "agents": per_agent,
            "digit_analyst": digit_analyst_oos,
            "intelligence": intelligence_oos,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "adopted_as_initial_training": bool(adopt and total >= MIN_HISTORY_CONTEXT),
            "reason": reason,
        }
        if adopt:
            self._adopt_initial_training(shadow, full_history)
        return report

    def _refresh_live_validation(self) -> None:
        """Atualiza métricas descritivas desde o primeiro resultado resolvido."""
        rows = list(self.ensemble_rolling)
        if not rows:
            return
        probability_rows = [
            row for row in rows
            if _is_finite_number(row.get("p_even"))
            and row.get("actual_parity") in ("EVEN", "ODD")
        ]
        decisive = [
            row for row in rows
            if row.get("decision") in ("EVEN", "ODD")
            and _is_finite_number(row.get("decision_hit"))
        ]
        actual_hits = [
            1.0 if ((float(row["p_even"]) >= 0.5) == (row["actual_parity"] == "EVEN")) else 0.0
            for row in probability_rows
        ]
        test_accuracy = _mean(actual_hits) if actual_hits else None
        decisive_n = len(decisive)
        decisive_hits = sum(int(float(row["decision_hit"])) for row in decisive)
        decisive_accuracy = decisive_hits / decisive_n if decisive_n else None
        test_n = len(probability_rows)
        reason = (
            f"Monitoramento ativo: {test_n} previsões resolvidas e {decisive_n} decisões 4/6. "
            "A Máquina do Tempo é apenas diagnóstica e não bloqueia entradas."
        )
        previous = {
            key: value
            for key, value in (self.time_machine_report or {}).items()
            if key not in {
                "test_brier", "wilson_lower_95",
                "minimum_test_forecasts", "minimum_decisive_forecasts",
            }
        }
        self.time_machine_report = {
            **previous,
            "status": "MONITORING",
            # 'passed' significa que o monitor está ativo, não aprovação estatística.
            "passed": True,
            "validates_active_model": True,
            "validation_scope": "live_prequential_active_model",
            "method": "live_prequential_monitor",
            "test_forecasts": test_n,
            "test_accuracy": test_accuracy,
            "decisive_forecasts": decisive_n,
            "decisive_hits": decisive_hits,
            "decisive_accuracy": decisive_accuracy,
            "reason": reason,
            "monitor_updated_at": time.time(),
        }

    def _module_predictions(self) -> list[dict[str, Any]]:
        history = list(self.history)
        outputs: list[dict[str, Any]] = []
        for window in WINDOWS:
            model = self.models[window]
            minimum_history = min(window, MIN_HISTORY_CONTEXT)
            if len(history) < minimum_history:
                outputs.append({
                    "window": window, "ready": False, "p_even": 0.5,
                    "p_odd": 0.5, "vote": "NEUTRAL", "samples": model.n,
                    "accuracy": None, "brier": None, "ensemble_weight": 0.0,
                    "specialization": WINDOW_PROFILES[window]["name"],
                    "feature_scales": list(WINDOW_PROFILES[window]["scales"]),
                    "legacy_metrics": self.legacy_model_metrics.get(str(window)),
                })
                model.pending = None
                continue

            features = _feature_vector(history, window)
            raw_probability, _ = model.forward(features)
            # Shrinkage: reduz probabilidades extremas ate haver feedback suficiente.
            shrink = min(1.0, model.n / float(MIN_EVALUATIONS))
            p_even = 0.5 + (raw_probability - 0.5) * shrink
            if not math.isfinite(p_even) or not 0.0 <= p_even <= 1.0:
                raise ArithmeticError("Probabilidade da janela invalida.")
            model.pending = {"features": features, "p_even": p_even}
            vote = "EVEN" if p_even > 0.5 else "ODD" if p_even < 0.5 else "NEUTRAL"
            metrics = model.recent_metrics()
            outputs.append({
                "window": window,
                "ready": True,
                "p_even": p_even,
                "p_odd": 1.0 - p_even,
                "vote": vote,
                "samples": model.n,
                "recent_n": metrics["recent_n"],
                # Campo padrao e sempre a metrica movel recente; acumulado fica separado.
                "accuracy": metrics["accuracy"],
                "brier": metrics["brier"],
                "recent_accuracy": metrics["accuracy"],
                "recent_brier": metrics["brier"],
                "lifetime_accuracy": (model.correct / model.n) if model.n else None,
                "ensemble_weight": 0.0,
                "specialization": WINDOW_PROFILES[window]["name"],
                "feature_scales": list(WINDOW_PROFILES[window]["scales"]),
                "legacy_metrics": self.legacy_model_metrics.get(str(window)),
            })
        return outputs

    @staticmethod
    def _counter_view(features: list[float]) -> list[float]:
        """Visao alternativa: inverte sinais direcionais sem alterar o rotulo real."""
        transformed = list(features)
        for index in (1, 2, 3, 7, 8, 9, 10, 13, 18):
            transformed[index] = -transformed[index]
        return transformed

    @staticmethod
    def _quorum_signal(active: list[dict[str, Any]]) -> dict[str, Any]:
        """Mede o consenso dos seis agentes principais sem dar pesos individuais."""
        denominator = len(WINDOWS)
        probabilities = sorted(
            float(item["p_even"])
            for item in active
            if item.get("ready") is True
            and _is_finite_number(item.get("p_even"))
            and 0.0 <= float(item["p_even"]) <= 1.0
        )
        votes_even = sum(1 for item in active if item.get("vote") == "EVEN")
        votes_odd = sum(1 for item in active if item.get("vote") == "ODD")
        votes_neutral = max(0, len(active) - votes_even - votes_odd)
        required = MAJORITY_VOTES_REQUIRED

        if votes_even >= required:
            candidate = "EVEN"
            selected_votes = votes_even
        elif votes_odd >= required:
            candidate = "ODD"
            selected_votes = votes_odd
        else:
            candidate = "WAIT"
            selected_votes = max(votes_even, votes_odd)

        median_probability = None
        mean_probability = None
        median_absolute_deviation = None
        if probabilities:
            middle = len(probabilities) // 2
            median_probability = (
                probabilities[middle]
                if len(probabilities) % 2
                else (probabilities[middle - 1] + probabilities[middle]) / 2.0
            )
            mean_probability = math.fsum(probabilities) / len(probabilities)
            deviations = sorted(abs(value - median_probability) for value in probabilities)
            deviation_middle = len(deviations) // 2
            median_absolute_deviation = (
                deviations[deviation_middle]
                if len(deviations) % 2
                else (deviations[deviation_middle - 1] + deviations[deviation_middle]) / 2.0
            )

        aligned_median_margin = None
        robust_probability_support = 0.0
        if candidate == "EVEN" and median_probability is not None:
            aligned_median_margin = median_probability - 0.5
            robust_probability_support = min(1.0, max(0.0, aligned_median_margin * 2.0))
            if aligned_median_margin <= 0.0:
                candidate = "WAIT"
        elif candidate == "ODD" and median_probability is not None:
            aligned_median_margin = 0.5 - median_probability
            robust_probability_support = min(1.0, max(0.0, aligned_median_margin * 2.0))
            if aligned_median_margin <= 0.0:
                candidate = "WAIT"

        selected_votes = (
            votes_even if candidate == "EVEN"
            else votes_odd if candidate == "ODD"
            else max(votes_even, votes_odd)
        )
        vote_share = selected_votes / denominator
        consensus_index = (
            100.0 * (0.70 * vote_share + 0.30 * robust_probability_support)
            if candidate in ("EVEN", "ODD") else None
        )
        if candidate == "WAIT":
            consensus_level = "NO_QUORUM"
        elif selected_votes == denominator:
            consensus_level = "UNANIMOUS"
        elif selected_votes >= denominator - 1:
            consensus_level = "SUPERMAJORITY"
        else:
            consensus_level = "MINIMUM_QUORUM"

        return {
            "decision": candidate,
            "votes_even": votes_even,
            "votes_odd": votes_odd,
            "votes_neutral": votes_neutral,
            "votes_required": required,
            "active_core_agents": len(probabilities),
            "expected_core_agents": denominator,
            "unavailable_core_agents": max(0, denominator - len(probabilities)),
            "selected_votes": selected_votes,
            "vote_share_of_six": vote_share,
            "vote_margin_of_six": (votes_even - votes_odd) / denominator,
            "median_p_even": median_probability,
            "mean_p_even": mean_probability,
            "aligned_median_margin": aligned_median_margin,
            "median_absolute_deviation": median_absolute_deviation,
            "robust_probability_support": robust_probability_support,
            "consensus_index": consensus_index,
            "consensus_level": consensus_level,
            "index_is_probability": False,
            "decision_basis": "equal_agent_votes_4_of_6_with_median_probability_confirmation",
        }

    @staticmethod
    def _compare_shadow_groups(direction: dict[str, Any], counter: dict[str, Any]) -> dict[str, Any]:
        """Compara alinhamento entre grupos; empate de margens nao significa discordancia."""
        direction_edge = int(direction.get("votes_even", 0)) - int(direction.get("votes_odd", 0))
        counter_edge = int(counter.get("votes_even", 0)) - int(counter.get("votes_odd", 0))
        direction_side = "EVEN" if direction_edge > 0 else "ODD" if direction_edge < 0 else "NEUTRAL"
        counter_side = "EVEN" if counter_edge > 0 else "ODD" if counter_edge < 0 else "NEUTRAL"
        active = int(direction.get("active", 0)) + int(counter.get("active", 0))
        if direction_side == counter_side and direction_side in ("EVEN", "ODD"):
            alignment = "CONVERGENT"
            consensus = direction_side
            agreement_votes = (
                int(direction.get("votes_even", 0)) + int(counter.get("votes_even", 0))
                if consensus == "EVEN"
                else int(direction.get("votes_odd", 0)) + int(counter.get("votes_odd", 0))
            )
        elif direction_side == "NEUTRAL" and counter_side == "NEUTRAL":
            alignment, consensus, agreement_votes = "NEUTRAL", "WAIT", 0
        else:
            alignment, consensus, agreement_votes = "DIVERGENT", "MIXED", 0
        return {
            "direction_edge": direction_edge,
            "counter_edge": counter_edge,
            "edge_gap": direction_edge - counter_edge,
            "direction_side": direction_side,
            "counter_side": counter_side,
            "alignment": alignment,
            "consensus": consensus,
            "agreement_votes": agreement_votes,
            "compared_votes": active,
            "agreement_pct": agreement_votes / active if active else None,
            "diagnostic_only": True,
        }

    def _shadow_predictions(self) -> dict[str, Any]:
        if not self.shadow_models:
            empty = {"agents": [], "active": 0, "votes_even": 0, "votes_odd": 0, "votes_neutral": 0, "mean_p_even": 0.5}
            return {
                "direction": dict(empty),
                "counter": dict(empty),
                "comparison": {
                    "direction_edge": 0, "counter_edge": 0, "edge_gap": 0,
                    "direction_side": "NEUTRAL", "counter_side": "NEUTRAL",
                    "alignment": "NEUTRAL", "consensus": "WAIT",
                    "agreement_votes": 0, "compared_votes": 0,
                    "agreement_pct": None, "diagnostic_only": True, "disabled": True,
                },
            }
        groups: dict[str, Any] = {}
        history = list(self.history)
        for group_name, models in self.shadow_models.items():
            rows = []
            for window in WINDOWS:
                model = models[window]
                if len(history) < min(window, MIN_HISTORY_CONTEXT):
                    model.pending = None
                    rows.append({
                        "window": window, "ready": False, "vote": "NEUTRAL",
                        "p_even": 0.5, "samples": model.n,
                        "accuracy": None, "brier": None, "recent_n": 0,
                    })
                    continue
                try:
                    base_features = _feature_vector(history, window)
                    features = self._counter_view(base_features) if group_name == "counter" else base_features
                    raw_probability, _ = model.forward(features)
                    shrink = min(1.0, model.n / float(MIN_EVALUATIONS))
                    p_even = 0.5 + (raw_probability - 0.5) * shrink
                    if not math.isfinite(p_even) or not 0.0 <= p_even <= 1.0:
                        raise ArithmeticError("Probabilidade de agente sombra invalida.")
                    model.pending = {"features": features, "p_even": p_even}
                    vote = "EVEN" if p_even > 0.5 else "ODD" if p_even < 0.5 else "NEUTRAL"
                    metrics = model.recent_metrics()
                    rows.append({
                        "window": window, "ready": True, "vote": vote,
                        "p_even": p_even, "samples": model.n,
                        "accuracy": metrics["accuracy"], "brier": metrics["brier"],
                        "recent_n": metrics["recent_n"], "status": "OK",
                    })
                except (ArithmeticError, OverflowError, ValueError, TypeError):
                    # Um erro na camada sombra jamais deve derrubar a previsão principal.
                    model.pending = None
                    rows.append({
                        "window": window, "ready": False, "vote": "NEUTRAL",
                        "p_even": 0.5, "samples": model.n,
                        "accuracy": None, "brier": None, "recent_n": 0,
                        "status": "SHADOW_ERROR",
                    })
            active = [row for row in rows if row["ready"]]
            votes_even = sum(row["vote"] == "EVEN" for row in active)
            votes_odd = sum(row["vote"] == "ODD" for row in active)
            groups[group_name] = {
                "agents": rows, "active": len(active),
                "votes_even": votes_even, "votes_odd": votes_odd,
                "votes_neutral": len(active) - votes_even - votes_odd,
                "mean_p_even": _mean([float(row["p_even"]) for row in active]) if active else 0.5,
            }
        direction = groups["direction"]
        counter = groups["counter"]
        groups["comparison"] = self._compare_shadow_groups(direction, counter)
        return groups

    def _ensemble_weights(self, active: list[dict[str, Any]]) -> list[float]:
        """Usa pesos iguais no modelo-base até existir evidência OOS para um desafiante."""
        if not active:
            return []
        # Nenhum agente recebe vantagem por complexidade, quantidade de parâmetros
        # ou uma sequência curta de acertos. A reponderação individual permanece
        # isolada no Challenger, avaliado em previsões pareadas e cronológicas:
        # mínimo de 250 resultados e limite inferior Newey-West HAC acima da margem.
        equal_weight = 1.0 / len(active)
        return [equal_weight for _ in active]

    def _build_bandit_context(
        self, modules: list[dict[str, Any]], shadow: dict[str, Any],
        base_probability: float, direction_mean: float, counter_mean: float,
        direction_edge: float, counter_edge: float,
    ) -> list[float]:
        module_probs = {
            int(item["window"]): float(item["p_even"])
            for item in modules if item.get("ready")
        }
        context = [2.0 * module_probs.get(w, 0.5) - 1.0 for w in WINDOWS]
        for group_name in ("direction", "counter"):
            group = shadow.get(group_name, {})
            by_window = {
                int(item["window"]): float(item["p_even"])
                for item in group.get("agents", [])
                if item.get("ready") and _is_finite_number(item.get("p_even"))
            }
            context.extend(2.0 * by_window.get(w, 0.5) - 1.0 for w in WINDOWS)
        context.extend([
            2.0 * base_probability - 1.0,
            2.0 * direction_mean - 1.0,
            2.0 * counter_mean - 1.0,
            max(-1.0, min(1.0, direction_edge / 6.0)),
            max(-1.0, min(1.0, counter_edge / 6.0)),
            max(-1.0, min(1.0, (direction_mean - counter_mean) * 2.0)),
        ])
        if len(context) != ContextualBandit.CONTEXT_SIZE:
            raise ArithmeticError("Dimensao inesperada do contexto de reforco.")
        return context

    def _predict_ensemble(
        self,
        modules: list[dict[str, Any]],
        shadow: dict[str, Any] | None = None,
        *,
        seq: int | None = None,
    ) -> dict[str, Any]:
        shadow = shadow or {}
        active = [item for item in modules if item["ready"]]
        if not active:
            self.council.pending = None
            return {
                "p_even": 0.5, "p_odd": 0.5, "confidence": 0.5,
                "active_windows": 0, "full_ensemble": False,
                "weights": {}, "decision": "WAIT",
                "votes_even": 0, "votes_odd": 0, "votes_neutral": 0,
                "votes_required": MAJORITY_VOTES_REQUIRED,
                "vote_agreement": 0.0, "decision_probability": None,
                "council_p_even": 0.5, "council_weight": 0.0,
                "bandit": self.contextual_bandit.metrics(),
                "digit_analyst": self.digit_analyst.analyze(list(self.history), tick_gaps=self.tick_gaps),
            }

        # Mantém o relatório de correlação como diagnóstico; ele não altera os pesos.
        report = self.correlation_report()
        quorum = self._quorum_signal(active)
        weights = self._ensemble_weights(active)
        for item, weight in zip(active, weights):
            item["ensemble_weight"] = weight
        base_mean_probability = math.fsum(
            item["p_even"] * weight for item, weight in zip(active, weights)
        )
        # Modelo-base robusto: mediana dos seis agentes, não média sensível
        # a duas probabilidades extremas. A média é mantida como diagnóstico.
        median_probability = quorum.get("median_p_even")
        base_probability = (
            float(median_probability)
            if _is_finite_number(median_probability)
            else base_mean_probability
        )
        if not math.isfinite(base_probability) or not 0.0 <= base_probability <= 1.0:
            raise ArithmeticError("Saida mediana do modelo-base invalida.")
        candidate = str(quorum["decision"])

        council_probability = 0.5
        council_weight = 0.0
        if len(active) == len(WINDOWS):
            council_features = CouncilMeta.features_from_modules(active)
            council_probability = self.council.forward(council_features)
            # O Conselho ganha influencia gradualmente conforme recebe feedback
            # prequential. Nao pode dominar o ensemble com uma amostra curta.
            council_weight = min(0.35, (self.council.n / float(MIN_EVALUATIONS)) * 0.35)
            self.council.pending = {"features": council_features, "p_even": council_probability}
        else:
            self.council.pending = None
        direction_group = shadow.get("direction", {})
        counter_group = shadow.get("counter", {})
        direction_mean = float(direction_group.get("mean_p_even", 0.5))
        counter_mean = float(counter_group.get("mean_p_even", 0.5))
        direction_active = int(direction_group.get("active", 0))
        counter_active = int(counter_group.get("active", 0))
        # Os seis originais mantem 60% do ensemble; cada grupo novo recebe 20%.
        # Se um grupo nao estiver disponivel, os pesos sao renormalizados.
        components = [(base_probability, 0.60)]
        if direction_active:
            components.append((direction_mean, 0.20))
        if counter_active:
            components.append((counter_mean, 0.20))
        component_weight = math.fsum(weight for _, weight in components)
        combined_agents_probability = math.fsum(value * weight for value, weight in components) / component_weight

        # Professor Einstein audita os 18 agentes neurais originais e também
        # o Digit Statistician como especialista diagnóstico independente.
        # O especialista recebe feedback, mas não entra nos pesos nem no quorum 4/6.
        agent_predictions: list[dict[str, Any]] = []
        for item in active:
            agent_predictions.append({
                "agent_id": f"core:{int(item['window'])}",
                "group": "core",
                "window": int(item["window"]),
                "p_even": float(item["p_even"]),
                "vote": str(item.get("vote", "NEUTRAL")),
                "ensemble_weight": float(item.get("ensemble_weight", 0.0)),
            })
        for group_name in ("direction", "counter"):
            for item in shadow.get(group_name, {}).get("agents", []):
                if item.get("ready") and _is_finite_number(item.get("p_even")):
                    agent_predictions.append({
                        "agent_id": f"{group_name}:{int(item['window'])}",
                        "group": group_name,
                        "window": int(item["window"]),
                        "p_even": float(item["p_even"]),
                        "vote": str(item.get("vote", "NEUTRAL")),
                    })
        # O especialista estatístico lê o histórico completo já observado.
        # Sua previsão é anexada para feedback, mas fica fora dos pesos do ensemble.
        digit_statistician = self.digit_statistician.analyze(list(self.history))
        self.digit_statistician_report = digit_statistician
        statistician_context_key = self._digit_statistician_context_key(
            self.symbol, digit_statistician
        )
        digit_statistician["context_key"] = statistician_context_key
        self.auditor.last_digit_statistician = dict(digit_statistician)
        statistician_agent = {
            **digit_statistician.get("agent_prediction", {}),
            "context_key": statistician_context_key,
        }
        # O contexto que determina pesos do Challenger continua usando somente
        # os mesmos 18 agentes existentes; o estatístico ganha contexto próprio.
        context_key = self.auditor.context_key(
            self.symbol, list(self.history), agent_predictions
        )
        agent_predictions.append(statistician_agent)
        self.auditor.last_context_key = context_key

        # RIA aplica multiplicadores aprendidos apenas com resultados sucessores
        # já observados. O Digit Statistician continua fora dos 18 votantes.
        ria_adaptation_error: str | None = None
        operation_weight_error: str | None = None
        operation_agent_weight_multipliers = {
            f"{group}:{window}": 1.0
            for group in ("core", "direction", "counter")
            for window in WINDOWS
        }
        try:
            # O regime é atualizado com o tick recém-chegado antes de aplicar
            # os pesos à previsão do sucessor, sem contar a mudança duas vezes.
            self.regime_intelligence.prepare_regime(
                int(seq if seq is not None else self.last_seq + 1),
                list(self.history),
                agent_predictions,
                base_probability,
            )
            ria_agent_weight_multipliers = self.regime_intelligence.adaptive_agent_weight_map(
                agent_predictions
            )
            try:
                candidate_operation_weights = self.auditor.operation_weight_multipliers()
                if any(
                    not _is_finite_number(value) or not 0.85 <= float(value) <= 1.15
                    for value in candidate_operation_weights.values()
                ):
                    raise ArithmeticError("Peso operacional fora do intervalo.")
                operation_agent_weight_multipliers = candidate_operation_weights
            except Exception as operation_error:
                operation_weight_error = f"{type(operation_error).__name__}: {operation_error}"[:160]
            # Combina feedback de regime/tick com resultados liquidados de operações,
            # mas normaliza cada grupo para média 1 e mantém limites conservadores.
            combined_raw = {}
            for group_name in ("core", "direction", "counter"):
                identifiers = [f"{group_name}:{window}" for window in WINDOWS]
                for agent_id in identifiers:
                    combined_raw[agent_id] = (
                        float(ria_agent_weight_multipliers.get(agent_id, 1.0))
                        * float(operation_agent_weight_multipliers.get(agent_id, 1.0))
                    )
                group_mean = math.fsum(combined_raw[item] for item in identifiers) / len(identifiers)
                if not math.isfinite(group_mean) or group_mean <= 0.0:
                    raise ArithmeticError("Média de pesos combinados inválida.")
                normalized = {item: combined_raw[item] / group_mean for item in identifiers}
                low_scale, high_scale = 0.0, 4.0
                for _ in range(70):
                    scale = (low_scale + high_scale) / 2.0
                    mean_after_clip = math.fsum(
                        max(0.65, min(1.35, normalized[item] * scale))
                        for item in identifiers
                    ) / len(identifiers)
                    if mean_after_clip < 1.0:
                        low_scale = scale
                    else:
                        high_scale = scale
                scale = (low_scale + high_scale) / 2.0
                group_weights = {
                    item: max(0.65, min(1.35, normalized[item] * scale))
                    for item in identifiers
                }
                if abs(math.fsum(group_weights.values()) / len(group_weights) - 1.0) > 1e-10:
                    group_weights = {item: 1.0 for item in identifiers}
                ria_agent_weight_multipliers.update(group_weights)
            if any(
                not _is_finite_number(value) or not 0.65 <= float(value) <= 1.35
                for value in ria_agent_weight_multipliers.values()
            ):
                raise ArithmeticError("Multiplicador adaptativo combinado fora do intervalo.")
        except Exception as ria_error:
            ria_adaptation_error = f"{type(ria_error).__name__}: {ria_error}"[:160]
            ria_agent_weight_multipliers = {
                f"{group}:{window}": 1.0
                for group in ("core", "direction", "counter")
                for window in WINDOWS
            }
        for agent_row in agent_predictions:
            agent_id = str(agent_row.get("agent_id", ""))
            if agent_id in ria_agent_weight_multipliers:
                agent_row["ria_weight_multiplier"] = float(
                    ria_agent_weight_multipliers[agent_id]
                )

        core_raw_weights = [
            base_weight
            * self.auditor.reliability_weight(f"core:{int(item['window'])}", context_key)
            * ria_agent_weight_multipliers.get(f"core:{int(item['window'])}", 1.0)
            for item, base_weight in zip(active, weights)
        ]
        core_total = math.fsum(core_raw_weights)
        if not math.isfinite(core_total) or core_total <= 0:
            raise ArithmeticError("Peso experimental dos agentes principais invalido.")
        core_teacher_weights = [value / core_total for value in core_raw_weights]
        challenger_core_probability = math.fsum(
            float(item["p_even"]) * weight
            for item, weight in zip(active, core_teacher_weights)
        )
        challenger_direction, direction_teacher_weights = self.auditor.weighted_probability(
            agent_predictions, "direction", context_key,
            weight_multipliers=ria_agent_weight_multipliers,
        )
        challenger_counter, counter_teacher_weights = self.auditor.weighted_probability(
            agent_predictions, "counter", context_key,
            weight_multipliers=ria_agent_weight_multipliers,
        )
        challenger_components = [(challenger_core_probability, 0.60)]
        if direction_active:
            challenger_components.append((challenger_direction, 0.20))
        if counter_active:
            challenger_components.append((challenger_counter, 0.20))
        challenger_component_total = math.fsum(weight for _, weight in challenger_components)
        challenger_agents_probability = math.fsum(
            value * weight for value, weight in challenger_components
        ) / challenger_component_total
        # O modelo-base permanece nos seis agentes originais com pesos iguais.
        # Os doze agentes sombra e o Conselho formam o Challenger e só ganham
        # influência depois de promoção OOS pareada contra esse baseline.
        baseline_p_even = base_probability
        challenger_raw_p_even = (
            (1.0 - council_weight) * challenger_agents_probability
            + council_weight * council_probability
        )
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in (baseline_p_even, challenger_raw_p_even)
        ):
            raise ArithmeticError("Probabilidade do Professor Einstein invalida.")
        challenger_alignment_guard = bool(
            (candidate == "EVEN" and challenger_raw_p_even < 0.5)
            or (candidate == "ODD" and challenger_raw_p_even > 0.5)
        )
        # O Challenger não pode contradizer a direção 4/6. Quando diverge,
        # usa-se a mediana dos seis principais e registra-se o fallback.
        challenger_p_even = (
            baseline_p_even if challenger_alignment_guard else challenger_raw_p_even
        )
        active_model = self.auditor.active_model
        selected_model_probability = (
            challenger_p_even if active_model == "challenger" else baseline_p_even
        )
        # O RIA altera a probabilidade combinada já nesta previsão. A política
        # usa somente estatísticas prequential resolvidas até o tick anterior.
        if ria_adaptation_error is None:
            try:
                ria_adaptation = self.regime_intelligence.adaptive_policy(
                    list(self.history),
                    agent_predictions,
                    selected_model_probability,
                    candidate,
                    agent_weight_multipliers=ria_agent_weight_multipliers,
                )
                ria_probability = float(ria_adaptation["adjusted_probability"])
                if not _is_finite_number(ria_probability) or not 0.0 <= ria_probability <= 1.0:
                    raise ArithmeticError("Probabilidade adaptativa RIA inválida.")
                ria_adaptation["operation_weight_multipliers"] = operation_agent_weight_multipliers
                ria_adaptation["operation_weight_error"] = operation_weight_error
                ria_adaptation["settled_operation_feedback_contracts"] = self.auditor.operation_feedback_scored_total
                ria_adaptation["operation_feedback_processed_contracts"] = self.auditor.operation_feedback_total
                ria_adaptation["operation_feedback_samples"] = sum(
                    int(stats.get("n", 0) or 0)
                    for stats in self.auditor.trade_agent_stats.values()
                )
            except Exception as ria_error:
                ria_adaptation_error = f"{type(ria_error).__name__}: {ria_error}"[:160]
        if ria_adaptation_error is not None:
            ria_probability = float(selected_model_probability)
            ria_adaptation = {
                "enabled": False,
                "status": "RIA_ERROR",
                "decision_effect": "DIAGNOSTIC_ONLY",
                "prequential_only": True,
                "resolved_samples": int(self.regime_intelligence.total_resolved),
                "base_probability": float(selected_model_probability),
                "adjusted_probability": float(selected_model_probability),
                "agent_weight_multipliers": dict(ria_agent_weight_multipliers),
                "layer_weights": {},
                "overlay_strength": 0.0,
                "direction_locked_to_quorum": False,
                "quorum_direction": candidate,
                "last_error": ria_adaptation_error,
            }
        p_even = ria_probability
        # O analista estatístico continua contribuindo, mas não pode contrariar
        # a direção aprovada pelo quórum nem apagar a influência do RIA.
        digit_analysis = self.digit_analyst.stage_forecast(
            p_even, list(self.history), tick_gaps=self.tick_gaps
        )
        p_even = float(digit_analysis["forecast"]["combined_p_even"])
        digit_analyst_direction_guard = bool(
            (candidate == "EVEN" and p_even < 0.5)
            or (candidate == "ODD" and p_even > 0.5)
        )
        if digit_analyst_direction_guard:
            # O especialista pode ajustar a confiança, nunca contrariar o lado 4/6.
            p_even = ria_probability
            digit_analysis["forecast"]["combined_p_even"] = p_even
            if isinstance(self.digit_analyst.pending_forecast, dict):
                self.digit_analyst.pending_forecast["combined_p_even"] = p_even
        p_odd = 1.0 - p_even
        if abs((p_even + p_odd) - 1.0) > 1e-12:
            raise ArithmeticError("A soma das probabilidades nao e igual a 1.")

        votes_even = int(quorum["votes_even"])
        votes_odd = int(quorum["votes_odd"])
        votes_neutral = int(quorum["votes_neutral"])
        candidate = str(quorum["decision"])
        selected_votes = int(quorum["selected_votes"])

        direction_edge = int(direction_group.get("votes_even", 0)) - int(direction_group.get("votes_odd", 0))
        counter_edge = int(counter_group.get("votes_even", 0)) - int(counter_group.get("votes_odd", 0))
        rl_context = self._build_bandit_context(
            modules, shadow, base_probability, direction_mean, counter_mean,
            direction_edge, counter_edge,
        )
        bandit_values = self.contextual_bandit.values(rl_context)
        bandit_trained = self.contextual_bandit.n >= ContextualBandit.MIN_SAMPLES
        diagnostic_recommendation = (
            max(bandit_values, key=bandit_values.get) if bandit_trained else "WARMUP"
        )

        # O bandido aprende e reporta valores contrafactuais, mas nao tem
        # autoridade para vetar nem mudar uma direcao aprovada pelo quorum.
        decision = candidate
        decision_probability = p_even if decision == "EVEN" else p_odd if decision == "ODD" else None

        return {
            "p_even": p_even,
            "p_odd": p_odd,
            "confidence": max(p_even, p_odd),
            "decision": decision,
            "votes_even": votes_even,
            "votes_odd": votes_odd,
            "votes_neutral": votes_neutral,
            "votes_required": MAJORITY_VOTES_REQUIRED,
            "vote_agreement": float(quorum["vote_share_of_six"]),
            "quorum": quorum,
            "quorum_consensus_index": quorum["consensus_index"],
            "quorum_consensus_level": quorum["consensus_level"],
            "decision_probability": decision_probability,
            "base_probability_even": base_probability,
            "base_mean_probability_even": base_mean_probability,
            "core_median_probability_even": base_probability,
            "challenger_raw_p_even": challenger_raw_p_even,
            "challenger_alignment_guard": challenger_alignment_guard,
            "digit_analyst_direction_guard": digit_analyst_direction_guard,
            "council_p_even": council_probability,
            "council_weight": council_weight,
            "council_samples": self.council.n,
            "active_windows": len(active),
            "full_ensemble": len(active) == len(WINDOWS),
            "weights": {str(item["window"]): weight for item, weight in zip(active, weights)},
            "correlation_adjustment": bool(report.get("sample_count", 0) >= MIN_CORRELATION_SAMPLES),
            "base_probability_even": base_probability,
            "direction_probability_even": direction_mean,
            "counter_probability_even": counter_mean,
            "combined_agents_probability_even": combined_agents_probability,
            "regime_adaptation": ria_adaptation,
            "regime_adaptation_error": ria_adaptation_error,
            "professor": {
                "context_key": context_key,
                "regime_adaptation": ria_adaptation,
                "ria_agent_weight_multipliers": ria_agent_weight_multipliers,
                "baseline_p_even": baseline_p_even,
                "challenger_p_even": challenger_p_even,
                "active_model": active_model,
                "agent_predictions": agent_predictions,
                "agent_weights": {
                    **{
                        f"core:{int(item['window'])}": core_teacher_weights[index]
                        for index, item in enumerate(active)
                    },
                    **{
                        f"direction:{int(item['window'])}": direction_teacher_weights.get(
                            f"direction:{int(item['window'])}", 0.0
                        )
                        for item in shadow.get("direction", {}).get("agents", [])
                    },
                    **counter_teacher_weights,
                },
            },
            "shadow_active": direction_active + counter_active,
            "rl_trainable": len(active) == len(WINDOWS) and direction_active == len(WINDOWS) and counter_active == len(WINDOWS),
            "bandit": {
                **self.contextual_bandit.metrics(rl_context),
                "q_even": bandit_values["EVEN"],
                "q_odd": bandit_values["ODD"],
                "q_wait": bandit_values["WAIT"],
                "candidate": candidate,
                "decision": candidate,
                "diagnostic_recommendation": diagnostic_recommendation,
                "can_override_quorum": False,
                "veto_reason": None,
            },
            "rl_context": rl_context,
            "digit_analyst": digit_analysis,
            "digit_statistician": digit_statistician,
        }

    def correlation_report(self) -> dict[str, Any]:
        # A matriz é diagnóstica e também ajusta parcialmente os pesos do ensemble.
        # Recalculá-la em todo tick adiciona trabalho desnecessário ao caminho da ordem.
        # O cache é renovado a cada 10 resultados avaliados, mantendo a tendência atual.
        refresh_due = (
            self._correlation_last_refresh_n < 0
            or self.ensemble_n - self._correlation_last_refresh_n >= CORRELATION_REFRESH_EVERY
        )
        if self._correlation_dirty and refresh_due:
            self._correlation_cache = _matrix_report(list(self.ensemble_rolling)[-ROLLING_SIZE:])
            self._correlation_last_refresh_n = self.ensemble_n
            self._correlation_dirty = False
        return self._correlation_cache

    def _record_previous_outcome(self, digit: int, *, current_seq: int | None = None) -> dict[str, Any] | None:
        # Cada camada do RIA só recebe o rótulo após o sucessor exato da previsão congelada;
        # os pesos da previsão seguinte passam a refletir esse feedback já resolvido.
        regime_resolution = None
        if current_seq is not None:
            try:
                regime_resolution = self.regime_intelligence.resolve_pending(
                    int(current_seq), int(digit)
                )
                if regime_resolution is not None:
                    self.auditor.last_regime_feedback = self.regime_intelligence.snapshot()
            except Exception:
                # O Sentinela e observador; uma falha nunca interrompe o treino
                # dos 18 agentes, o cálculo do ensemble ou o tick principal.
                self.regime_intelligence.discard_pending("RIA_RESOLUTION_ERROR")
        # O rótulo só é revelado após a previsão; a Arena exige o tick sucessor exato.
        self.digit_analyst.resolve(int(digit))
        try:
            arena_resolution = (
                self.prequential_arena.resolve(int(current_seq), int(digit))
                if current_seq is not None else None
            )
        except Exception:
            # Uma falha na auditoria jamais interrompe o cálculo da previsão principal.
            self.prequential_arena.discard_pending("RESOLUTION_ERROR")
            arena_resolution = {"status": "ERROR", "reason": "ARENA_RESOLUTION_ERROR"}
        target = 1 if digit % 2 == 0 else 0
        resolved_forecast: dict[str, Any] | None = None
        for model in self.models.values():
            pending = model.pending
            if not pending:
                continue
            features = pending.get("features")
            p_even = float(pending.get("p_even"))
            if not isinstance(features, list) or len(features) != FEATURE_COUNT:
                raise ArithmeticError("Previsao pendente possui dimensao invalida.")
            if not all(_is_finite_number(v) for v in features) or not _is_finite_number(p_even):
                raise ArithmeticError("Previsao pendente contem valor nao finito.")
            model.record(p_even, target)
            model.train(features, target)
            model.pending = None

        # Feedback prequential independente: cada agente sombra recebe o mesmo
        # resultado real somente depois de sua previsao ter sido registrada.
        for group_name, group in self.shadow_models.items():
            for window, model in list(group.items()):
                pending = model.pending
                if not pending:
                    continue
                try:
                    features = pending.get("features")
                    p_even = float(pending.get("p_even"))
                    if not isinstance(features, list) or len(features) != FEATURE_COUNT:
                        raise ArithmeticError("Previsao pendente de agente sombra invalida.")
                    if not all(_is_finite_number(v) for v in features) or not _is_finite_number(p_even):
                        raise ArithmeticError("Saida pendente de agente sombra nao finita.")
                    model.record(p_even, target)
                    model.train(features, target)
                except (ArithmeticError, OverflowError, ValueError, TypeError, AttributeError):
                    # Reinicia apenas o agente sombra defeituoso; os seis agentes
                    # principais e o Conselho continuam seu ciclo normal.
                    group[window] = OnlineMLP(
                        window,
                        f"{self.client_id}:{self.symbol}:{window}:shadow-{group_name}-v1"
                    )
                finally:
                    model.pending = None

        if self.council.pending:
            pending_council = self.council.pending
            features = pending_council.get("features")
            council_probability = float(pending_council.get("p_even"))
            if not isinstance(features, list) or len(features) != COUNCIL_FEATURE_COUNT:
                raise ArithmeticError("Previsao pendente do Conselho Einstein possui dimensao invalida.")
            if not all(_is_finite_number(v) for v in features) or not _is_finite_number(council_probability):
                raise ArithmeticError("Previsao pendente do Conselho Einstein contem valor nao finito.")
            self.council.record(council_probability, target)
            self.council.train(features, target)
            self.council.pending = None

        if self.ensemble_pending:
            p_even = float(self.ensemble_pending["p_even"])
            predicted_side = str(self.ensemble_pending.get("prediction", ""))
            professor_audit = self.auditor.resolve(
                self.ensemble_pending, target == 1, int(digit)
            )
            actual_side = "EVEN" if target == 1 else "ODD"
            # Compatibilidade para a unica previsao que eventualmente ficou
            # pendente antes da atualizacao, quando ainda nao havia voto salvo.
            if predicted_side in ("EVEN", "ODD", "WAIT"):
                hit = int(predicted_side == actual_side)
            else:
                hit = int((p_even >= 0.5) == (target == 1))
            brier = (p_even - target) ** 2
            if not (math.isfinite(p_even) and 0 <= p_even <= 1 and math.isfinite(brier)):
                raise ArithmeticError("Feedback do ensemble invalido.")
            self.ensemble_n += 1
            self.ensemble_correct += hit
            rl_context = self.ensemble_pending.get("rl_context")
            # Treina apenas com contexto completo e comparavel: 6 originais + 12 adicionais.
            if isinstance(rl_context, list) and self.ensemble_pending.get("rl_trainable") is True:
                self.contextual_bandit.update(rl_context, target == 1)
            active_model = str(self.ensemble_pending.get("active_model", "baseline"))
            active_professor_probability = (
                self.ensemble_pending.get("challenger_p_even", p_even)
                if active_model == "challenger"
                else self.ensemble_pending.get("baseline_p_even", p_even)
            )
            digit_analyst_delta = (
                p_even - float(active_professor_probability)
                if _is_finite_number(active_professor_probability) else 0.0
            )
            self.ensemble_rolling.append({
                "hit": float(hit),
                "brier": float(brier),
                "p_even": p_even,
                "modules": list(self.ensemble_pending.get("modules", [])),
                "agent_predictions": list(self.ensemble_pending.get("agent_predictions", [])),
                "agent_weights": dict(self.ensemble_pending.get("agent_weights", {}))
                    if isinstance(self.ensemble_pending.get("agent_weights"), dict) else {},
                "council_p_even": self.ensemble_pending.get("council_p_even", 0.5),
                "council_weight": self.ensemble_pending.get("council_weight", 0.0),
                "baseline_p_even": self.ensemble_pending.get("baseline_p_even", p_even),
                "challenger_p_even": self.ensemble_pending.get("challenger_p_even", p_even),
                "active_model": active_model,
                "digit_analyst_delta": digit_analyst_delta,
                "actual_parity": "EVEN" if target == 1 else "ODD",
                "actual_digit": int(digit),
                "decision": predicted_side,
                "decision_hit": (float(int(predicted_side == actual_side)) if predicted_side in ("EVEN", "ODD") else None),
                "decision_probability": self.ensemble_pending.get("decision_probability"),
            })
            if predicted_side in ("EVEN", "ODD"):
                self.ev_evidence_rows.append({
                    "decision": predicted_side,
                    "prediction": predicted_side,
                    "decision_probability": self.ensemble_pending.get("decision_probability"),
                    "p_even": p_even,
                    "actual_parity": actual_side,
                    "brier": float(brier),
                    "created_at": time.time(),
                })
                self.ev_evidence_revision += 1
            self._correlation_dirty = True
            resolved_forecast = {
                **self.ensemble_pending,
                "actual_digit": int(digit),
                "actual_parity": "EVEN" if target == 1 else "ODD",
                "hit": bool(hit),
                "brier": float(brier),
                "resolved_at": time.time(),
                "status": "EVALUATED",
                "target_seq": int(current_seq) if current_seq is not None else int(self.ensemble_pending.get("seq", 0)) + 1,
                "professor_audit": professor_audit,
                "prequential_arena": arena_resolution,
            }
            self.ensemble_pending = None
        return resolved_forecast

    def _live_ev_reference(
        self,
        predicted_probability: float | None,
        predicted_decision: str,
    ) -> dict[str, Any]:
        evidence = self.ev_evidence_rows if self.ev_evidence_rows else self.ensemble_rolling
        probability_is_valid = (
            _is_finite_number(predicted_probability)
            and 0.5 <= float(predicted_probability) <= 1.0
        )
        cache_key = (
            str(predicted_decision),
            int(round(float(predicted_probability) * 200.0))
            if probability_is_valid else -1,
        )
        cached = self._ev_reference_cache.get(cache_key)
        if (
            cached
            and self.ev_evidence_revision - int(cached.get("revision", -1)) < EV_REFERENCE_REFRESH_EVERY
            and probability_is_valid
            and abs(float(predicted_probability) - float(cached.get("target_probability", -1.0))) <= 0.003
        ):
            reference = dict(cached["reference"])
            reference["cache_status"] = "HIT"
            reference["evidence_age_samples"] = self.ev_evidence_revision - int(cached["revision"])
        else:
            reference = expected_value_reference(
                list(evidence),
                predicted_probability,
                predicted_decision=predicted_decision,
                neighbors=EV_REFERENCE_NEIGHBORS,
                minimum_samples=EV_REFERENCE_MINIMUM_SAMPLES,
            )
            reference["cache_status"] = "REFRESHED"
            reference["evidence_age_samples"] = 0
            if probability_is_valid and predicted_decision in ("EVEN", "ODD"):
                self._ev_reference_cache[cache_key] = {
                    "revision": self.ev_evidence_revision,
                    "target_probability": float(predicted_probability),
                    "reference": dict(reference),
                }
        reference["archive_rows"] = len(evidence)
        reference["evidence_source"] = (
            self.ev_evidence_source if self.ev_evidence_rows
            else "active_session_rolling_fallback"
        )
        reference["architecture_version"] = ARCHITECTURE_VERSION
        return reference

    def _live_intelligence_report(
        self,
        *,
        current_probability: float | None,
        current_agents: list[dict[str, Any]],
        current_decision: str,
        p_even: float | None,
    ) -> dict[str, Any]:
        if not self.enable_intelligence_monitor:
            return {
                "status": "DEFERRED_REPLAY_DIAGNOSTIC",
                "ev_reference": {
                    "ready": False,
                    "reason": "O relatório completo é calculado uma vez ao concluir o bloco OOS.",
                    "samples": len(self.ensemble_rolling),
                },
                "supervisor": {
                    "improvement_claim_allowed": False,
                    "decision_effect": "DIAGNOSTIC_ONLY",
                },
            }

        refresh_due = (
            self._intelligence_cache is None
            or self.ensemble_n - self._intelligence_cache_ensemble_n
                >= INTELLIGENCE_DIAGNOSTICS_REFRESH_EVERY
        )
        if refresh_due:
            self._intelligence_cache = build_intelligence_report(
                list(self.ensemble_rolling),
                self.auditor.trade_history,
                current_probability=current_probability,
                current_agents=current_agents,
                current_decision=current_decision,
                p_even=p_even,
            )
            self._intelligence_cache_ensemble_n = self.ensemble_n
            self._intelligence_cache_updated_at = time.time()

        # Não se reutiliza a calibração de uma direção/confiança anterior:
        # somente os painéis diagnósticos caros ficam em cache.
        intelligence = dict(self._intelligence_cache or {})
        reference = self._live_ev_reference(current_probability, current_decision)
        intelligence["ev_reference"] = reference
        intelligence["uncertainty"] = uncertainty_report(
            current_agents,
            decision=current_decision,
            p_even=p_even,
        )
        report_status = (
            "EVIDENCE_READY_FOR_QUOTE_CHECK"
            if reference.get("ready") is True else "OBSERVATION_ONLY"
        )
        intelligence["status"] = report_status
        supervisor = dict(intelligence.get("supervisor") or {})
        supervisor["status"] = report_status
        supervisor["ev_gate_can_be_evaluated"] = reference.get("ready") is True
        supervisor["ev_evidence_source"] = reference.get("evidence_source")
        supervisor["ev_archive_rows"] = reference.get("archive_rows", 0)
        intelligence["supervisor"] = supervisor
        intelligence["diagnostics_updated_at"] = self._intelligence_cache_updated_at
        intelligence["ev_reference_updated_at"] = time.time()
        return intelligence

    def process_tick(
        self, seq: int, digit: int, *, allow_forecast: bool = True
    ) -> dict[str, Any]:
        if not 0 <= digit <= 9:
            raise ValueError("O digito precisa estar entre 0 e 9.")
        if seq <= self.last_seq:
            if seq == self.last_seq and self.last_response is not None:
                duplicate = dict(self.last_response)
                duplicate["duplicate"] = True
                return duplicate
            raise ValueError("Tick fora de ordem. Reenvie o historico para sincronizar o modelo.")
        sequence_gap = bool(self.last_seq and seq != self.last_seq + 1)
        if sequence_gap:
            self.tick_gaps += abs(seq - self.last_seq - 1)
            # Nunca pontuar previsões contra ticks que não são seus sucessores.
            self.prequential_arena.discard_pending("SEQUENCE_GAP")
            self.regime_intelligence.discard_pending("SEQUENCE_GAP")
            self.digit_analyst.clear_pending()
            for model in self.models.values():
                model.pending = None
            for group in self.shadow_models.values():
                for model in group.values():
                    model.pending = None
            self.council.pending = None
            self.ensemble_pending = None

        try:
            resolved_forecast = self._record_previous_outcome(digit, current_seq=int(seq))
            if self.enable_live_time_machine_monitor:
                self._refresh_live_validation()
            self.digit_analyst.observe_digit(int(digit), continuity=not sequence_gap)
            self.history.append(digit)
            modules = self._module_predictions()
            shadow = self._shadow_predictions()
            ensemble = self._predict_ensemble(modules, shadow, seq=int(seq))
            ensemble["shadow"] = shadow
            teacher_detail = ensemble.get("professor", {})
            live_agent_predictions = (
                teacher_detail.get("agent_predictions", [])
                if isinstance(teacher_detail, dict) else []
            )
            if allow_forecast:
                try:
                    regime_report = self.regime_intelligence.stage_forecast(
                        int(seq),
                        list(self.history),
                        live_agent_predictions,
                        float(ensemble.get("p_even", 0.5)),
                        str(ensemble.get("decision", "WAIT")),
                        applied_policy=ensemble.get("regime_adaptation"),
                    )
                except Exception as ria_error:
                    self.regime_intelligence.discard_pending("RIA_STAGE_ERROR")
                    regime_report = self.regime_intelligence.snapshot()
                    regime_report["status"] = "RIA_ERROR"
                    regime_report["last_error"] = str(ria_error)[:160]
                    regime_report["monitoring_active"] = True
                    regime_report["decision_effect"] = "DIAGNOSTIC_ONLY"
                    regime_report["influence_enabled"] = False
                    self.regime_intelligence.last_report = regime_report
            else:
                self.regime_intelligence.discard_pending("TICK_CADENCE_INVALID")
                regime_report = self.regime_intelligence.snapshot()
            agent_feedback = regime_report.get("agent_feedback", {})
            prequential_report = regime_report.get("prequential", {})
            regime_audit_snapshot = {
                key: regime_report.get(key)
                for key in (
                    "version", "status", "seq", "regime_id", "regime_number",
                    "regime_started_seq", "history_samples", "change_score",
                    "confidence", "shift_candidate_streak", "shift_metrics",
                    "decision_effect", "influence_enabled", "sample_gate_enabled",
                    "adaptive_policy", "last_error",
                )
                if key in regime_report
            }
            if isinstance(prequential_report, dict):
                regime_audit_snapshot["prequential"] = {
                    key: prequential_report.get(key)
                    for key in ("staged", "resolved", "unpaired", "pending_seq", "method")
                    if key in prequential_report
                }
            if isinstance(teacher_detail, dict):
                for agent_row in live_agent_predictions if isinstance(live_agent_predictions, list) else []:
                    if not isinstance(agent_row, dict):
                        continue
                    agent_id = str(agent_row.get("agent_id", ""))
                    agent_group = str(agent_row.get("group", ""))
                    agent_window = int(agent_row.get("window", 0) or 0)
                    feedback = agent_feedback.get(agent_id, {
                        "regime_id": regime_report.get("regime_id"),
                        "status": "REGIME_BASELINE_STARTING",
                        "regime_samples": 0,
                    })
                    agent_row["regime_id"] = regime_report.get("regime_id")
                    agent_row["regime_feedback"] = feedback
                    # Entrega o feedback também ao snapshot pendente do modelo
                    # responsável, sem alterar features, probabilidades ou pesos.
                    target_model = (
                        self.models.get(agent_window) if agent_group == "core"
                        else self.shadow_models.get(agent_group, {}).get(agent_window)
                    )
                    if target_model is not None and isinstance(target_model.pending, dict):
                        target_model.pending["regime_id"] = regime_report.get("regime_id")
                        target_model.pending["regime_feedback"] = dict(feedback)
                    if agent_id == "statistician:0" and isinstance(self.digit_statistician_report, dict):
                        self.digit_statistician_report["regime_feedback"] = dict(feedback)
                for module_row in modules:
                    module_id = f"core:{int(module_row.get('window', 0) or 0)}"
                    module_row["regime_id"] = regime_report.get("regime_id")
                    module_row["regime_feedback"] = agent_feedback.get(module_id, {
                        "regime_id": regime_report.get("regime_id"),
                        "status": "REGIME_BASELINE_STARTING",
                        "regime_samples": 0,
                    })
                for group_name in ("direction", "counter"):
                    for shadow_row in shadow.get(group_name, {}).get("agents", []):
                        shadow_id = f"{group_name}:{int(shadow_row.get('window', 0) or 0)}"
                        shadow_row["regime_id"] = regime_report.get("regime_id")
                        shadow_row["regime_feedback"] = agent_feedback.get(shadow_id, {
                            "regime_id": regime_report.get("regime_id"),
                            "status": "REGIME_BASELINE_STARTING",
                            "regime_samples": 0,
                        })
                teacher_detail["regime_intelligence"] = regime_report
                self.auditor.last_regime_feedback = regime_report
            ensemble["regime_intelligence"] = regime_report
            if not allow_forecast:
                # O tick real continua resolvendo a previsão válida anterior e atualizando
                # o histórico; apenas não cria nem deixa pendente uma previsão deste tick.
                self.prequential_arena.discard_pending("TICK_CADENCE_INVALID")
                self.digit_analyst.clear_pending()
                for model in self.models.values():
                    model.pending = None
                for group in self.shadow_models.values():
                    for model in group.values():
                        model.pending = None
                self.council.pending = None
                self.ensemble_pending = None

            now = time.time()
            new_forecast: dict[str, Any] | None = None
            if allow_forecast and ensemble["active_windows"]:
                forecast_id = uuid.uuid4().hex
                module_snapshot = [
                    {
                        "window": int(item["window"]),
                        "p_even": float(item["p_even"]),
                        "p_odd": float(item["p_odd"]),
                        "vote": str(item.get("vote", "NEUTRAL")),
                        "ensemble_weight": float(item.get("ensemble_weight", 0.0)),
                        "specialization": str(item.get("specialization", WINDOW_PROFILES[int(item["window"])]["name"])),
                        "feature_scales": list(item.get("feature_scales", WINDOW_PROFILES[int(item["window"])]["scales"])),
                    }
                    for item in modules if item["ready"]
                ]
                teacher_detail = ensemble.get("professor", {})
                audit_snapshot = {
                    "context_key": teacher_detail.get("context_key", "unknown"),
                    "seq": int(seq),
                    "decision": str(ensemble.get("decision", "WAIT")),
                    "p_even": float(ensemble.get("p_even", 0.5)),
                    "p_odd": float(ensemble.get("p_odd", 0.5)),
                    "decision_probability": ensemble.get("decision_probability"),
                    "votes_even": int(ensemble.get("votes_even", 0)),
                    "votes_odd": int(ensemble.get("votes_odd", 0)),
                    "agent_predictions": teacher_detail.get("agent_predictions", []),
                    "regime_intelligence": regime_audit_snapshot,
                    "baseline_p_even": teacher_detail.get("baseline_p_even", ensemble["p_even"]),
                    "challenger_p_even": teacher_detail.get("challenger_p_even", ensemble["p_even"]),
                    "agent_weights": teacher_detail.get("agent_weights", {}),
                    "digit_statistician": ensemble.get("digit_statistician", {}),
                    "digit_analyst": {
                        "forecast": ensemble.get("digit_analyst", {}).get("forecast", {}),
                        "learning": {
                            key: ensemble.get("digit_analyst", {}).get("learning", {}).get(key)
                            for key in (
                                "status", "samples", "minimum_samples",
                                "mean_brier_improvement", "lower_95", "upper_95",
                                "influence_active", "active_blend_weight",
                            )
                        },
                    },
                }
                new_forecast = {
                    "forecast_id": forecast_id,
                    "seq": int(seq),
                    "created_at": now,
                    "p_even": float(ensemble["p_even"]),
                    "p_odd": float(ensemble["p_odd"]),
                    "council_p_even": float(ensemble.get("council_p_even", 0.5)),
                    "council_weight": float(ensemble.get("council_weight", 0.0)),
                    "decision_probability": ensemble.get("decision_probability"),
                    "agent_predictions": audit_snapshot["agent_predictions"],
                    "regime_intelligence": audit_snapshot["regime_intelligence"],
                    "baseline_p_even": audit_snapshot["baseline_p_even"],
                    "challenger_p_even": audit_snapshot["challenger_p_even"],
                    "active_model": teacher_detail.get("active_model", "baseline"),
                    "prediction": str(ensemble["decision"]),
                    "decision": str(ensemble["decision"]),
                    "votes_even": int(ensemble["votes_even"]),
                    "votes_odd": int(ensemble["votes_odd"]),
                    "votes_neutral": int(ensemble["votes_neutral"]),
                    "votes_required": int(ensemble["votes_required"]),
                    "modules": module_snapshot,
                    "shadow_agents": shadow,
                    "audit": audit_snapshot,
                    "digit_analyst": (ensemble.get("digit_analyst", {}).get("forecast", {}) if isinstance(ensemble.get("digit_analyst"), dict) else {}),
                    "digit_statistician": audit_snapshot["digit_statistician"],
                    "status": "PENDING",
                    "actual_digit": None,
                    "actual_parity": None,
                    "hit": None,
                    "brier": None,
                    "resolved_at": None,
                }
                self.ensemble_pending = {
                    "forecast_id": forecast_id,
                    "seq": int(seq),
                    "p_even": float(ensemble["p_even"]),
                    "prediction": str(ensemble["decision"]),
                    "decision": str(ensemble["decision"]),
                    "decision_probability": ensemble.get("decision_probability"),
                    "council_p_even": float(ensemble.get("council_p_even", 0.5)),
                    "council_weight": float(ensemble.get("council_weight", 0.0)),
                    "modules": module_snapshot,
                    "shadow_agents": shadow,
                    "agent_predictions": audit_snapshot["agent_predictions"],
                    "regime_intelligence": audit_snapshot["regime_intelligence"],
                    "context_key": audit_snapshot["context_key"],
                    "baseline_p_even": audit_snapshot["baseline_p_even"],
                    "challenger_p_even": audit_snapshot["challenger_p_even"],
                    "active_model": teacher_detail.get("active_model", "baseline"),
                    "agent_weights": audit_snapshot["agent_weights"],
                    "digit_statistician": audit_snapshot["digit_statistician"],
                    "rl_context": list(ensemble.get("rl_context", [])),
                    "rl_trainable": bool(ensemble.get("rl_trainable", False)),
                }
            else:
                self.ensemble_pending = None

            # Congela as 18 previsões após o cálculo do sinal. A Arena não participa
            # da composição da previsão nem da política de execução.
            if new_forecast is not None:
                try:
                    arena_stage = self.prequential_arena.stage_forecast({
                        "forecast_id": new_forecast["forecast_id"],
                        "seq": new_forecast["seq"],
                        "created_at": new_forecast["created_at"],
                        "context_key": audit_snapshot["context_key"],
                        "agent_predictions": audit_snapshot["agent_predictions"],
                    })
                except Exception:
                    # A Arena é observadora: uma falha sua não pode bloquear o sinal.
                    arena_stage = {"status": "ERROR", "reason": "ARENA_STAGE_ERROR"}
                new_forecast["prequential_arena_stage"] = arena_stage
                if isinstance(new_forecast.get("audit"), dict):
                    new_forecast["audit"]["prequential_arena_stage"] = arena_stage

            self.last_seq = seq
            self.updated_at = time.time()
            rolling = list(self.ensemble_rolling)
            recent_accuracy = _mean([x["hit"] for x in rolling]) if rolling else None
            recent_brier = _mean([x["brier"] for x in rolling]) if rolling else None
            math_ok = self._math_guard(modules, ensemble)
            agent_predictions = (
                ensemble.get("professor", {}).get("agent_predictions", [])
                if isinstance(ensemble.get("professor"), dict) else []
            )
            # EV, Brier, evidência histórica e Máquina do Tempo ficam nos painéis.
            # Não têm autoridade para vetar uma direção aprovada pelo quórum.
            intelligence = self._live_intelligence_report(
                current_probability=ensemble.get("decision_probability"),
                current_agents=agent_predictions,
                current_decision=str(ensemble.get("decision", "WAIT")),
                p_even=ensemble.get("p_even"),
            )
            ev_reference = intelligence.get("ev_reference", {})
            ev_evidence_ready = bool(
                isinstance(ev_reference, dict) and ev_reference.get("ready") is True
            )
            # Apenas informativo: não participa de eligible nem do lado escolhido.
            brier_pass = (
                recent_brier is not None and recent_brier < 0.25
            )
            eligible = bool(
                allow_forecast
                and math_ok
                and self.tick_gaps == 0
                and ensemble["full_ensemble"]
                and ensemble["decision"] in ("EVEN", "ODD")
            )
            base_trade_reason = _trade_block_reason(
                math_ok=math_ok,
                tick_gaps=self.tick_gaps,
                full_ensemble=bool(ensemble["full_ensemble"]),
                decision=str(ensemble["decision"]),
                votes_even=int(ensemble["votes_even"]),
                votes_odd=int(ensemble["votes_odd"]),
                votes_required=int(ensemble["votes_required"]),
            )
            if not allow_forecast:
                base_trade_reason = "Intervalo real entre ticks indisponível ou inválido; previsão operacional descartada."
            elif not math_ok:
                base_trade_reason = "Validador matemático bloqueou o sinal."
            elif self.tick_gaps:
                base_trade_reason = "Existem ticks ausentes; sincronize novamente o histórico."
            elif not ensemble["full_ensemble"]:
                base_trade_reason = "Contexto inicial incompleto: são necessários 25 ticks para calcular as seis janelas."
            elif ensemble["decision"] == "WAIT":
                base_trade_reason = (
                    f"Previsão aguardando consenso: PAR {int(ensemble['votes_even'])}/6 · "
                    f"ÍMPAR {int(ensemble['votes_odd'])}/6. São necessários pelo menos 4/6 "
                    "e confirmação pela mediana."
                )
            else:
                side = "PAR" if ensemble["decision"] == "EVEN" else "ÍMPAR"
                base_trade_reason = (
                    f"Previsão final disponível: {side} pelo quórum 4/6. "
                    "EV, Brier, Máquina do Tempo e a Arena são diagnósticos, não vetos."
                )
            response = {
                "ok": True,
                "symbol": self.symbol,
                "seq": seq,
                "digit": digit,
                "parity": "EVEN" if digit % 2 == 0 else "ODD",
                "history_size": len(self.history),
                "forecast_count": self.ensemble_n,
                "accuracy": (self.ensemble_correct / self.ensemble_n) if self.ensemble_n else None,
                "recent_accuracy": recent_accuracy,
                "recent_brier": recent_brier,
                "recent_brier_n": len(rolling),
                "brier_reference": 0.25,
                "brier_delta": (recent_brier - 0.25) if recent_brier is not None else None,
                "require_brier_improvement": self.require_brier_improvement,
                "brier_filter_passed": brier_pass,
                "brier_diagnostic_passed": brier_pass,
                "ev_evidence_ready": ev_evidence_ready,
                "ev_is_diagnostic_only": True,
                "statistical_diagnostics_can_veto": False,
                "modules": modules,
                "ensemble": ensemble,
                "council": self.council.metrics(),
                "professor": self.auditor.snapshot(),
                "regime_intelligence": self.regime_intelligence.snapshot(),
                "prequential_arena": self.prequential_arena.snapshot(),
                "digit_analyst": ensemble.get("digit_analyst") or self.digit_analyst.analyze(list(self.history), tick_gaps=self.tick_gaps),
                "digit_statistician": ensemble.get("digit_statistician") or self.digit_statistician_report,
                "time_machine": self.time_machine_report,
                "correlation": self.correlation_report(),
                "intelligence": intelligence,
                "architecture_version": ARCHITECTURE_VERSION,
                "ensemble_policy_version": self.ensemble_policy_version,
                "ensemble_policy_migrated": self.ensemble_policy_migrated,
                "architecture_migrated": self.architecture_migrated,
                "legacy_ensemble_metrics": self.legacy_ensemble_metrics,
                "math_guard": {
                    "ok": math_ok,
                    "finite_values": True,
                    "dimensions": True,
                    "probability_range": True,
                    "probabilities_sum_to_one": True,
                    "gradient_clipping": True,
                    "tick_gaps": self.tick_gaps,
                    "errors": self.math_errors,
                },
                "ready_for_review": bool(
                    self.ensemble_n >= MIN_EVALUATIONS and ensemble["full_ensemble"] and math_ok
                ),
                "cadence_valid": bool(allow_forecast),
                "eligible_for_demo_trade": eligible,
                "trade_policy_version": TRADE_POLICY_VERSION,
                "statistical_warning": (
                    "A direção segue os seis agentes principais com pesos iguais, quorum 4/6 e confirmação pela mediana. "
                    "EV, Brier, calibração, replay e Arena são diagnósticos e não vetam nem atrasam o sinal."
                ),
                "trade_block_reason": base_trade_reason,
                "new_forecast": new_forecast,
                "resolved_forecast": resolved_forecast,
                "duplicate": False,
            }
            self.last_response = response
            return response
        except (ArithmeticError, OverflowError, ValueError):
            self.math_errors += 1
            # Falha matematica sempre bloqueia recomendacao; nao tenta inventar sinal.
            self.ensemble_pending = None
            self.prequential_arena.discard_pending("PROCESSING_ERROR")
            self.digit_analyst.clear_pending()
            for model in self.models.values():
                model.pending = None
            for group in self.shadow_models.values():
                for model in group.values():
                    model.pending = None
            raise

    def _math_guard(self, modules: list[dict[str, Any]], ensemble: dict[str, Any]) -> bool:
        try:
            if not all(_is_finite_number(ensemble.get(k)) for k in ("p_even", "p_odd", "confidence")):
                return False
            if not (0.0 <= ensemble["p_even"] <= 1.0 and 0.0 <= ensemble["p_odd"] <= 1.0):
                return False
            if abs(ensemble["p_even"] + ensemble["p_odd"] - 1.0) > 1e-12:
                return False
            for item in modules:
                if item["ready"]:
                    if not all(_is_finite_number(item.get(k)) for k in ("p_even", "p_odd", "ensemble_weight")):
                        return False
                    if abs(item["p_even"] + item["p_odd"] - 1.0) > 1e-12:
                        return False
            vote_values = [ensemble.get(k) for k in ("votes_even", "votes_odd", "votes_neutral", "votes_required")]
            if any(not isinstance(value, int) or value < 0 for value in vote_values):
                return False
            if sum(vote_values[:3]) != int(ensemble.get("active_windows", 0)):
                return False
            if ensemble.get("decision") not in ("EVEN", "ODD", "WAIT"):
                return False
            # Cada rede valida integralmente seus pesos depois de toda atualizacao
            # de treino e ao restaurar um estado persistido. Aqui auditamos as
            # saidas do tick e o meta-agente sem repetir seis varreduras 8x19.
            if len(self.council.weights) != COUNCIL_FEATURE_COUNT:
                return False
            if not all(_is_finite_number(x) for x in [*self.council.weights, self.council.bias]):
                return False
            return True
        except Exception:
            return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "symbol": self.symbol,
            "history": list(self.history),
            "models": {str(w): self.models[w].to_dict() for w in WINDOWS},
            "shadow_models": {
                group: {str(w): models[w].to_dict() for w in WINDOWS}
                for group, models in self.shadow_models.items()
            },
            "council": self.council.to_dict(),
            "contextual_bandit": self.contextual_bandit.to_dict(),
            "professor_einstein": self.auditor.to_dict(),
            "regime_intelligence": self.regime_intelligence.to_dict(),
            "digit_statistical_analyst": self.digit_analyst.to_dict(),
            "time_machine_report": self.time_machine_report,
            "last_seq": self.last_seq,
            "ensemble_n": self.ensemble_n,
            "ensemble_correct": self.ensemble_correct,
            "ensemble_rolling": list(self.ensemble_rolling),
            "ensemble_pending": self.ensemble_pending,
            "prequential_arena": self.prequential_arena.to_dict(),
            "tick_gaps": self.tick_gaps,
            "math_errors": self.math_errors,
            "require_brier_improvement": self.require_brier_improvement,
            "brier_policy_initialized": self.brier_policy_initialized,
            "trade_policy_version": TRADE_POLICY_VERSION,
            "resync_count": self.resync_count,
            "architecture_version": ARCHITECTURE_VERSION,
            "ensemble_policy_version": self.ensemble_policy_version,
            "legacy_model_metrics": self.legacy_model_metrics,
            "legacy_ensemble_metrics": self.legacy_ensemble_metrics,
            "architecture_migrated": self.architecture_migrated,
            "last_response": self.last_response,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> "NeuralSession":
        session = cls(str(data["client_id"]), str(data["symbol"]))
        history = data.get("history", [])
        if not isinstance(history, list) or any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= 9 for x in history):
            raise ArithmeticError("Historico persistido invalido.")
        session.history.extend(history[-MAX_TICKS_PER_SEED:])
        saved_analyst = data.get("digit_statistical_analyst")
        analyst_loaded = False
        if isinstance(saved_analyst, dict):
            try:
                session.digit_analyst.load_dict(saved_analyst)
                analyst_loaded = True
            except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
                session.digit_analyst = DigitStatisticalAnalyst()
        if not analyst_loaded:
            session.digit_analyst.synchronize_history(list(session.history))

        saved_models = data.get("models", {})
        compatible = int(data.get("architecture_version", 0)) == ARCHITECTURE_VERSION
        for window in WINDOWS:
            saved = saved_models.get(str(window)) if isinstance(saved_models, dict) else None
            matrix = saved.get("w1") if isinstance(saved, dict) else None
            if (
                not isinstance(saved, dict)
                or int(saved.get("feature_count", 0)) != FEATURE_COUNT
                or int(saved.get("architecture_version", 0)) != ARCHITECTURE_VERSION
                or not isinstance(matrix, list)
                or len(matrix) != HIDDEN_UNITS
                or any(not isinstance(row, list) or len(row) != FEATURE_COUNT for row in matrix)
            ):
                compatible = False
                break

        if compatible:
            for window in WINDOWS:
                session.models[window].load_dict(saved_models[str(window)])
            saved_shadow = data.get("shadow_models", {})
            if isinstance(saved_shadow, dict):
                for group_name, group_models in session.shadow_models.items():
                    saved_group = saved_shadow.get(group_name, {})
                    if isinstance(saved_group, dict):
                        for window in WINDOWS:
                            saved_agent = saved_group.get(str(window))
                            if isinstance(saved_agent, dict):
                                try:
                                    group_models[window].load_dict(saved_agent)
                                except (ArithmeticError, KeyError, TypeError, ValueError):
                                    # Estado sombra incompatível: reinicia só o agente,
                                    # preservando as seis redes principais.
                                    group_models[window] = OnlineMLP(
                                        window,
                                        f"{session.client_id}:{session.symbol}:{window}:shadow-{group_name}-v1"
                                    )
            session.legacy_model_metrics = data.get("legacy_model_metrics", {}) if isinstance(data.get("legacy_model_metrics", {}), dict) else {}
            session.legacy_ensemble_metrics = data.get("legacy_ensemble_metrics", {}) if isinstance(data.get("legacy_ensemble_metrics", {}), dict) else {}
            session.architecture_migrated = False
        else:
            # Migra o modelo antigo 14-8-1 para a arquitetura especializada 19-8-1.
            # O resumo anterior é preservado, mas não é misturado com métricas da nova
            # representação de características nem usado para treinar os novos pesos.
            legacy: dict[str, Any] = {}
            for window in WINDOWS:
                saved = saved_models.get(str(window), {}) if isinstance(saved_models, dict) else {}
                if not isinstance(saved, dict):
                    saved = {}
                rolling = saved.get("rolling", []) if isinstance(saved.get("rolling", []), list) else []
                valid_rows = [
                    row for row in rolling
                    if isinstance(row, dict)
                    and _is_finite_number(row.get("hit"))
                    and _is_finite_number(row.get("brier"))
                ]
                old_n = max(0, int(saved.get("n", 0) or 0))
                legacy[str(window)] = {
                    "samples": old_n,
                    "lifetime_accuracy": (
                        max(0, int(saved.get("correct", 0) or 0)) / old_n if old_n else None
                    ),
                    "recent_accuracy": _mean([float(row["hit"]) for row in valid_rows]) if valid_rows else None,
                    "recent_brier": _mean([float(row["brier"]) for row in valid_rows]) if valid_rows else None,
                    "recent_n": len(valid_rows),
                }
            stored_legacy_models = data.get("legacy_model_metrics")
            session.legacy_model_metrics = (
                stored_legacy_models if isinstance(stored_legacy_models, dict) and stored_legacy_models
                else legacy
            )
            previous_n = max(0, int(data.get("ensemble_n", 0) or 0))
            previous_correct = max(0, int(data.get("ensemble_correct", 0) or 0))
            previous_rolling = data.get("ensemble_rolling", []) if isinstance(data.get("ensemble_rolling", []), list) else []
            valid_ensemble_rows = [
                row for row in previous_rolling
                if isinstance(row, dict)
                and _is_finite_number(row.get("hit"))
                and _is_finite_number(row.get("brier"))
            ]
            stored_legacy_ensemble = data.get("legacy_ensemble_metrics")
            session.legacy_ensemble_metrics = (
                stored_legacy_ensemble
                if isinstance(stored_legacy_ensemble, dict) and stored_legacy_ensemble
                else {
                    "samples": previous_n,
                    "lifetime_accuracy": previous_correct / previous_n if previous_n else None,
                    "recent_accuracy": _mean([float(row["hit"]) for row in valid_ensemble_rows]) if valid_ensemble_rows else None,
                    "recent_brier": _mean([float(row["brier"]) for row in valid_ensemble_rows]) if valid_ensemble_rows else None,
                    "recent_n": len(valid_ensemble_rows),
                }
            )
            session.architecture_migrated = True

        if compatible and isinstance(data.get("council"), dict):
            session.council.load_dict(data["council"])
        saved_bandit = data.get("contextual_bandit")
        if compatible and isinstance(saved_bandit, dict):
            try:
                session.contextual_bandit.load_dict(saved_bandit)
            except (ArithmeticError, KeyError, TypeError, ValueError):
                session.contextual_bandit = ContextualBandit()
        saved_professor = data.get("professor_einstein")
        if isinstance(saved_professor, dict):
            try:
                session.auditor.load_dict(saved_professor)
            except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
                session.auditor = ProfessorEinstein()
        saved_regime_intelligence = data.get("regime_intelligence")
        ria_loaded = False
        if isinstance(saved_regime_intelligence, dict):
            try:
                session.regime_intelligence.load_dict(saved_regime_intelligence)
                ria_loaded = True
            except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
                session.regime_intelligence = RegimeIntelligence(session.symbol)
        if not ria_loaded:
            # Estados anteriores ao RIA não têm métricas próprias, mas o contexto
            # histórico já persistido deve alimentar imediatamente o diagnóstico.
            session.regime_intelligence.synchronize_history(list(session.history))
        session.auditor.last_regime_feedback = session.regime_intelligence.snapshot()
        tm_report = data.get("time_machine_report")
        if isinstance(tm_report, dict):
            # Remove métricas e critérios antigos que já não pertencem à Máquina do Tempo.
            tm_report = {
                key: value for key, value in tm_report.items()
                if key not in {
                    "test_brier", "wilson_lower_95",
                    "minimum_test_forecasts", "minimum_decisive_forecasts",
                }
            }
            saved_test_n = max(0, int(tm_report.get("test_forecasts", 0) or 0))
            if isinstance(tm_report.get("agents"), dict):
                tm_report["agents"] = {
                    name: {key: value for key, value in stats.items() if key != "brier"}
                    if isinstance(stats, dict) else stats
                    for name, stats in tm_report["agents"].items()
                }
            tm_report["passed"] = saved_test_n > 0
            if tm_report.get("method") == "live_prequential_monitor":
                tm_report["status"] = "MONITORING" if saved_test_n else "PARTIAL"
            else:
                tm_report["status"] = "ANALYZED" if saved_test_n else "PARTIAL"
            tm_report["reason"] = (
                "Relatório anterior migrado para modo diagnóstico. "
                "Brier e Wilson não são critérios da Máquina do Tempo, que não bloqueia entradas."
            )
        session.time_machine_report = tm_report if isinstance(tm_report, dict) else None
        session.last_seq = max(0, int(data.get("last_seq", 0)))
        session.ensemble_n = max(0, int(data.get("ensemble_n", 0))) if compatible else 0
        session.ensemble_correct = max(0, int(data.get("ensemble_correct", 0))) if compatible else 0
        session.ensemble_rolling = deque(maxlen=ROLLING_SIZE)
        rolling_source = data.get("ensemble_rolling", []) if compatible else []
        for row in rolling_source[-ROLLING_SIZE:]:
            hit = float(row["hit"])
            brier = float(row["brier"])
            if hit not in (0.0, 1.0) or not math.isfinite(brier) or not 0 <= brier <= 1:
                raise ArithmeticError("Metricas do ensemble persistidas invalidas.")
            restored: dict[str, Any] = {"hit": hit, "brier": brier}
            if row.get("p_even") is not None and _is_finite_number(row.get("p_even")):
                restored["p_even"] = float(row["p_even"])
            if isinstance(row.get("modules"), list):
                restored["modules"] = row["modules"]
            if isinstance(row.get("agent_predictions"), list):
                restored["agent_predictions"] = row["agent_predictions"]
            if isinstance(row.get("agent_weights"), dict):
                restored["agent_weights"] = row["agent_weights"]
            for key in (
                "council_p_even", "council_weight", "baseline_p_even",
                "challenger_p_even", "active_model", "digit_analyst_delta",
            ):
                if key in row:
                    restored[key] = row[key]
            if row.get("actual_parity") in ("EVEN", "ODD"):
                restored["actual_parity"] = row["actual_parity"]
            if row.get("decision") in ("EVEN", "ODD", "WAIT"):
                restored["decision"] = row["decision"]
            if row.get("decision_hit") is not None and _is_finite_number(row.get("decision_hit")):
                restored["decision_hit"] = float(row["decision_hit"])
            if row.get("decision_probability") is not None and _is_finite_number(row.get("decision_probability")):
                restored["decision_probability"] = float(row["decision_probability"])
            session.ensemble_rolling.append(restored)

        # Não pontuar uma previsão pendente da arquitetura antiga com um novo tick.
        session.ensemble_pending = None if not compatible else data.get("ensemble_pending")
        session.tick_gaps = max(0, int(data.get("tick_gaps", 0)))
        session.math_errors = max(0, int(data.get("math_errors", 0)))
        stored_trade_policy = int(data.get("trade_policy_version", 0) or 0)
        if stored_trade_policy < TRADE_POLICY_VERSION:
            # A política nova deixa Brier apenas como alerta/diagnóstico,
            # preservando a preferência de exibição se o usuário a configurou.
            explicit_brier_policy = bool(data.get("brier_policy_initialized", False))
            session.require_brier_improvement = (
                bool(data.get("require_brier_improvement", False))
                if explicit_brier_policy else False
            )
            session.brier_policy_initialized = explicit_brier_policy
        else:
            session.require_brier_improvement = bool(data.get("require_brier_improvement", False))
            session.brier_policy_initialized = bool(data.get("brier_policy_initialized", False))
        session.resync_count = max(0, int(data.get("resync_count", 0)))
        session.last_response = None if not compatible else data.get("last_response")
        saved_arena = data.get("prequential_arena")
        if compatible and isinstance(saved_arena, dict):
            try:
                session.prequential_arena.load_dict(saved_arena)
            except (ArithmeticError, KeyError, TypeError, ValueError, OverflowError):
                session.prequential_arena = PrequentialArena(expected_agent_count=18)
        elif not compatible:
            session.prequential_arena.discard_pending("ARCHITECTURE_MIGRATION")

        stored_ensemble_policy = max(1, int(data.get("ensemble_policy_version", 1) or 1))
        if session.architecture_migrated or stored_ensemble_policy != ENSEMBLE_POLICY_VERSION:
            # O modelo-base mudou de uma mistura 60/20/20 para seis agentes
            # principais de pesos iguais. Evidência pareada da política antiga
            # não pode promover o Challenger na política nova.
            pending = session.ensemble_pending
            if not isinstance(pending, dict):
                pending = data.get("ensemble_pending")
            session.policy_interrupted_forecast_id = (
                str(pending.get("forecast_id")) if isinstance(pending, dict)
                and pending.get("forecast_id") else None
            )
            session.ensemble_pending = None
            session.last_seq = 0
            session.last_response = None
            session.ensemble_n = 0
            session.ensemble_correct = 0
            session.ensemble_rolling.clear()
            session.auditor.active_model = "baseline"
            session.auditor.paired.clear()
            session.auditor.pending = None
            session.auditor.total_evaluated = 0
            session.auditor.regime_status = "WARMUP"
            session.auditor.regime_delta = None
            session.auditor.last_diagnosis = (
                "Nova política de mistura: modelo-base nos seis agentes principais; "
                "aguardando 250 comparações OOS pareadas para avaliar o Challenger integrado."
            )
            # A aprovação do Digit Analyst foi medida contra a mistura anterior;
            # preservamos as transições aprendidas, mas reiniciamos a sua validação
            # prequential e descartamos somente o forecast pendente da política antiga.
            session.digit_analyst.reset_validation_window()
            session.digit_analyst.clear_pending()
            if isinstance(session.time_machine_report, dict):
                session.time_machine_report = {
                    **session.time_machine_report,
                    "passed": False,
                    "validates_active_model": False,
                    "validation_scope": "legacy_ensemble_policy_diagnostic_only",
                    "status": "DIAGNOSTIC_ONLY",
                    "reason": (
                        "Replay mantido como histórico, mas criado sob a política de mistura anterior. "
                        "Não valida a nova base mediana dos seis agentes."
                    ),
                }
            session.prequential_arena.begin_sequence_epoch("ENSEMBLE_POLICY_MIGRATION")
            session.regime_intelligence.begin_sequence_epoch("ENSEMBLE_POLICY_MIGRATION")
            session.regime_intelligence.synchronize_history(list(session.history))
            session.auditor.last_regime_feedback = session.regime_intelligence.snapshot()
            session.ensemble_policy_migrated = True
        session.ensemble_policy_version = ENSEMBLE_POLICY_VERSION
        session.updated_at = float(data.get("updated_at", time.time()))
        return session


def _time_machine_trade_gate(report: Any) -> tuple[bool, str]:
    """Mantem a Máquina do Tempo fora da autorização de entradas."""
    return True, "Máquina do Tempo em modo diagnóstico; não bloqueia entradas DEMO."


def _trade_block_reason(
    *, math_ok: bool, tick_gaps: int, full_ensemble: bool,
    decision: str, votes_even: int, votes_odd: int, votes_required: int,
) -> str:
    """Mostra apenas integridade, contexto e a decisão final do quórum."""
    if not math_ok:
        return "Validador matemático bloqueou o sinal."
    if tick_gaps:
        return "Existem ticks ausentes; sincronize novamente o histórico."
    if not full_ensemble:
        return "Contexto inicial incompleto: são necessários 25 ticks para calcular as seis janelas."
    if decision not in ("EVEN", "ODD"):
        return (
            f"Previsão aguardando consenso: PAR {votes_even}/6 · ÍMPAR {votes_odd}/6. "
            f"São necessários pelo menos {votes_required}/6 votos e confirmação pela mediana."
        )
    side = "PAR" if decision == "EVEN" else "ÍMPAR"
    return (
        f"Previsão final disponível: {side} pelo quórum 4/6. "
        "EV, Brier, Máquina do Tempo e Arena são diagnósticos, não vetos."
    )


# =============================================================================
# Gerenciador de sessoes, persistencia e bloqueio matematico
# =============================================================================


class _DatabaseAdapter:
    """Pequeno adaptador para manter SQL parametrizado compatível com SQLite e PostgreSQL."""

    def __init__(self, connection: Any, backend: str) -> None:
        self.connection = connection
        self.backend = backend

    def execute(self, query: str, parameters: tuple[Any, ...] | list[Any] = ()) -> Any:
        if self.backend == "postgresql":
            query = query.replace("?", "%s")
        return self.connection.execute(query, parameters)

    def commit(self) -> None:
        self.connection.commit()

    def rollback(self) -> None:
        self.connection.rollback()

    def close(self) -> None:
        self.connection.close()


class NeuralRegistry:
    def __init__(
        self,
        *,
        database_url: str | None = None,
        sqlite_path: Path | None = None,
        legacy_state_paths: list[Path] | None = None,
    ) -> None:
        self.sessions: dict[tuple[str, str], NeuralSession] = {}
        self.lock = threading.RLock()
        self.session_locks: dict[tuple[str, str], threading.RLock] = {}
        self.ticks_since_save = 0
        self.database_url = (
            os.getenv("DATABASE_URL", "").strip()
            if database_url is None else database_url.strip()
        )
        self.sqlite_path_override = sqlite_path
        self.legacy_state_paths = (
            list(legacy_state_paths)
            if legacy_state_paths is not None
            else [STATE_FILE, FALLBACK_STATE_FILE]
        )
        self.db_path = "unavailable"
        self.state_path = "neural_states"
        self.db_backend = "unavailable"
        self.database_error: str | None = None
        self.state_load_errors = 0
        self.model_state_saved = False
        self.model_state_error: str | None = None
        self.prediction_db_saved = False
        self.prediction_db_error: str | None = None
        self.db = self._open_prediction_db()
        self._operation_feedback_hydrated: set[tuple[str, str]] = set()
        self._load()

    def session_lock(self, client_id: str, symbol: str) -> threading.RLock:
        """Lock por cliente/ativo para serializar seed, tick e mutações da mesma sessão."""
        key = (str(client_id), str(symbol))
        with self.lock:
            lock = self.session_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self.session_locks[key] = lock
            return lock

    def _initialise_schema(self, connection: _DatabaseAdapter) -> None:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS forecasts (
                forecast_id TEXT PRIMARY KEY,
                client_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                seq BIGINT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                p_even DOUBLE PRECISION NOT NULL,
                p_odd DOUBLE PRECISION NOT NULL,
                prediction TEXT NOT NULL,
                modules_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                actual_digit INTEGER,
                actual_parity TEXT,
                hit INTEGER,
                brier DOUBLE PRECISION,
                resolved_at DOUBLE PRECISION,
                architecture_version INTEGER NOT NULL DEFAULT 2,
                audit_json TEXT NOT NULL DEFAULT '{}',
                resolved_seq BIGINT
            )
        """)
        if connection.backend == "sqlite":
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(forecasts)").fetchall()
            }
            if "architecture_version" not in columns:
                connection.execute(
                    "ALTER TABLE forecasts ADD COLUMN architecture_version INTEGER NOT NULL DEFAULT 2"
                )
            if "audit_json" not in columns:
                connection.execute(
                    "ALTER TABLE forecasts ADD COLUMN audit_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "resolved_seq" not in columns:
                connection.execute(
                    "ALTER TABLE forecasts ADD COLUMN resolved_seq BIGINT"
                )
        else:
            connection.execute(
                "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS architecture_version INTEGER NOT NULL DEFAULT 2"
            )
            connection.execute(
                "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS audit_json TEXT NOT NULL DEFAULT '{}'"
            )
            connection.execute(
                "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS resolved_seq BIGINT"
            )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_forecasts_client_symbol_time "
            "ON forecasts(client_id, symbol, created_at DESC)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_forecasts_symbol_client_time "
            "ON forecasts(symbol, client_id, created_at DESC)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_forecasts_ev_history "
            "ON forecasts(client_id, symbol, architecture_version, status, created_at DESC)"
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS neural_states (
                client_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                state_json TEXT NOT NULL,
                architecture_version INTEGER NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL,
                PRIMARY KEY (client_id, symbol)
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_neural_states_updated_at "
            "ON neural_states(updated_at DESC)"
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS trade_outcomes (
                client_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                contract_id TEXT NOT NULL,
                forecast_id TEXT,
                direction TEXT NOT NULL,
                context_key TEXT,
                prediction_probability DOUBLE PRECISION,
                ask_price DOUBLE PRECISION,
                payout DOUBLE PRECISION,
                votes_for INTEGER,
                stake DOUBLE PRECISION NOT NULL,
                profit DOUBLE PRECISION NOT NULL,
                expected_value DOUBLE PRECISION,
                trade_brier DOUBLE PRECISION,
                operation_prequential_json TEXT,
                outcome TEXT NOT NULL,
                entry_epoch DOUBLE PRECISION,
                settled_at DOUBLE PRECISION NOT NULL,
                PRIMARY KEY (client_id, symbol, contract_id)
            )
        """)
        trade_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(trade_outcomes)").fetchall()
        } if connection.backend == "sqlite" else None
        trade_migrations = {
            "context_key": "TEXT",
            "prediction_probability": "DOUBLE PRECISION",
            "ask_price": "DOUBLE PRECISION",
            "payout": "DOUBLE PRECISION",
            "votes_for": "INTEGER",
            "expected_value": "DOUBLE PRECISION",
            "trade_brier": "DOUBLE PRECISION",
            "operation_prequential_json": "TEXT",
            "entry_epoch": "DOUBLE PRECISION",
        }
        for column, column_type in trade_migrations.items():
            if connection.backend == "sqlite":
                if column not in trade_columns:
                    connection.execute(f"ALTER TABLE trade_outcomes ADD COLUMN {column} {column_type}")
            else:
                connection.execute(
                    f"ALTER TABLE trade_outcomes ADD COLUMN IF NOT EXISTS {column} {column_type}"
                )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_trade_outcomes_client_symbol_time "
            "ON trade_outcomes(client_id, symbol, settled_at DESC)"
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS runner_sessions (
                runner_id TEXT PRIMARY KEY,
                control_hash TEXT NOT NULL,
                token_ciphertext TEXT,
                app_id TEXT NOT NULL,
                account_id TEXT NOT NULL,
                client_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                desired_state TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL,
                last_tick_at DOUBLE PRECISION,
                last_error TEXT,
                balance DOUBLE PRECISION,
                currency TEXT,
                state_json TEXT NOT NULL DEFAULT '{}',
                active_contract TEXT,
                worker_id TEXT,
                worker_lease_until DOUBLE PRECISION
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_runner_sessions_state "
            "ON runner_sessions(desired_state, created_at DESC)"
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS runner_events (
                runner_id TEXT NOT NULL,
                event_seq BIGINT NOT NULL,
                event_id TEXT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (runner_id, event_seq)
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_runner_events_created "
            "ON runner_events(runner_id, created_at DESC)"
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS runner_tick_telemetry (
                runner_id TEXT NOT NULL,
                forecast_id TEXT NOT NULL,
                seq BIGINT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                timing_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (runner_id, forecast_id)
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_runner_tick_telemetry_seq "
            "ON runner_tick_telemetry(runner_id, seq DESC)"
        )
        connection.commit()

    def _persist_runner_event_rows(self, runner_id: str, events: Any) -> int:
        """Persiste eventos do worker em log append-only; conflito de sequência é idempotente."""
        if self.db is None or not isinstance(events, list):
            return 0
        inserted = 0
        for event in events:
            if not isinstance(event, dict):
                continue
            try:
                event_seq = int(event.get("id", 0))
                created_at = float(event.get("at", 0.0))
                event_id = str(event.get("event_id") or f"{runner_id}:{event_seq}")[:180]
                event_type = str(event.get("type") or "EVENT")[:40]
                message = str(event.get("message") or event_type)[:240]
                details = event.get("details") if isinstance(event.get("details"), dict) else {}
                if event_seq < 1 or not math.isfinite(created_at) or created_at <= 0:
                    continue
                details_json = json.dumps(details, separators=(",", ":"), allow_nan=False)
                cursor = self.db.execute(
                    """INSERT INTO runner_events
                       (runner_id,event_seq,event_id,created_at,event_type,message,details_json)
                       VALUES (?,?,?,?,?,?,?)
                       ON CONFLICT(runner_id,event_seq) DO NOTHING""",
                    (
                        runner_id, event_seq, event_id, created_at,
                        event_type, message, details_json,
                    ),
                )
                if getattr(cursor, "rowcount", 0) == 1:
                    inserted += 1
            except (TypeError, ValueError, OverflowError):
                continue
        return inserted

    def _persist_runner_tick_telemetry(self, runner_id: str, entries: Any) -> int:
        """Grava medições por forecast_id sem criar uma chamada HTTP por tick."""
        if self.db is None or not isinstance(entries, list):
            return 0
        persisted = 0
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            forecast_id = str(entry.get("forecast_id") or "").strip()[:128]
            try:
                seq = int(entry.get("seq", 0))
                created_at = float(entry.get("created_at", 0.0))
                timing = entry.get("timing")
                if (
                    not forecast_id or seq < 1 or not math.isfinite(created_at)
                    or created_at <= 0 or not isinstance(timing, dict)
                ):
                    continue
                timing_json = json.dumps(
                    timing, separators=(",", ":"), allow_nan=False
                )
                self.db.execute(
                    """INSERT INTO runner_tick_telemetry
                       (runner_id,forecast_id,seq,created_at,timing_json)
                       VALUES (?,?,?,?,?)
                       ON CONFLICT(runner_id,forecast_id) DO UPDATE SET
                         seq=excluded.seq,
                         created_at=excluded.created_at,
                         timing_json=excluded.timing_json""",
                    (runner_id, forecast_id, seq, created_at, timing_json),
                )
                persisted = max(persisted, seq)
            except (TypeError, ValueError, OverflowError):
                continue
        return persisted

    def _open_prediction_db(self) -> _DatabaseAdapter | None:
        if self.database_url:
            connection = None
            try:
                import psycopg

                dsn = self.database_url
                if dsn.startswith("postgres://"):
                    dsn = "postgresql://" + dsn[len("postgres://"):]
                connection = psycopg.connect(dsn, connect_timeout=15)
                adapter = _DatabaseAdapter(connection, "postgresql")
                self._initialise_schema(adapter)
                self.db_backend = "postgresql"
                self.db_path = "PostgreSQL (forecasts + neural_states)"
                self.prediction_db_saved = True
                self.database_error = None
                return adapter
            except Exception:
                self.database_error = (
                    "Não foi possível conectar ao PostgreSQL configurado em DATABASE_URL. "
                    "O serviço iniciou em armazenamento local temporário; confira a variável no Render."
                )
                try:
                    if connection is not None:
                        connection.close()
                except Exception:
                    pass

        candidates = (
            [self.sqlite_path_override]
            if self.sqlite_path_override is not None
            else [PREDICTION_DB_FILE, FALLBACK_PREDICTION_DB_FILE]
        )
        for candidate in candidates:
            connection = None
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                raw_connection = sqlite3.connect(
                    str(candidate), timeout=15.0, check_same_thread=False
                )
                raw_connection.execute("PRAGMA journal_mode=WAL")
                raw_connection.execute("PRAGMA synchronous=FULL")
                connection = _DatabaseAdapter(raw_connection, "sqlite")
                self._initialise_schema(connection)
                self.db_backend = "sqlite"
                self.db_path = str(candidate)
                self.prediction_db_saved = True
                return connection
            except Exception:
                self.prediction_db_error = (
                    "Não foi possível abrir o banco SQLite local de contingência."
                )
                try:
                    if connection is not None:
                        connection.close()
                except Exception:
                    pass
        return None

    def persistence_status(self) -> dict[str, Any]:
        disk_mounted = os.path.ismount("/var/data")
        sqlite_on_persistent_disk = (
            self.db_backend == "sqlite"
            and disk_mounted
            and str(self.db_path).startswith("/var/data")
        )
        termux_local_storage = False
        termux_prefix = os.getenv("PREFIX", "").replace("\\", "/")
        if self.db_backend == "sqlite" and "/com.termux/" in termux_prefix:
            try:
                termux_data_root = (
                    Path(os.getenv("HOME", str(Path.home())))
                    / ".local" / "share" / "albert-einstein-ai"
                ).expanduser().resolve()
                database_path = Path(self.db_path).expanduser().resolve()
                state_path = Path(STATE_FILE).expanduser().resolve()
                termux_local_storage = (
                    database_path.is_relative_to(termux_data_root)
                    and state_path.is_relative_to(termux_data_root)
                )
            except (OSError, RuntimeError, ValueError):
                termux_local_storage = False
        durable_backend = (
            self.db_backend == "postgresql"
            or sqlite_on_persistent_disk
            or termux_local_storage
        )
        durable = bool(
            durable_backend
            and self.model_state_saved
            and self.prediction_db_saved
        )
        if self.db_backend == "postgresql":
            message = (
                "PostgreSQL conectado. Pesos, métricas, previsões e resultados financeiros são gravados no banco."
                if durable else
                "PostgreSQL conectado; aguardando confirmação de gravação do estado neural."
            )
        elif termux_local_storage:
            message = (
                "SQLite e estado neural protegidos no armazenamento privado do Termux. Os dados permanecem após reiniciar o servidor ou atualizar o código; faça backup antes de desinstalar o Termux."
                if durable else
                "SQLite persistente do Termux detectado; aguardando confirmação de gravação do estado neural."
            )
        elif sqlite_on_persistent_disk:
            message = (
                "SQLite e estado neural estão no Render Disk montado em /var/data."
                if durable else
                "Render Disk detectado; aguardando confirmação de gravação."
            )
        else:
            message = (
                "ATENÇÃO: usando SQLite local temporário. Os dados podem ser perdidos em reinicializações ou deploys. Configure armazenamento persistente ou PostgreSQL."
            )
        return {
            "model_state_saved": self.model_state_saved,
            "prediction_history_saved": self.prediction_db_saved,
            "durable_across_redeploys": durable,
            "needs_postgres": not durable_backend,
            "termux_local_storage": termux_local_storage,
            "disk_mounted": disk_mounted,
            "database_backend": self.db_backend,
            "database_connected": self.db is not None,
            "database_configured": bool(self.database_url),
            "database_error": self.database_error,
            "state_path": (
                "neural_states (PostgreSQL)"
                if self.db_backend == "postgresql" else str(STATE_FILE)
            ),
            "database_path": self.db_path,
            "state_load_errors": self.state_load_errors,
            "message": message,
        }

    def _load_legacy_file_state(self) -> bool:
        raw: Any = None
        for candidate in self.legacy_state_paths:
            try:
                if candidate.is_file():
                    raw = json.loads(candidate.read_text(encoding="utf-8"))
                    break
            except Exception:
                continue
        if not isinstance(raw, dict):
            return False
        saved = raw.get("sessions", [])
        if not isinstance(saved, list):
            return False
        loaded_any = False
        for item in saved:
            if not isinstance(item, dict):
                continue
            try:
                session = NeuralSession.from_state_dict(item)
                if session.architecture_migrated or session.ensemble_policy_migrated:
                    pending = item.get("ensemble_pending")
                    pending_id = (
                        session.policy_interrupted_forecast_id
                        or (pending.get("forecast_id") if isinstance(pending, dict) else None)
                    )
                    session.last_seq = 0
                    session.ensemble_pending = None
                    self._write_prediction_events(
                        session.client_id, session.symbol, None, None,
                        str(pending_id) if pending_id else None, session=session,
                    )
                self.sessions[(session.client_id, session.symbol)] = session
                loaded_any = True
            except Exception:
                self.state_load_errors += 1
        if loaded_any:
            self._save()
        return loaded_any

    def _load(self) -> None:
        if self.db is None:
            return
        try:
            rows = self.db.execute(
                "SELECT state_json FROM neural_states ORDER BY updated_at ASC"
            ).fetchall()
        except Exception:
            self.state_load_errors += 1
            rows = []
        for row in rows:
            try:
                payload = row[0]
                item = json.loads(payload) if isinstance(payload, str) else payload
                if not isinstance(item, dict):
                    raise ValueError("Estado neural não é um objeto JSON.")
                session = NeuralSession.from_state_dict(item)
                self.sessions[(session.client_id, session.symbol)] = session
                if session.architecture_migrated or session.ensemble_policy_migrated:
                    pending = session.ensemble_pending
                    pending_id = (
                        session.policy_interrupted_forecast_id
                        or (pending.get("forecast_id") if isinstance(pending, dict) else None)
                    )
                    session.last_seq = 0
                    session.ensemble_pending = None
                    self._write_prediction_events(
                        session.client_id, session.symbol, None, None,
                        str(pending_id) if pending_id else None, session=session,
                    )
            except Exception:
                self.state_load_errors += 1
        if self.sessions:
            self.model_state_saved = self.state_load_errors == 0
        elif not rows:
            # Migra uma única vez o JSON criado pela versão anterior do projeto.
            self._load_legacy_file_state()
        if len(self.sessions) > MAX_CLIENTS * len(SYMBOLS):
            self.sessions = dict(
                list(self.sessions.items())[-MAX_CLIENTS * len(SYMBOLS):]
            )

    def _upsert_session_state(self, session: NeuralSession) -> None:
        payload = json.dumps(
            session.state_dict(),
            separators=(",", ":"),
            allow_nan=False,
        )
        self.db.execute(
            """INSERT INTO neural_states
               (client_id, symbol, state_json, architecture_version, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(client_id, symbol) DO UPDATE SET
                 state_json=excluded.state_json,
                 architecture_version=excluded.architecture_version,
                 updated_at=excluded.updated_at""",
            (
                session.client_id,
                session.symbol,
                payload,
                ARCHITECTURE_VERSION,
                float(session.updated_at),
            ),
        )

    def _persist_session_state(self, session: NeuralSession) -> bool:
        if self.db is None:
            self.model_state_saved = False
            self.model_state_error = "Banco de dados indisponível."
            return False
        try:
            self._upsert_session_state(session)
            self.db.commit()
            self.model_state_saved = True
            self.model_state_error = None
            return True
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass
            self.model_state_saved = False
            self.model_state_error = "Falha ao gravar o estado neural no banco de dados."
            return False

    def _save(self) -> bool:
        if self.db is None:
            self.model_state_saved = False
            return False
        try:
            for session in self.sessions.values():
                self._upsert_session_state(session)
            self.db.commit()
            self.model_state_saved = True
            self.model_state_error = None
            return True
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass
            self.model_state_saved = False
            self.model_state_error = "Falha ao salvar todas as sessões neurais no banco."
            return False

    def _write_prediction_events(
        self,
        client_id: str,
        symbol: str,
        resolved: dict[str, Any] | None,
        created: dict[str, Any] | None,
        interrupted_id: str | None = None,
        session: NeuralSession | None = None,
    ) -> bool:
        if self.db is None:
            self.prediction_db_saved = False
            if session is not None:
                self.model_state_saved = False
            return False
        try:
            if interrupted_id:
                self.db.execute(
                    "UPDATE forecasts SET status='INTERRUPTED' WHERE forecast_id=? AND client_id=? AND symbol=? AND status='PENDING'",
                    (interrupted_id, client_id, symbol),
                )
            if resolved:
                self.db.execute(
                    """UPDATE forecasts SET status=?, actual_digit=?, actual_parity=?, hit=?, brier=?, resolved_at=?, resolved_seq=?,
                              audit_json=COALESCE(?, audit_json)
                       WHERE forecast_id=? AND client_id=? AND symbol=? AND status='PENDING'""",
                    (
                        str(resolved.get("status", "EVALUATED")),
                        int(resolved["actual_digit"]),
                        str(resolved["actual_parity"]),
                        1 if resolved.get("hit") else 0,
                        float(resolved["brier"]),
                        float(resolved["resolved_at"]),
                        int(resolved.get("target_seq", int(resolved.get("seq", 0)) + 1)),
                        (
                            json.dumps(resolved.get("audit"), separators=(",", ":"), allow_nan=False)
                            if isinstance(resolved.get("audit"), dict) else None
                        ),
                        str(resolved["forecast_id"]), client_id, symbol,
                    ),
                )
            if created:
                self.db.execute(
                    """INSERT INTO forecasts
                       (forecast_id, client_id, symbol, seq, created_at, p_even, p_odd, prediction, modules_json, audit_json, status, architecture_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                       ON CONFLICT(forecast_id) DO NOTHING""",
                    (
                        str(created["forecast_id"]), client_id, symbol,
                        int(created["seq"]), float(created["created_at"]),
                        float(created["p_even"]), float(created["p_odd"]),
                        str(created["prediction"]),
                        json.dumps(created.get("modules", []), separators=(",", ":"), allow_nan=False),
                        json.dumps(created.get("audit", {}), separators=(",", ":"), allow_nan=False),
                        ARCHITECTURE_VERSION,
                    ),
                )
            if session is not None:
                self._upsert_session_state(session)
            self.db.commit()
            self.prediction_db_saved = True
            self.prediction_db_error = None
            if session is not None:
                self.model_state_saved = True
                self.model_state_error = None
            return True
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass
            self.prediction_db_saved = False
            self.prediction_db_error = "Falha ao gravar eventos de previsão no banco de dados."
            if session is not None:
                self.model_state_saved = False
                self.model_state_error = "O estado neural não foi confirmado no banco."
            return False

    def recent_forecasts(self, client_id: str, symbol: str, limit: int = 25) -> tuple[list[dict[str, Any]], int]:
        if self.db is None:
            return [], 0
        limit = max(1, min(MAX_FORECAST_PAGE, int(limit)))
        try:
            total = self.db.execute(
                "SELECT COUNT(*) FROM forecasts WHERE client_id=? AND symbol=?",
                (client_id, symbol),
            ).fetchone()[0]
            rows = self.db.execute(
                """SELECT forecast_id, seq, created_at, p_even, p_odd, prediction, modules_json,
                          status, actual_digit, actual_parity, hit, brier, resolved_at, architecture_version, audit_json, resolved_seq
                   FROM forecasts WHERE client_id=? AND symbol=?
                   ORDER BY created_at DESC LIMIT ?""",
                (client_id, symbol, limit),
            ).fetchall()
            # Versões anteriores guardavam created_at no relógio do servidor.
            # Recupera o epoch do tick da telemetria do worker quando disponível,
            # preservando created_at original para auditoria e legado.
            telemetry_epoch_by_id: dict[str, float] = {}
            telemetry_tick_id_by_id: dict[str, str] = {}
            forecast_ids = [str(row[0]) for row in rows if row and row[0]]
            if forecast_ids:
                placeholders = ",".join("?" for _ in forecast_ids)
                try:
                    telemetry_rows = self.db.execute(
                        f"SELECT forecast_id, timing_json FROM runner_tick_telemetry "
                        f"WHERE forecast_id IN ({placeholders})",
                        tuple(forecast_ids),
                    ).fetchall()
                    for forecast_id, timing_raw in telemetry_rows:
                        try:
                            timing = json.loads(timing_raw) if isinstance(timing_raw, str) else timing_raw
                        except (TypeError, ValueError):
                            timing = {}
                        try:
                            epoch = float(timing.get("deriv_epoch")) if isinstance(timing, dict) else None
                        except (TypeError, ValueError, OverflowError):
                            epoch = None
                        if epoch is not None and math.isfinite(epoch) and epoch > 0:
                            telemetry_epoch_by_id[str(forecast_id)] = float(epoch)
                        tick_id = timing.get("deriv_tick_id") if isinstance(timing, dict) else None
                        if isinstance(tick_id, str) and tick_id.strip():
                            telemetry_tick_id_by_id[str(forecast_id)] = tick_id.strip()
                except Exception:
                    # O histórico pode ter sido produzido antes do worker/telemetria.
                    telemetry_epoch_by_id = {}
            forecasts = []
            for row in rows:
                try:
                    modules = json.loads(row[6]) if row[6] else []
                except Exception:
                    modules = []
                try:
                    audit = json.loads(row[14]) if row[14] else {}
                except Exception:
                    audit = {}
                try:
                    saved_epoch = float(audit.get("deriv_epoch")) if isinstance(audit, dict) else None
                except (TypeError, ValueError, OverflowError):
                    saved_epoch = None
                deriv_epoch = (
                    float(saved_epoch)
                    if saved_epoch is not None and math.isfinite(saved_epoch) and saved_epoch > 0
                    else telemetry_epoch_by_id.get(str(row[0]))
                )
                tick_source = audit.get("tick_source") if isinstance(audit, dict) else None
                if not tick_source and str(row[0]) in telemetry_epoch_by_id:
                    tick_source = "worker_live_subscription"
                deriv_tick_id = (audit.get("deriv_tick_id") if isinstance(audit, dict) else None) or telemetry_tick_id_by_id.get(str(row[0]))
                timestamp_source = "DERIV_LIVE_TICK" if tick_source in {"live_subscription", "worker_live_subscription"} and deriv_epoch is not None and bool(deriv_tick_id) else "LEGACY_UNVERIFIED"
                forecasts.append({
                    "forecast_id": row[0], "symbol": symbol, "seq": row[1], "created_at": row[2],
                    "deriv_epoch": deriv_epoch,
                    "tick_received_monotonic_ms": (
                        audit.get("tick_received_monotonic_ms") if isinstance(audit, dict) else None
                    ),
                    "tick_received_monotonic_source": (
                        audit.get("tick_received_monotonic_source") if isinstance(audit, dict) else None
                    ),
                    "next_tick_epoch": audit.get("next_tick_epoch") if isinstance(audit, dict) else None,
                    "next_tick_identity": audit.get("next_tick_identity") if isinstance(audit, dict) else None,
                    "next_tick_status": audit.get("next_tick_status") if isinstance(audit, dict) else None,
                    "deriv_tick_id": deriv_tick_id,
                    "tick_source": tick_source,
                    "timestamp_source": timestamp_source,
                    "p_even": row[3], "p_odd": row[4], "prediction": row[5],
                    "modules": modules, "status": row[7], "actual_digit": row[8],
                    "actual_parity": row[9], "hit": (None if row[10] is None else bool(row[10])),
                    "brier": row[11], "resolved_at": row[12],
                    "architecture_version": row[13],
                    "audit": audit,
                    "target_seq": row[15],
                })
            return forecasts, int(total)
        except Exception as exc:
            self.prediction_db_error = str(exc)[:240]
            return [], 0

    def prequential_arena_replay(
        self, client_id: str, symbol: str, limit: int = 10_000
    ) -> dict[str, Any]:
        """Reconstrói a Arena a partir dos snapshots e resultados persistidos."""
        if self.db is None:
            return {
                "status": "UNAVAILABLE",
                "reason": "Banco de previsões indisponível.",
                "replay_source": "persisted_forecasts",
                "decision_effect": "DIAGNOSTIC_ONLY",
            }
        limit = max(1, min(ARENA_REPLAY_MAX_ROWS, int(limit)))
        try:
            total_row = self.db.execute(
                """SELECT COUNT(*) FROM forecasts
                   WHERE client_id=? AND symbol=? AND status='EVALUATED'
                     AND architecture_version=?""",
                (client_id, symbol, ARCHITECTURE_VERSION),
            ).fetchone()
            total_rows = int(total_row[0]) if total_row else 0
            rows = self.db.execute(
                """SELECT forecast_id, seq, created_at, audit_json,
                          actual_digit, resolved_seq
                   FROM forecasts
                   WHERE client_id=? AND symbol=? AND status='EVALUATED'
                     AND architecture_version=?
                   ORDER BY created_at DESC, seq DESC, forecast_id DESC LIMIT ?""",
                (client_id, symbol, ARCHITECTURE_VERSION, limit),
            ).fetchall()
            records: list[dict[str, Any]] = []
            malformed_rows = 0
            # A sequência enviada pelo navegador pode recomeçar após ressincronização.
            # Ordenamos por tempo e normalizamos um índice de replay; a continuidade
            # de cada previsão é conferida usando o seq/resolved_seq originais.
            for row in reversed(rows):
                try:
                    audit = json.loads(row[3]) if isinstance(row[3], str) else row[3]
                    if not isinstance(audit, dict):
                        raise ValueError("audit_json inválido")
                    agent_predictions = audit.get("agent_predictions")
                    if not isinstance(agent_predictions, list) or not agent_predictions:
                        raise ValueError("snapshot de agentes ausente")
                    actual_digit = int(row[4])
                    if not 0 <= actual_digit <= 9:
                        raise ValueError("dígito-alvo inválido")
                    source_seq = int(row[1])
                    resolved_seq = int(row[5]) if row[5] is not None else source_seq + 1
                    replay_seq = len(records) + 1
                    # Só pontua quando o registro original foi resolvido no tick sucessor.
                    replay_target_seq = replay_seq + 1 if resolved_seq == source_seq + 1 else replay_seq + 2
                    records.append({
                        "forecast_id": str(row[0]),
                        "seq": replay_seq,
                        "source_seq": source_seq,
                        "created_at": float(row[2]),
                        "context_key": str(audit.get("context_key") or "unknown"),
                        "agent_predictions": agent_predictions,
                        "actual_digit": actual_digit,
                        "target_seq": replay_target_seq,
                    })
                except (TypeError, ValueError, KeyError, OverflowError):
                    malformed_rows += 1
            report = PrequentialArena.replay(records, expected_agent_count=18)
            report["replay"] = {
                "replay_source": "persisted_forecasts",
                "rows_available": total_rows,
                "rows_loaded": len(rows),
                "valid_snapshots": len(records),
                "malformed_rows": malformed_rows,
                "truncated": total_rows > len(rows),
                "row_limit": limit,
                "reproducible_digest": report.get("event_digest"),
                "chronology": "created_at_ascending_with_source_successor_validation",
            }
            report["decision_effect"] = "DIAGNOSTIC_ONLY"
            report["influence_enabled"] = False
            return report
        except Exception as exc:
            self.prediction_db_error = str(exc)[:240]
            return {
                "status": "ERROR",
                "reason": "Não foi possível reconstruir a Arena a partir do histórico persistido.",
                "replay_source": "persisted_forecasts",
                "decision_effect": "DIAGNOSTIC_ONLY",
            }

    def correlation_report(self, client_id: str, symbol: str) -> dict[str, Any]:
        """Correlacao de probabilidades, sinais, erros e co-erros da versao atual."""
        if self.db is None:
            return _matrix_report([])
        try:
            rows = self.db.execute(
                """SELECT p_even, modules_json, actual_parity, status
                   FROM forecasts
                   WHERE client_id=? AND symbol=? AND status='EVALUATED' AND architecture_version=?
                   ORDER BY resolved_at DESC LIMIT ?""",
                (client_id, symbol, ARCHITECTURE_VERSION, ROLLING_SIZE),
            ).fetchall()
            parsed: list[dict[str, Any]] = []
            for p_even, modules_json, actual_parity, row_status in rows:
                try:
                    modules = json.loads(modules_json) if modules_json else []
                except Exception:
                    modules = []
                parsed.append({
                    "p_even": float(p_even),
                    "modules": modules,
                    "actual_parity": actual_parity,
                    "status": row_status,
                })
            return _matrix_report(parsed)
        except Exception as exc:
            self.prediction_db_error = str(exc)[:240]
            return _matrix_report([])

    def record_trade_outcome(
        self, client_id: str, symbol: str, contract_id: str,
        forecast_id: str | None, direction: str, stake: float, profit: float,
        context_key: str | None = None,
        prediction_probability: float | None = None,
        ask_price: float | None = None,
        payout: float | None = None,
        votes_for: int | None = None,
        prediction_epoch: float | None = None,
        purchase_epoch: float | None = None,
        deriv_tick_id: str | None = None,
        tick_source: str | None = None,
        entry_epoch: float | None = None,
        settled_epoch: float | None = None,
        proposal_spot_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Grava o resultado e o estado do Professor na mesma transação idempotente."""
        with self.lock:
            session = self.get(client_id, symbol)
            if self.db is None:
                self.model_state_saved = False
                self.prediction_db_saved = False
                self.model_state_error = "Banco de dados indisponível; resultado financeiro não confirmado."
                raise HTTPException(
                    status_code=503,
                    detail="Banco de dados indisponível. O resultado DEMO ainda não foi salvo; tente novamente.",
                )

            original_auditor = session.auditor
            original_updated_at = session.updated_at
            try:
                existing = self.db.execute(
                    """SELECT operation_prequential_json
                       FROM trade_outcomes
                       WHERE client_id=? AND symbol=? AND contract_id=?""",
                    (client_id, symbol, contract_id),
                ).fetchone()
                if existing:
                    try:
                        saved_operation_feedback = (
                            json.loads(existing[0])
                            if isinstance(existing[0], str) else existing[0]
                        )
                    except (TypeError, ValueError):
                        saved_operation_feedback = {}
                    self.db.rollback()
                    return {
                        "duplicate": True,
                        "operation_prequential": (
                            saved_operation_feedback
                            if isinstance(saved_operation_feedback, dict) else {}
                        ),
                        "professor": session.auditor.snapshot(),
                        "persistence": self.persistence_status(),
                    }

                # A verdade do prequential vem do forecast congelado no banco,
                # nunca de probabilidades/agentes reenviados pelo navegador.
                frozen_agents: list[dict[str, Any]] | None = None
                authoritative_context = context_key or "unknown"
                # Sem forecast persistido e conferido, não pontua probabilidade enviada pelo cliente.
                authoritative_probability = None
                authoritative_votes = None
                forecast_snapshot_status = "FORECAST_SNAPSHOT_UNAVAILABLE"
                source_tick_identity_status = "LEGACY_SOURCE_UNVERIFIED"
                proposal_epoch_status = "PROPOSAL_SPOT_UNVERIFIED"
                purchase_epoch_status = "PURCHASE_EPOCH_UNVERIFIED"
                successor_tick_audit: dict[str, Any] = {}
                if forecast_id:
                    forecast_row = self.db.execute(
                        """SELECT prediction, p_even, p_odd, audit_json, created_at
                           FROM forecasts
                           WHERE forecast_id=? AND client_id=? AND symbol=?""",
                        (forecast_id, client_id, symbol),
                    ).fetchone()
                    if forecast_row is not None:
                        stored_decision = str(forecast_row[0])
                        stored_even = float(forecast_row[1])
                        stored_odd = float(forecast_row[2])
                        stored_audit = json.loads(forecast_row[3]) if isinstance(forecast_row[3], str) else forecast_row[3]
                        stored_epoch = float(stored_audit.get("deriv_epoch")) if isinstance(stored_audit, dict) and _is_finite_number(stored_audit.get("deriv_epoch")) else None
                        stored_tick_id = stored_audit.get("deriv_tick_id") if isinstance(stored_audit, dict) else None
                        stored_tick_source = stored_audit.get("tick_source") if isinstance(stored_audit, dict) else None
                        if isinstance(stored_audit, dict):
                            successor_tick_audit = {
                                "symbol": str(stored_audit.get("symbol") or symbol),
                                "forecast_id": str(forecast_id),
                                "source_epoch": stored_epoch,
                                "source_tick_identity": str(stored_tick_id or ""),
                                "source_tick_received_monotonic_ms": stored_audit.get("tick_received_monotonic_ms"),
                                "source_tick_received_monotonic_source": stored_audit.get("tick_received_monotonic_source"),
                                "next_tick_epoch": stored_audit.get("next_tick_epoch"),
                                "next_tick_identity": stored_audit.get("next_tick_identity"),
                                "next_tick_source": stored_audit.get("next_tick_source"),
                                "next_tick_relation": stored_audit.get("next_tick_relation"),
                                "next_tick_status": stored_audit.get("next_tick_status", "WAITING_FOR_ACTUAL_SUCCESSOR"),
                                "next_tick_received_at": stored_audit.get("next_tick_received_at"),
                                "next_tick_received_monotonic_ms": stored_audit.get("next_tick_received_monotonic_ms"),
                                "next_tick_received_monotonic_source": stored_audit.get("next_tick_received_monotonic_source"),
                            }
                        source_tick_identity_status = (
                            "LIVE_TICK_IDENTITY_CONFIRMED"
                            if prediction_epoch is not None and _is_finite_number(prediction_epoch)
                            and deriv_tick_id and tick_source in {"live_subscription", "worker_live_subscription"}
                            and stored_epoch is not None and stored_epoch == float(prediction_epoch)
                            and str(stored_tick_id or "") == str(deriv_tick_id) and stored_tick_source == tick_source
                            else "FORECAST_TICK_IDENTITY_MISMATCH" if prediction_epoch is not None or deriv_tick_id
                            else "LEGACY_SOURCE_UNVERIFIED"
                        )
                        # The quote's spot_time binds the proposal to the prediction.
                        # purchase_time is the later transaction timestamp and may differ.
                        # The worker direct-buy path has no proposal response, so it falls
                        # back to the official purchase epoch as correlation evidence.
                        quote_or_purchase_epoch = (
                            float(proposal_spot_epoch)
                            if _is_finite_number(proposal_spot_epoch)
                            else float(purchase_epoch) if _is_finite_number(purchase_epoch) else None
                        )
                        proposal_epoch_status = (
                            "PROPOSAL_SPOT_MATCHES_PREDICTION"
                            if source_tick_identity_status == "LIVE_TICK_IDENTITY_CONFIRMED"
                            and quote_or_purchase_epoch is not None and _is_finite_number(prediction_epoch)
                            and quote_or_purchase_epoch == float(prediction_epoch)
                            else "PROPOSAL_SPOT_MISMATCH" if quote_or_purchase_epoch is not None and _is_finite_number(prediction_epoch)
                            else "PROPOSAL_SPOT_UNVERIFIED"
                        )
                        purchase_epoch_status = (
                            "PURCHASE_TIME_RECORDED" if _is_finite_number(purchase_epoch)
                            else "PURCHASE_TIME_UNVERIFIED"
                        )
                        # Persist the real one-tick settlement check alongside the forecast's
                        # observed successor. Integer Deriv epochs are compared only as supplied;
                        # no millisecond timestamp or projected tick is fabricated.
                        observed_successor_epoch = (
                            float(successor_tick_audit.get("next_tick_epoch"))
                            if _is_finite_number(successor_tick_audit.get("next_tick_epoch")) else None
                        )
                        settlement_epoch_for_audit = (
                            float(settled_epoch) if _is_finite_number(settled_epoch) else None
                        )
                        successor_tick_audit.update({
                            "expected_settlement_epoch": observed_successor_epoch,
                            "settled_epoch": settlement_epoch_for_audit,
                            "settlement_matches_target": (
                                observed_successor_epoch == settlement_epoch_for_audit
                                if observed_successor_epoch is not None and settlement_epoch_for_audit is not None
                                else None
                            ),
                        })
                        if (
                            stored_decision == direction and isinstance(stored_audit, dict)
                            and math.isfinite(stored_even) and math.isfinite(stored_odd)
                            and abs((stored_even + stored_odd) - 1.0) <= 1e-9
                            and source_tick_identity_status == "LIVE_TICK_IDENTITY_CONFIRMED"
                            and proposal_epoch_status == "PROPOSAL_SPOT_MATCHES_PREDICTION"
                        ):
                            candidate_agents = stored_audit.get("agent_predictions")
                            if isinstance(candidate_agents, list):
                                frozen_agents = candidate_agents
                                forecast_snapshot_status = "FROZEN_SNAPSHOT_CONFIRMED"
                            authoritative_context = str(stored_audit.get("context_key") or context_key or "unknown")
                            authoritative_probability = stored_even if direction == "EVEN" else stored_odd
                            authoritative_votes = int(stored_audit.get("votes_even" if direction == "EVEN" else "votes_odd", votes_for or 0))
                        elif stored_decision != direction:
                            forecast_snapshot_status = "FORECAST_DIRECTION_MISMATCH"
                        elif source_tick_identity_status == "FORECAST_TICK_IDENTITY_MISMATCH":
                            forecast_snapshot_status = "FORECAST_TICK_IDENTITY_MISMATCH"
                        elif proposal_epoch_status == "PROPOSAL_SPOT_MISMATCH":
                            forecast_snapshot_status = "PROPOSAL_SPOT_MISMATCH"
                        else:
                            forecast_snapshot_status = "FORECAST_SOURCE_UNVERIFIED"
                # Trabalha numa cópia: uma falha SQL não pode marcar o contrato como
                # processado apenas na RAM e impedir que a fila do navegador tente de novo.
                candidate_auditor = copy.deepcopy(original_auditor)
                result = candidate_auditor.record_trade(
                    trade_id=contract_id, forecast_id=forecast_id,
                    direction=direction, stake=stake, profit=profit, symbol=symbol,
                    context_key=authoritative_context,
                    prediction_probability=authoritative_probability,
                    ask_price=ask_price,
                    payout=payout,
                    votes_for=authoritative_votes,
                    agent_predictions=frozen_agents,
                )
                trade = result.get("trade")
                if isinstance(trade, dict):
                    if _is_finite_number(entry_epoch) and float(entry_epoch) > 0:
                        trade["entry_epoch"] = float(entry_epoch)
                    if _is_finite_number(settled_epoch) and float(settled_epoch) > 0:
                        # Usa o epoch de encerramento fornecido pela Deriv, não a
                        # hora em que a resposta chegou ao servidor.
                        trade["settled_at"] = float(settled_epoch)
                        for saved_trade in candidate_auditor.trade_history:
                            if str(saved_trade.get("trade_id")) == str(contract_id):
                                saved_trade["settled_at"] = float(settled_epoch)
                    trade["forecast_snapshot_status"] = forecast_snapshot_status
                    trade["prediction_epoch"] = float(prediction_epoch) if _is_finite_number(prediction_epoch) else None
                    trade["purchase_epoch"] = float(purchase_epoch) if _is_finite_number(purchase_epoch) else None
                    trade["proposal_spot_epoch"] = float(proposal_spot_epoch) if _is_finite_number(proposal_spot_epoch) else None
                    trade["proposal_epoch_status"] = proposal_epoch_status
                    trade["purchase_epoch_status"] = purchase_epoch_status
                    trade["deriv_tick_id"] = str(deriv_tick_id) if deriv_tick_id else None
                    trade["tick_source"] = str(tick_source) if tick_source else None
                    trade["source_tick_identity_status"] = source_tick_identity_status
                    trade["successor_tick_audit"] = successor_tick_audit
                    trade["operation_prequential"] = {
                        **(
                            trade.get("operation_prequential", {})
                            if isinstance(trade.get("operation_prequential"), dict) else {}
                        ),
                        "forecast_id": forecast_id,
                        "forecast_snapshot_status": forecast_snapshot_status,
                        "prediction_epoch": float(prediction_epoch) if _is_finite_number(prediction_epoch) else None,
                        "purchase_epoch": float(purchase_epoch) if _is_finite_number(purchase_epoch) else None,
                        "proposal_spot_epoch": float(proposal_spot_epoch) if _is_finite_number(proposal_spot_epoch) else None,
                        "proposal_epoch_status": proposal_epoch_status,
                        "purchase_epoch_status": purchase_epoch_status,
                        "deriv_tick_id": str(deriv_tick_id) if deriv_tick_id else None,
                        "tick_source": str(tick_source) if tick_source else None,
                        "source_tick_identity_status": source_tick_identity_status,
                        "successor_tick_audit": successor_tick_audit,
                        "context_key": authoritative_context,
                    }
                    result["operation_prequential"] = trade["operation_prequential"]
                trade = result.get("trade")
                if result.get("duplicate"):
                    # Recupera um registo que possa ter sido mantido em memória por
                    # uma versão anterior, mas ainda não confirmado na tabela SQL.
                    trade = next(
                        (item for item in candidate_auditor.trade_history
                         if str(item.get("trade_id")) == str(contract_id)),
                        None,
                    )
                    if not isinstance(trade, dict):
                        return {
                            "duplicate": True,
                            "professor": session.auditor.snapshot(),
                            "persistence": self.persistence_status(),
                        }

                cursor = self.db.execute(
                    """INSERT INTO trade_outcomes
                       (client_id, symbol, contract_id, forecast_id, direction, context_key,
                        prediction_probability, ask_price, payout, votes_for, stake, profit,
                        expected_value, trade_brier, operation_prequential_json, outcome, entry_epoch, settled_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(client_id, symbol, contract_id) DO NOTHING""",
                    (
                        client_id, symbol, contract_id, forecast_id, direction,
                        trade.get("context_key"), trade.get("prediction_probability"),
                        trade.get("ask_price"), trade.get("payout"), trade.get("votes_for"),
                        float(stake), float(profit), trade.get("expected_value"),
                        trade.get("trade_brier"),
                        json.dumps(
                            trade.get("operation_prequential", {}),
                            separators=(",", ":"), allow_nan=False,
                        ),
                        str(trade["outcome"]),
                        float(entry_epoch) if _is_finite_number(entry_epoch) and float(entry_epoch) > 0 else None,
                        float(trade["settled_at"]),
                    ),
                )
                if getattr(cursor, "rowcount", 1) == 0:
                    self.db.rollback()
                    return {
                        "duplicate": True,
                        "professor": session.auditor.snapshot(),
                        "persistence": self.persistence_status(),
                    }

                # Persiste o resultado do contrato e o retrato atualizado do Professor
                # sob o mesmo COMMIT; ou ambos são confirmados, ou nenhum é.
                session.auditor = candidate_auditor
                session.updated_at = time.time()
                self._upsert_session_state(session)
                self.db.commit()
                self.model_state_saved = True
                self.prediction_db_saved = True
                self.model_state_error = None
                self.prediction_db_error = None
            except HTTPException:
                try:
                    self.db.rollback()
                except Exception:
                    pass
                session.auditor = original_auditor
                session.updated_at = original_updated_at
                raise
            except ValueError:
                try:
                    self.db.rollback()
                except Exception:
                    pass
                session.auditor = original_auditor
                session.updated_at = original_updated_at
                raise
            except Exception as exc:
                try:
                    self.db.rollback()
                except Exception:
                    pass
                session.auditor = original_auditor
                session.updated_at = original_updated_at
                self.model_state_saved = False
                self.prediction_db_saved = False
                safe_error = " ".join(str(exc).split())[:180] or type(exc).__name__
                self.model_state_error = (
                    "Falha ao confirmar o resultado financeiro DEMO no banco: "
                    f"{type(exc).__name__}: {safe_error}"
                )
                self.prediction_db_error = self.model_state_error
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Não foi possível confirmar o resultado no banco. "
                        f"{type(exc).__name__}: {safe_error}. "
                        "O contrato continua pendente e pode ser reenviado."
                    ),
                ) from exc

            return {
                **result,
                "professor": session.auditor.snapshot(),
                "persistence": self.persistence_status(),
            }

    def _hydrate_ev_evidence(self, session: NeuralSession) -> None:
        if session.ev_evidence_loaded:
            return
        session.ev_evidence_loaded = True
        session.ev_evidence_rows.clear()
        if self.db is None:
            session.ev_evidence_rows.extend(list(session.ensemble_rolling))
            session.ev_evidence_source = "active_session_rolling_fallback"
            return
        try:
            rows = self.db.execute(
                """SELECT p_even, prediction, actual_parity, brier, created_at
                   FROM forecasts
                   WHERE client_id=? AND symbol=? AND architecture_version=?
                     AND status='EVALUATED'
                     AND prediction IN ('EVEN','ODD')
                     AND actual_parity IN ('EVEN','ODD')
                   ORDER BY created_at DESC LIMIT ?""",
                (session.client_id, session.symbol, ARCHITECTURE_VERSION, EV_EVIDENCE_LIMIT),
            ).fetchall()
            for row in reversed(rows):
                p_even = float(row[0])
                decision = str(row[1])
                actual = str(row[2])
                if not math.isfinite(p_even) or not 0.0 <= p_even <= 1.0:
                    continue
                decision_probability = p_even if decision == "EVEN" else 1.0 - p_even
                if not 0.0 <= decision_probability <= 1.0:
                    continue
                session.ev_evidence_rows.append({
                    "decision": decision,
                    "prediction": decision,
                    "decision_probability": decision_probability,
                    "p_even": p_even,
                    "actual_parity": actual,
                    "brier": float(row[3]) if row[3] is not None else None,
                    "created_at": float(row[4]) if row[4] is not None else None,
                })
            if session.ev_evidence_rows:
                session.ev_evidence_source = (
                    "postgresql_prequential_archive"
                    if self.db_backend == "postgresql"
                    else "sqlite_prequential_archive"
                )
                session.ev_evidence_revision = len(session.ev_evidence_rows)
            else:
                session.ev_evidence_rows.extend(list(session.ensemble_rolling))
                session.ev_evidence_source = "active_session_rolling_fallback"
                session.ev_evidence_revision = len(session.ev_evidence_rows)
        except Exception:
            # Um arquivo indisponível nunca é substituído por previsões inventadas.
            # A sessão usa somente o feedback prequential ainda disponível em memória.
            session.ev_evidence_rows.extend(list(session.ensemble_rolling))
            session.ev_evidence_source = "active_session_rolling_fallback"

    def _hydrate_operation_feedback(self, session: NeuralSession) -> None:
        """Reconstrói feedback operacional antigo em lotes usando snapshots congelados."""
        key = (session.client_id, session.symbol)
        if key in self._operation_feedback_hydrated or self.db is None:
            return
        original_auditor = session.auditor
        original_updated_at = session.updated_at
        try:
            candidate = copy.deepcopy(original_auditor)
            total_updated = 0
            while True:
                rows = self.db.execute(
                    """SELECT t.contract_id, t.direction, t.outcome, t.forecast_id,
                              f.prediction, f.audit_json
                       FROM trade_outcomes t
                       LEFT JOIN forecasts f
                         ON f.forecast_id=t.forecast_id
                        AND f.client_id=t.client_id AND f.symbol=t.symbol
                       WHERE t.client_id=? AND t.symbol=?
                         AND (t.operation_prequential_json IS NULL OR t.operation_prequential_json='')
                       ORDER BY t.settled_at ASC LIMIT 1000""",
                    (session.client_id, session.symbol),
                ).fetchall()
                if not rows:
                    break
                updates: list[tuple[str, str]] = []
                for contract_id, direction, outcome, forecast_id, forecast_decision, audit_raw in rows:
                    audit: dict[str, Any] = {}
                    try:
                        decoded = json.loads(audit_raw) if isinstance(audit_raw, str) else audit_raw
                        audit = decoded if isinstance(decoded, dict) else {}
                    except Exception:
                        audit = {}
                    frozen_agents = audit.get("agent_predictions")
                    snapshot_valid = bool(
                        forecast_id
                        and forecast_decision == direction
                        and isinstance(frozen_agents, list)
                    )
                    score = candidate._score_operation_agents(
                        str(contract_id),
                        str(direction),
                        str(outcome),
                        frozen_agents if snapshot_valid else None,
                    )
                    score = {
                        **score,
                        "forecast_id": forecast_id,
                        "context_key": str(audit.get("context_key") or "unknown"),
                        "forecast_snapshot_status": (
                            "FROZEN_SNAPSHOT_CONFIRMED"
                            if snapshot_valid else "FORECAST_SNAPSHOT_UNAVAILABLE"
                        ),
                    }
                    updates.append((
                        json.dumps(score, separators=(",", ":"), allow_nan=False),
                        str(contract_id),
                    ))
                for operation_json, contract_id in updates:
                    self.db.execute(
                        """UPDATE trade_outcomes SET operation_prequential_json=?
                           WHERE client_id=? AND symbol=? AND contract_id=?
                             AND (operation_prequential_json IS NULL OR operation_prequential_json='')""",
                        (operation_json, session.client_id, session.symbol, contract_id),
                    )
                total_updated += len(updates)
                if len(rows) < 1000:
                    break

            if total_updated:
                session.auditor = candidate
                session.updated_at = time.time()
                self._upsert_session_state(session)
                self.db.commit()
            self._operation_feedback_hydrated.add(key)
        except Exception:
            try:
                self.db.rollback()
            except Exception:
                pass
            session.auditor = original_auditor
            session.updated_at = original_updated_at
            self.model_state_saved = False
            self.model_state_error = "O feedback prequential histórico das operações ainda não pôde ser reconstruído."

    def get(self, client_id: str, symbol: str) -> NeuralSession:
        key = (client_id, symbol)
        with self.lock:
            if key not in self.sessions:
                client_keys = {k[0] for k in self.sessions}
                if client_id not in client_keys and len(client_keys) >= MAX_CLIENTS:
                    raise HTTPException(status_code=429, detail="Limite de sessoes neurais atingido.")
                self.sessions[key] = NeuralSession(client_id, symbol)
            session = self.sessions[key]
            self._hydrate_ev_evidence(session)
            self._hydrate_operation_feedback(session)
            session.updated_at = time.time()
            return session

    def save_if_needed(
        self,
        force: bool = False,
        session: NeuralSession | None = None,
    ) -> None:
        with self.lock:
            if session is not None:
                self._persist_session_state(session)
                return
            self.ticks_since_save += 1
            if force or self.ticks_since_save >= 10:
                self._save()
                self.ticks_since_save = 0

    def snapshot(self, client_id: str, symbol: str, forecast_limit: int = 25) -> dict[str, Any]:
        """Retorna um estado completo mesmo antes do primeiro tick em tempo real."""
        with self.lock:
            session = self.get(client_id, symbol)
            history = list(session.history)
            previous = session.last_response if isinstance(session.last_response, dict) else None
            previous_weights = (
                previous.get("ensemble", {}).get("weights", {})
                if previous and isinstance(previous.get("ensemble"), dict)
                else {}
            )
            modules: list[dict[str, Any]] = []
            for window in WINDOWS:
                model = session.models[window]
                metrics = model.recent_metrics()
                ready = len(history) >= min(window, MIN_HISTORY_CONTEXT)
                p_even: float | None = None
                if ready:
                    features = _feature_vector(history, window)
                    raw_probability, _ = model.forward(features)
                    shrink = min(1.0, model.n / float(MIN_EVALUATIONS))
                    p_even = 0.5 + (raw_probability - 0.5) * shrink
                modules.append({
                    "window": window,
                    "ready": ready,
                    "history_ready": ready,
                    "p_even": p_even,
                    "p_odd": (1.0 - p_even) if p_even is not None else None,
                    "vote": ("EVEN" if p_even > 0.5 else "ODD" if p_even < 0.5 else "NEUTRAL") if ready and p_even is not None else "NEUTRAL",
                    "samples": model.n,
                    "recent_n": metrics["recent_n"],
                    "accuracy": metrics["accuracy"],
                    "brier": metrics["brier"],
                    "recent_accuracy": metrics["accuracy"],
                    "recent_brier": metrics["brier"],
                    "lifetime_accuracy": (model.correct / model.n) if model.n else None,
                    "specialization": WINDOW_PROFILES[window]["name"],
                    "feature_scales": list(WINDOW_PROFILES[window]["scales"]),
                    "legacy_metrics": session.legacy_model_metrics.get(str(window)),
                    "ensemble_weight": float(previous_weights.get(str(window), 0.0)),
                })

            recent = list(session.ensemble_rolling)
            recent_accuracy = _mean([x["hit"] for x in recent]) if recent else None
            recent_brier = _mean([x["brier"] for x in recent]) if recent else None
            forecasts, forecast_total = self.recent_forecasts(client_id, symbol, forecast_limit)
            correlation = self.correlation_report(client_id, symbol)
            try:
                model_parameters_valid = all(
                    model._validate_parameters() is None for model in session.models.values()
                )
            except Exception:
                model_parameters_valid = False
            math_ok = bool(model_parameters_valid and session.tick_gaps == 0)
            last_ensemble = previous.get("ensemble") if previous else None
            if not isinstance(last_ensemble, dict):
                last_ensemble = {
                    "p_even": 0.5,
                    "p_odd": 0.5,
                    "confidence": 0.5,
                    "active_windows": sum(1 for item in modules if item["ready"]),
                    "full_ensemble": all(item["ready"] for item in modules),
                    "weights": previous_weights,
                }
            # Migra tambem o sinal em memoria de sessoes que vieram da V3
            # anterior, sem apagar os pesos ja aprendidos.
            if "decision" not in last_ensemble:
                votes_even = sum(1 for item in modules if item["ready"] and item.get("vote") == "EVEN")
                votes_odd = sum(1 for item in modules if item["ready"] and item.get("vote") == "ODD")
                votes_neutral = sum(1 for item in modules if item["ready"] and item.get("vote") not in ("EVEN", "ODD"))
                decision = (
                    "EVEN" if votes_even >= MAJORITY_VOTES_REQUIRED
                    else "ODD" if votes_odd >= MAJORITY_VOTES_REQUIRED
                    else "WAIT"
                )
                last_ensemble = {
                    **last_ensemble,
                    "decision": decision,
                    "votes_even": votes_even,
                    "votes_odd": votes_odd,
                    "votes_neutral": votes_neutral,
                    "votes_required": MAJORITY_VOTES_REQUIRED,
                    "vote_agreement": max(votes_even, votes_odd) / max(1, sum(1 for item in modules if item["ready"])),
                    "decision_probability": (
                        float(last_ensemble.get("p_even", 0.5)) if decision == "EVEN"
                        else float(last_ensemble.get("p_odd", 0.5)) if decision == "ODD"
                        else None
                    ),
                }
            if isinstance(last_ensemble, dict):
                # Reconstrói o sinal salvo pelos votos atuais dos agentes para
                # que o painel restaurado mostre a mesma regra da previsão.
                restored_votes_even = int(last_ensemble.get("votes_even", 0))
                restored_votes_odd = int(last_ensemble.get("votes_odd", 0))
                restored_decision = (
                    "EVEN" if restored_votes_even >= MAJORITY_VOTES_REQUIRED
                    else "ODD" if restored_votes_odd >= MAJORITY_VOTES_REQUIRED
                    else "WAIT"
                )
                last_ensemble = {
                    **last_ensemble,
                    "decision": restored_decision,
                    "decision_probability": (
                        float(last_ensemble.get("p_even", 0.5)) if restored_decision == "EVEN"
                        else float(last_ensemble.get("p_odd", 0.5)) if restored_decision == "ODD"
                        else None
                    ),
                }
            current_agents = (
                last_ensemble.get("professor", {}).get("agent_predictions", [])
                if isinstance(last_ensemble.get("professor"), dict) else []
            )
            intelligence = build_intelligence_report(
                recent,
                session.auditor.trade_history,
                current_probability=last_ensemble.get("decision_probability"),
                current_agents=current_agents,
                current_decision=str(last_ensemble.get("decision", "WAIT")),
                p_even=last_ensemble.get("p_even"),
            )
            intelligence["ev_reference"] = session._live_ev_reference(
                last_ensemble.get("decision_probability"),
                str(last_ensemble.get("decision", "WAIT")),
            )
            ev_ready = intelligence["ev_reference"].get("ready") is True
            intelligence["status"] = (
                "EVIDENCE_READY_FOR_QUOTE_CHECK" if ev_ready else "OBSERVATION_ONLY"
            )
            intelligence["supervisor"] = {
                **(intelligence.get("supervisor") or {}),
                "status": intelligence["status"],
                "ev_gate_can_be_evaluated": ev_ready,
                "ev_evidence_source": intelligence["ev_reference"].get("evidence_source"),
                "ev_archive_rows": intelligence["ev_reference"].get("archive_rows", 0),
            }
            replay_intelligence = (
                session.time_machine_report.get("intelligence")
                if isinstance(session.time_machine_report, dict)
                and isinstance(session.time_machine_report.get("intelligence"), dict)
                else None
            )
            if replay_intelligence is not None:
                # O replay antigo serve apenas como diagnóstico; a mudança de política
                # exige novas comparações pareadas para validar o Challenger atual.
                intelligence["historical_replay"] = {
                    "validation_scope": session.time_machine_report.get(
                        "validation_scope", "historical_diagnostic_only"
                    ),
                    "calibration": replay_intelligence.get("calibration", {}),
                    "contribution": replay_intelligence.get("contribution", {}),
                    "regime": replay_intelligence.get("regime", {}),
                    "uncertainty": replay_intelligence.get("uncertainty", {}),
                    "status": replay_intelligence.get("status", "INSUFFICIENT_DATA"),
                }
            digit_analyst_report = session.digit_analyst.analyze(history, tick_gaps=session.tick_gaps)
            if previous is not None:
                previous = {
                    **previous,
                    "digit_analyst": digit_analyst_report,
                    "ensemble": last_ensemble,
                    "eligible_for_demo_trade": False,
                    "trade_block_reason": "Estado restaurado: aguardando a próxima previsão combinada válida.",
                }

            return {
                "ok": True,
                "symbol": symbol,
                "history_size": len(history),
                "last_seq": session.last_seq,
                "forecast_count": session.ensemble_n,
                "accuracy": session.ensemble_correct / session.ensemble_n if session.ensemble_n else None,
                "recent_accuracy": recent_accuracy,
                "recent_brier": recent_brier,
                "recent_brier_n": len(recent),
                "brier_reference": 0.25,
                "brier_delta": (recent_brier - 0.25) if recent_brier is not None else None,
                "require_brier_improvement": session.require_brier_improvement,
                "brier_policy_initialized": session.brier_policy_initialized,
                "trade_policy_version": TRADE_POLICY_VERSION,
                "statistical_warning": (
                    "EV, Brier, Máquina do Tempo e Arena são diagnósticos; não vetam nem atrasam a previsão 4/6. "
                    "Nenhum resultado histórico ou sintético garante vantagem ou lucro."
                ),
                "tick_gaps": session.tick_gaps,
                "math_errors": session.math_errors,
                "resync_count": session.resync_count,
                "modules": modules,
                "ensemble": last_ensemble,
                "council": session.council.metrics(),
                "professor": session.auditor.snapshot(),
                "regime_intelligence": session.regime_intelligence.snapshot(),
                "prequential_arena": session.prequential_arena.snapshot(),
                "digit_analyst": digit_analyst_report,
                "intelligence": intelligence,
                "time_machine": session.time_machine_report,
                "correlation": correlation,
                "architecture_version": ARCHITECTURE_VERSION,
                "architecture_migrated": session.architecture_migrated,
                "legacy_model_metrics": session.legacy_model_metrics,
                "legacy_ensemble_metrics": session.legacy_ensemble_metrics,
                "last_prediction": previous,
                "ready_for_review": bool(session.ensemble_n >= MIN_EVALUATIONS and all(item["ready"] for item in modules) and math_ok),
                "eligible_for_demo_trade": False,
                "trade_block_reason": (
                    previous.get("trade_block_reason") if previous else
                    "Aguardando a próxima previsão nova; os relatórios históricos são apenas diagnósticos."
                ),
                "math_guard": {
                    "ok": math_ok,
                    "finite_values": True,
                    "dimensions": True,
                    "probability_range": True,
                    "probabilities_sum_to_one": True,
                    "gradient_clipping": True,
                    "tick_gaps": session.tick_gaps,
                    "errors": session.math_errors,
                },
                "forecast_history": forecasts,
                "forecast_total": forecast_total,
                "persistence": self.persistence_status(),
            }

    def runner_sync_snapshot(
        self, client_id: str, symbol: str, forecast_limit: int = 40
    ) -> dict[str, Any]:
        """Snapshot leve e coerente de previsão, histórico e feedback do Professor para o worker."""
        with self.lock:
            session = self.get(client_id, symbol)
            forecasts, total = self.recent_forecasts(client_id, symbol, forecast_limit)
            previous = session.last_response if isinstance(session.last_response, dict) else None
            professor = session.auditor.snapshot()
            return {
                "ok": True,
                "symbol": symbol,
                "last_seq": int(session.last_seq),
                "last_prediction": previous,
                "forecast_history": forecasts,
                "forecast_total": int(total),
                "professor": professor,
                "regime_intelligence": session.regime_intelligence.snapshot(),
                "prequential_arena": session.prequential_arena.snapshot(),
                "operation_prequential": (
                    professor.get("trades", {}).get("operation_prequential", {})
                    if isinstance(professor.get("trades"), dict) else {}
                ),
                "persistence": self.persistence_status(),
                "sync_timestamp": time.time(),
            }

    def reset(self, client_id: str, symbol: str, reset_weights: bool) -> None:
        with self.lock:
            key = (client_id, symbol)
            if key not in self.sessions:
                return
            old = self.sessions[key]
            if reset_weights:
                self.sessions[key] = NeuralSession(client_id, symbol)
            else:
                old.seed([])
            self._save()


NEURAL = NeuralRegistry()


def _diagnostic_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return int(value) if isinstance(value, int) else round(number, 4)


def _build_local_diagnostics_report(registry: NeuralRegistry) -> dict[str, Any]:
    """Cria um relatório allowlist, sem IDs de cliente, tokens ou dados de conta."""
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with registry.lock:
        candidates = list(registry.sessions.items())
        if not candidates:
            persistence = registry.persistence_status()
            return {
                "schema_version": 1,
                "generated_at": generated_at,
                "source": "termux-local-api",
                "mode": "demo-only",
                "available": False,
                "message": "Nenhuma sessão neural ativa foi encontrada. Abra o painel local e aguarde os primeiros ticks.",
                "session_selection": {
                    "policy": "highest_live_sequence_then_prequential_progress",
                    "candidate_sessions": 0,
                    "sessions_with_live_ticks": 0,
                    "candidates": [],
                },
                "health": {
                    "api_bind_scope": "127.0.0.1",
                    "database_backend": persistence.get("database_backend"),
                    "database_connected": bool(persistence.get("database_connected")),
                    "model_state_saved": bool(persistence.get("model_state_saved")),
                    "prediction_history_saved": bool(persistence.get("prediction_history_saved")),
                    "durable_storage": bool(persistence.get("durable_across_redeploys")),
                    "termux_local_storage": bool(persistence.get("termux_local_storage")),
                    "state_load_errors": int(persistence.get("state_load_errors") or 0),
                },
            }
        def session_rank(item: tuple[tuple[str, str], NeuralSession]) -> tuple[int, int, int, int, float]:
            candidate_session = item[1]
            last_response = candidate_session.last_response
            return (
                int(candidate_session.last_seq or 0),
                int(candidate_session.ensemble_n or 0),
                len(candidate_session.history),
                int(isinstance(last_response, dict) and bool(last_response)),
                float(_diagnostic_number(candidate_session.updated_at) or 0.0),
            )

        ranked_candidates = sorted(candidates, key=session_rank, reverse=True)
        key, _ = ranked_candidates[0]
        client_id, symbol = key
        candidate_summaries = []
        for candidate_key, candidate_session in ranked_candidates[:8]:
            candidate_summaries.append({
                "symbol": candidate_key[1],
                "last_seq": int(candidate_session.last_seq or 0),
                "history_size": len(candidate_session.history),
                "prequential_samples": int(candidate_session.ensemble_n or 0),
                "has_live_response": bool(
                    isinstance(candidate_session.last_response, dict)
                    and candidate_session.last_response
                ),
            })
        sessions_with_live_ticks = sum(
            1 for _, candidate_session in candidates
            if int(candidate_session.last_seq or 0) > 0
        )
        session_lock = registry.session_lock(client_id, symbol)

    with session_lock, registry.lock:
        session = registry.sessions.get(key)
        if session is None:
            return {
                "schema_version": 1,
                "generated_at": generated_at,
                "source": "termux-local-api",
                "mode": "demo-only",
                "available": False,
                "message": "A sessão mudou durante a coleta. Execute a exportação novamente.",
            }

        last = session.last_response if isinstance(session.last_response, dict) else {}
        ensemble = last.get("ensemble") if isinstance(last.get("ensemble"), dict) else {}
        timing = last.get("tick_timing") if isinstance(last.get("tick_timing"), dict) else {}
        if not timing and isinstance(last.get("timing"), dict):
            timing = last["timing"]

        module_rows = []
        saved_modules = ensemble.get("modules") if isinstance(ensemble.get("modules"), list) else []
        if saved_modules:
            for item in saved_modules:
                if not isinstance(item, dict):
                    continue
                module_rows.append({
                    "window": item.get("window"),
                    "ready": bool(item.get("ready", False)),
                    "vote": item.get("vote"),
                    "samples": item.get("samples"),
                    "p_even": _diagnostic_number(item.get("p_even")),
                    "p_odd": _diagnostic_number(item.get("p_odd")),
                    "accuracy": _diagnostic_number(item.get("accuracy")),
                    "brier": _diagnostic_number(item.get("brier")),
                })
        else:
            for window in WINDOWS:
                model = session.models.get(window)
                if model is None:
                    continue
                metrics = model.recent_metrics()
                module_rows.append({
                    "window": window,
                    "ready": len(session.history) >= min(window, MIN_HISTORY_CONTEXT),
                    "vote": None,
                    "samples": int(model.n),
                    "p_even": None,
                    "p_odd": None,
                    "accuracy": _diagnostic_number(metrics.get("accuracy")),
                    "brier": _diagnostic_number(metrics.get("brier")),
                })

        tick_timing = {
            name: _diagnostic_number(timing.get(name))
            for name in (
                "lock_wait_ms",
                "model_ms",
                "server_compute_ms",
                "persistence_ms",
                "server_total_ms",
                "worker_to_server_ms",
                "queue_wait_ms",
                "worker_arrival_interval_ms",
                "websocket_dispatch_wait_ms",
                "processor_queue_wait_ms",
            )
            if _diagnostic_number(timing.get(name)) is not None
        }
        latest_tick = {
            "seq": _diagnostic_number(last.get("seq")),
            "digit": _diagnostic_number(last.get("digit")),
            "parity": last.get("parity") if last.get("parity") in {"EVEN", "ODD"} else None,
            "source": last.get("tick_source") if isinstance(last.get("tick_source"), str) else None,
            "timestamp_source": last.get("timestamp_source") if isinstance(last.get("timestamp_source"), str) else None,
            "deriv_epoch": _diagnostic_number(last.get("deriv_epoch")),
            "cadence_valid": bool(last.get("cadence_valid")) if "cadence_valid" in last else None,
            "cadence_interval_ms": _diagnostic_number(last.get("cadence_interval_ms")),
            "timing": tick_timing,
        }
        latest_ensemble = {
            "decision": ensemble.get("decision") if ensemble.get("decision") in {"EVEN", "ODD", "WAIT"} else "WAIT",
            "p_even": _diagnostic_number(ensemble.get("p_even")),
            "p_odd": _diagnostic_number(ensemble.get("p_odd")),
            "decision_probability": _diagnostic_number(ensemble.get("decision_probability")),
            "votes_even": int(ensemble.get("votes_even") or 0),
            "votes_odd": int(ensemble.get("votes_odd") or 0),
            "votes_neutral": int(ensemble.get("votes_neutral") or 0),
            "votes_required": MAJORITY_VOTES_REQUIRED,
            "full_ensemble": bool(ensemble.get("full_ensemble", False)),
            "active_windows": _diagnostic_number(ensemble.get("active_windows")),
            "eligible_for_demo_trade": bool(last.get("eligible_for_demo_trade", False)),
            "trade_block_reason": (
                str(last.get("trade_block_reason") or "")[:220]
                if isinstance(last.get("trade_block_reason"), str) else ""
            ),
            "agents": module_rows,
        }

        forecasts, total = registry.recent_forecasts(client_id, symbol, 8)
        safe_forecasts = []
        for item in forecasts:
            if not isinstance(item, dict):
                continue
            safe_forecasts.append({
                "seq": _diagnostic_number(item.get("seq")),
                "created_at": _diagnostic_number(item.get("created_at")),
                "deriv_epoch": _diagnostic_number(item.get("deriv_epoch")),
                "timestamp_source": item.get("timestamp_source") if isinstance(item.get("timestamp_source"), str) else None,
                "next_tick_status": item.get("next_tick_status") if isinstance(item.get("next_tick_status"), str) else None,
                "prediction": item.get("prediction") if item.get("prediction") in {"EVEN", "ODD", "WAIT"} else None,
                "p_even": _diagnostic_number(item.get("p_even")),
                "p_odd": _diagnostic_number(item.get("p_odd")),
                "status": item.get("status") if isinstance(item.get("status"), str) else None,
                "actual_digit": _diagnostic_number(item.get("actual_digit")),
                "actual_parity": item.get("actual_parity") if item.get("actual_parity") in {"EVEN", "ODD"} else None,
                "hit": item.get("hit") if isinstance(item.get("hit"), bool) else None,
                "brier": _diagnostic_number(item.get("brier")),
            })

        persistence = registry.persistence_status()
        progress_state = (
            "LIVE_TICK_PROCESSED"
            if int(session.last_seq or 0) > 0
            else "HISTORY_LOADED_AWAITING_LIVE_TICK"
            if len(session.history) > 0
            else "NO_TICK_OR_SEED_YET"
        )
        progress_message = {
            "LIVE_TICK_PROCESSED": "O motor já processou ao menos um tick depois da última sincronização do histórico.",
            "HISTORY_LOADED_AWAITING_LIVE_TICK": "O histórico está carregado, mas nenhum tick ao vivo foi processado desde a última sincronização.",
            "NO_TICK_OR_SEED_YET": "Esta sessão ainda não recebeu histórico nem ticks processados.",
        }[progress_state]

        return {
            "schema_version": 1,
            "generated_at": generated_at,
            "source": "termux-local-api",
            "mode": "demo-only",
            "available": True,
            "symbol": symbol,
            "session_selection": {
                "policy": "highest_live_sequence_then_prequential_progress",
                "candidate_sessions": len(candidates),
                "sessions_with_live_ticks": sessions_with_live_ticks,
                "candidates": candidate_summaries,
            },
            "progress": {
                "state": progress_state,
                "message": progress_message,
            },
            "health": {
                "api_bind_scope": "127.0.0.1",
                "database_backend": persistence.get("database_backend"),
                "database_connected": bool(persistence.get("database_connected")),
                "model_state_saved": bool(persistence.get("model_state_saved")),
                "prediction_history_saved": bool(persistence.get("prediction_history_saved")),
                "durable_storage": bool(persistence.get("durable_across_redeploys")),
                "termux_local_storage": bool(persistence.get("termux_local_storage")),
                "state_load_errors": int(persistence.get("state_load_errors") or 0),
                "database_error_present": bool(persistence.get("database_error")),
                "model_state_error_present": bool(persistence.get("model_state_error")),
                "prediction_db_error_present": bool(persistence.get("prediction_db_error")),
            },
            "session": {
                "updated_at": _diagnostic_number(session.updated_at),
                "last_seq": int(session.last_seq),
                "history_size": len(session.history),
                "forecast_count": int(session.ensemble_n),
                "accuracy": _diagnostic_number(
                    session.ensemble_correct / session.ensemble_n if session.ensemble_n else None
                ),
                "tick_gaps": int(session.tick_gaps),
                "math_errors": int(session.math_errors),
                "resync_count": int(session.resync_count),
            },
            "latest_tick": latest_tick,
            "ensemble": latest_ensemble,
            "forecast_history_total": int(total),
            "recent_forecasts": safe_forecasts,
            "safety": {
                "account_mode": "DEMO_ONLY",
                "diagnostics_only": True,
                "can_place_trades": False,
                "contains_deriv_credentials": False,
                "contains_client_session_id": False,
            },
        }


def _require_loopback_diagnostics_request(request: Request) -> None:
    host = request.client.host if request.client is not None else ""
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        # Permite o host sintético do Starlette TestClient, nunca um host de rede real.
        is_loopback = host == "testclient"
    if not is_loopback:
        raise HTTPException(
            status_code=403,
            detail="Diagnóstico local disponível somente por conexão loopback.",
        )


# =============================================================================
# Rotas HTTP
# =============================================================================


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=503, detail="static/index.html nao encontrado na publicacao.")
    return FileResponse(index_file, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@app.get("/sw.js", include_in_schema=False)
async def service_worker() -> FileResponse:
    worker_file = STATIC_DIR / "sw.js"
    if not worker_file.is_file():
        raise HTTPException(status_code=404, detail="Service worker nao encontrado.")
    return FileResponse(
        worker_file,
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
    )



def _runner_db_required() -> _DatabaseAdapter:
    if NEURAL.db is None or NEURAL.db_backend != "postgresql":
        raise HTTPException(
            status_code=503,
            detail="O runner em nuvem exige PostgreSQL externo conectado. A persistencia atual nao confirmou esse requisito.",
        )
    return NEURAL.db


def _runner_encryption() -> Fernet:
    key = os.getenv("RUNNER_ENCRYPTION_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=503,
            detail="O segredo de criptografia do runner ainda nao foi configurado no Render.",
        )
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="A chave de criptografia do runner e invalida.") from exc


def _runner_internal_key() -> str:
    value = os.getenv("RUNNER_INTERNAL_SECRET", "").strip()
    if len(value) < 32:
        raise HTTPException(status_code=503, detail="A chave interna do worker ainda nao foi configurada no Render.")
    return value


def _runner_row_to_dict(row: Any, *, include_ciphertext: bool = False) -> dict[str, Any]:
    settings = row[7]
    state_json = row[16]
    try:
        settings = json.loads(settings) if isinstance(settings, str) else settings
    except (TypeError, ValueError):
        settings = {}
    try:
        state_json = json.loads(state_json) if isinstance(state_json, str) else state_json
    except (TypeError, ValueError):
        state_json = {}
    item = {
        "runner_id": row[0],
        "app_id": row[3],
        "account_id": row[4],
        "client_id": row[5],
        "symbol": row[6],
        "settings": settings if isinstance(settings, dict) else {},
        "desired_state": row[8],
        "status": row[9],
        "created_at": row[10],
        "updated_at": row[11],
        "last_tick_at": row[12],
        "last_error": row[13],
        "balance": row[14],
        "currency": row[15],
        "state": state_json if isinstance(state_json, dict) else {},
        "active_contract": row[17],
        "worker_id": row[18],
        "worker_lease_until": row[19],
    }
    if include_ciphertext:
        item["token_ciphertext"] = row[2]
    return item


def _runner_get_authorized_row(db: _DatabaseAdapter, runner_id: str, control_token: str) -> Any:
    row = db.execute(
        """SELECT runner_id, control_hash, token_ciphertext, app_id, account_id,
                  client_id, symbol, settings_json, desired_state, status,
                  created_at, updated_at, last_tick_at, last_error, balance,
                  currency, state_json, active_contract, worker_id, worker_lease_until
           FROM runner_sessions WHERE runner_id = ?""",
        (runner_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Sessao do runner nao encontrada.")
    supplied = hashlib.sha256(control_token.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(str(row[1]), supplied):
        raise HTTPException(status_code=403, detail="Token de controle do runner invalido.")
    return row


@app.post("/api/runner/start")
async def runner_start(payload: RunnerStartRequest) -> JSONResponse:
    """Armazena um PAT criptografado e inicia automaticamente a sessao DEMO."""
    db = _runner_db_required()
    fernet = _runner_encryption()
    _runner_internal_key()
    accounts = await _fetch_accounts(payload.token, payload.app_id)
    demos = _normalise_demo_accounts(accounts)
    selected = next((item for item in demos if item["account_id"] == payload.account_id), None)
    if selected is None:
        raise HTTPException(status_code=403, detail="A conta selecionada nao foi confirmada como DEMO pela Deriv.")

    runner_id = uuid.uuid4().hex
    control_token = secrets.token_urlsafe(48)
    control_hash = hashlib.sha256(control_token.encode("utf-8")).hexdigest()
    try:
        token_ciphertext = fernet.encrypt(payload.token.encode("utf-8")).decode("ascii")
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Nao foi possivel proteger o PAT para uso no servidor.") from exc
    settings = {
        "stake": float(payload.stake),
        "max_loss": float(payload.max_loss),
        "martingale_multiplier": float(payload.martingale_multiplier),
        "max_martingale_levels": payload.max_martingale_levels,
        "require_brier_improvement": bool(payload.require_brier_improvement),
        "enabled": True,
    }
    initial_state = {
        "trades": 0, "wins": 0, "losses": 0, "pl": 0.0, "lossStreak": 0,
        "martingaleStep": 0, "lastStake": 0.0, "settledIds": [],
        "activeContract": None, "activeContractMeta": None, "buyUncertain": False,
        "lastPrediction": None, "lastTradeSeq": -100000, "lastTradeAt": 0.0,
    }
    now = time.time()
    with NEURAL.lock:
        active = db.execute(
            """SELECT runner_id FROM runner_sessions
               WHERE desired_state IN ('RUNNING', 'PAUSED', 'DISCONNECT')
               ORDER BY created_at DESC LIMIT 1"""
        ).fetchone()
        if active is not None:
            raise HTTPException(
                status_code=409,
                detail="Ja existe uma sessao de runner ativa. Desconecte a sessao anterior antes de iniciar outra.",
            )
        db.execute(
            """INSERT INTO runner_sessions
               (runner_id, control_hash, token_ciphertext, app_id, account_id,
                client_id, symbol, settings_json, desired_state, status,
                created_at, updated_at, state_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', 'CONNECTING', ?, ?, ?)""",
            (
                runner_id, control_hash, token_ciphertext, payload.app_id,
                payload.account_id, payload.client_id, payload.symbol,
                json.dumps(settings, separators=(",", ":"), allow_nan=False),
                now, now, json.dumps(initial_state, separators=(",", ":"), allow_nan=False),
            ),
        )
        db.commit()
    return JSONResponse(
        content={
            "ok": True,
            "mode": "demo",
            "runner_id": runner_id,
            "control_token": control_token,
            "status": "CONNECTING",
            "desired_state": "RUNNING",
            "account_id": payload.account_id,
            "symbol": payload.symbol,
            "message": "Runner DEMO criado e automacao iniciada automaticamente.",
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/runner/control")
def runner_control(payload: RunnerControlRequest) -> JSONResponse:
    db = _runner_db_required()
    with NEURAL.lock:
        row = _runner_get_authorized_row(db, payload.runner_id, payload.control_token)
        desired = {"start": "RUNNING", "pause": "PAUSED", "disconnect": "DISCONNECT"}[payload.action]
        current_status = str(row[9])
        if current_status == "STOPPED":
            raise HTTPException(status_code=409, detail="Esta sessao do runner ja foi encerrada.")
        db.execute(
            "UPDATE runner_sessions SET desired_state = ?, updated_at = ? WHERE runner_id = ?",
            (desired, time.time(), payload.runner_id),
        )
        db.commit()
    return JSONResponse(
        content={
            "ok": True,
            "runner_id": payload.runner_id,
            "desired_state": desired,
            "message": (
                "Automacao DEMO ativada no servidor." if desired == "RUNNING" else
                "Automacao pausada no servidor; contratos ja abertos continuam sendo acompanhados." if desired == "PAUSED" else
                "Desconexao solicitada; o worker aguardara a liquidacao de um contrato aberto."
            ),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/runner/status")
def runner_status(payload: RunnerStatusRequest) -> JSONResponse:
    db = _runner_db_required()
    with NEURAL.lock:
        row = _runner_get_authorized_row(db, payload.runner_id, payload.control_token)
        item = _runner_row_to_dict(row)
        legacy_events = item["state"].get("events", []) if isinstance(item["state"], dict) else []
        legacy_purchase_events = [
            event for event in legacy_events
            if isinstance(event, dict)
            and str(event.get("type", "")) in RUNNER_PURCHASE_EVENT_TYPES | RUNNER_RESULT_EVENT_TYPES
        ]
        # Migra somente notificações de compra e liquidações para o diário visível.
        inserted_legacy = NEURAL._persist_runner_event_rows(
            payload.runner_id, legacy_purchase_events
        )
        if inserted_legacy:
            db.commit()
        event_types = tuple(sorted(RUNNER_PURCHASE_EVENT_TYPES))
        placeholders = ",".join("?" for _ in event_types)
        event_count = int(db.execute(
            f"SELECT COUNT(*) FROM runner_events WHERE runner_id=? AND event_type IN ({placeholders})",
            (payload.runner_id, *event_types),
        ).fetchone()[0])
        max_event_row = db.execute(
            "SELECT COALESCE(MAX(event_seq),0) FROM runner_events WHERE runner_id=?",
            (payload.runner_id,),
        ).fetchone()
        event_seq = int(max_event_row[0] or 0)
        telemetry_rows = db.execute(
            """SELECT forecast_id,seq,created_at,timing_json
               FROM runner_tick_telemetry
               WHERE runner_id=?
               ORDER BY seq DESC LIMIT 100""",
            (payload.runner_id,),
        ).fetchall()[::-1]
        tick_telemetry_history = []
        for telemetry_row in telemetry_rows:
            try:
                telemetry_timing = json.loads(telemetry_row[3]) if telemetry_row[3] else {}
            except (TypeError, ValueError):
                telemetry_timing = {}
            if isinstance(telemetry_timing, dict):
                tick_telemetry_history.append({
                    "forecast_id": str(telemetry_row[0]),
                    "seq": int(telemetry_row[1]),
                    "created_at": float(telemetry_row[2]),
                    "timing": telemetry_timing,
                })
        if int(payload.since_event_seq) <= 0:
            event_rows = db.execute(
                f"""SELECT event_seq,event_id,created_at,event_type,message,details_json
                    FROM runner_events WHERE runner_id=? AND event_type IN ({placeholders})
                    ORDER BY event_seq DESC LIMIT 200""",
                (payload.runner_id, *event_types),
            ).fetchall()[::-1]
        else:
            event_rows = db.execute(
                f"""SELECT event_seq,event_id,created_at,event_type,message,details_json
                    FROM runner_events WHERE runner_id=? AND event_seq>? AND event_type IN ({placeholders})
                    ORDER BY event_seq ASC LIMIT 200""",
                (payload.runner_id, int(payload.since_event_seq), *event_types),
            ).fetchall()
        synced_events = []
        for event_row in event_rows:
            try:
                details = json.loads(event_row[5]) if event_row[5] else {}
            except (TypeError, ValueError):
                details = {}
            synced_events.append({
                "id": int(event_row[0]),
                "event_id": str(event_row[1]),
                "at": float(event_row[2]),
                "type": str(event_row[3]),
                "message": str(event_row[4]),
                "details": details if isinstance(details, dict) else {},
            })
        session_state = dict(item["state"]) if isinstance(item["state"], dict) else {}
        session_state["events"] = synced_events
        session_state["tick_telemetry_history"] = tick_telemetry_history
        if tick_telemetry_history:
            latest_telemetry = tick_telemetry_history[-1]
            session_state["lastTickTelemetry"] = {
                **latest_telemetry["timing"],
                "forecast_id": latest_telemetry["forecast_id"],
                "seq": latest_telemetry["seq"],
            }
        session_state["eventSeq"] = max(
            int(session_state.get("eventSeq", 0) or 0), event_seq
        )
        result_rows = db.execute(
            """SELECT event_seq,event_id,created_at,event_type,message,details_json
               FROM runner_events
               WHERE runner_id=? AND event_type='TRADE_SETTLED'
               ORDER BY event_seq DESC LIMIT 100""",
            (payload.runner_id,),
        ).fetchall()[::-1]
        trade_results = []
        for result_row in result_rows:
            try:
                result_details = json.loads(result_row[5]) if result_row[5] else {}
            except (TypeError, ValueError):
                result_details = {}
            trade_results.append({
                "id": int(result_row[0]),
                "event_id": str(result_row[1]),
                "at": float(result_row[2]),
                "type": str(result_row[3]),
                "message": str(result_row[4]),
                "details": result_details if isinstance(result_details, dict) else {},
            })
        session_state["trade_results"] = trade_results
        # O snapshot neural completo só é montado na restauração inicial solicitada
        # pelo painel. Polls normais não competem pelo lock usado nos ticks.
        neural_sync = (
            NEURAL.runner_sync_snapshot(item["client_id"], item["symbol"], forecast_limit=40)
            if payload.include_neural else None
        )
    return JSONResponse(
        content={
            "ok": True,
            "mode": "demo",
            "runner_id": item["runner_id"],
            "symbol": item["symbol"],
            "account_id": item["account_id"],
            "desired_state": item["desired_state"],
            "status": item["status"],
            "last_tick_at": item["last_tick_at"],
            "last_error": item["last_error"],
            "balance": item["balance"],
            "currency": item["currency"],
            "session": session_state,
            "settings": item["settings"],
            "active_contract": item["active_contract"],
            "event_seq": event_seq,
            "event_count": event_count,
            "events_has_more": bool(len(synced_events) == 200 and int(payload.since_event_seq) > 0),
            "neural_sync": neural_sync,
            "server_sync_at": time.time(),
            "worker_online": bool(item["worker_id"] and item["worker_lease_until"] and float(item["worker_lease_until"]) >= time.time()),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws/runner/{runner_id}")
async def runner_live_websocket(websocket: WebSocket, runner_id: str) -> None:
    """Canal push autenticado para previsões de cada tick e eventos de compra."""
    global _runner_stream_loop
    await websocket.accept()
    queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    registered = False
    try:
        auth_message = await asyncio.wait_for(websocket.receive_json(), timeout=8.0)
        control_token = (
            str(auth_message.get("control_token", ""))
            if isinstance(auth_message, dict) else ""
        )
        db = _runner_db_required()
        with NEURAL.lock:
            row = _runner_get_authorized_row(db, runner_id, control_token)
            item = _runner_row_to_dict(row)
            session = NEURAL.get(item["client_id"], item["symbol"])
            latest = session.last_response if isinstance(session.last_response, dict) else None
            saved_telemetry = (
                item["state"].get("lastTickTelemetry")
                if isinstance(item.get("state"), dict) else None
            )
        _runner_stream_loop = asyncio.get_running_loop()
        with _runner_stream_lock:
            _runner_stream_clients.setdefault(runner_id, set()).add(queue)
            registered = True
        await websocket.send_json({"type": "ready", "runner_id": runner_id})
        initial = _runner_live_message(
            runner_id,
            item["symbol"],
            latest,
            saved_telemetry if isinstance(saved_telemetry, dict) else None,
        )
        if initial is not None:
            await websocket.send_json(initial)
        while True:
            message = await asyncio.wait_for(queue.get(), timeout=30.0)
            await websocket.send_json(message)
    except WebSocketDisconnect:
        pass
    except asyncio.TimeoutError:
        try:
            await websocket.close(code=4408)
        except Exception:
            pass
    except HTTPException:
        try:
            await websocket.close(code=4401)
        except Exception:
            pass
    except Exception:
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
    finally:
        if registered:
            with _runner_stream_lock:
                clients = _runner_stream_clients.get(runner_id)
                if clients is not None:
                    clients.discard(queue)
                    if not clients:
                        _runner_stream_clients.pop(runner_id, None)


@app.post("/api/runner/internal/lease")
def runner_internal_lease(
    payload: RunnerWorkerLeaseRequest,
    x_runner_key: str | None = Header(default=None, alias="X-Runner-Key"),
) -> Response:
    expected = _runner_internal_key()
    if not x_runner_key or not hmac.compare_digest(x_runner_key, expected):
        raise HTTPException(status_code=403, detail="Acesso interno do worker negado.")
    db = _runner_db_required()
    now = time.time()
    with NEURAL.lock:
        if payload.runner_id:
            row = db.execute(
                """SELECT runner_id, control_hash, token_ciphertext, app_id, account_id,
                          client_id, symbol, settings_json, desired_state, status,
                          created_at, updated_at, last_tick_at, last_error, balance,
                          currency, state_json, active_contract, worker_id, worker_lease_until
                   FROM runner_sessions WHERE runner_id = ? AND desired_state <> 'STOPPED'""",
                (payload.runner_id,),
            ).fetchone()
        else:
            row = db.execute(
                """SELECT runner_id, control_hash, token_ciphertext, app_id, account_id,
                          client_id, symbol, settings_json, desired_state, status,
                          created_at, updated_at, last_tick_at, last_error, balance,
                          currency, state_json, active_contract, worker_id, worker_lease_until
                   FROM runner_sessions
                   WHERE desired_state <> 'STOPPED'
                     AND (worker_id IS NULL OR worker_id = ? OR worker_lease_until < ?)
                   ORDER BY created_at ASC LIMIT 1""",
                (payload.worker_id, now),
            ).fetchone()
        if row is None:
            return Response(status_code=204)
        owner = row[18]
        lease_until = float(row[19] or 0)
        if owner and owner != payload.worker_id and lease_until >= now:
            return Response(status_code=204)
        db.execute(
            """UPDATE runner_sessions
               SET worker_id = ?, worker_lease_until = ?, updated_at = ?
               WHERE runner_id = ?""",
            (payload.worker_id, now + 30.0, now, row[0]),
        )
        db.commit()
        item = _runner_row_to_dict(row, include_ciphertext=True)
        item["worker_id"] = payload.worker_id
        item["worker_lease_until"] = now + 30.0
    return JSONResponse(content={"ok": True, "session": item}, headers={"Cache-Control": "no-store"})


@app.post("/api/runner/internal/update")
def runner_internal_update(
    payload: RunnerWorkerUpdateRequest,
    x_runner_key: str | None = Header(default=None, alias="X-Runner-Key"),
) -> JSONResponse:
    expected = _runner_internal_key()
    if not x_runner_key or not hmac.compare_digest(x_runner_key, expected):
        raise HTTPException(status_code=403, detail="Acesso interno do worker negado.")
    db = _runner_db_required()
    now = time.time()
    with NEURAL.lock:
        row = db.execute(
            "SELECT worker_id, worker_lease_until FROM runner_sessions WHERE runner_id = ?",
            (payload.runner_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Sessao do runner nao encontrada.")
        if row[0] != payload.worker_id or float(row[1] or 0) < now:
            raise HTTPException(status_code=409, detail="Lease do worker expirado ou pertencente a outra instancia.")
        assignments = [
            "status = ?",
            "updated_at = ?",
            "worker_lease_until = ?",
        ]
        values: list[Any] = [payload.status, now, now + 30.0]
        if payload.desired_state is not None:
            assignments.append("desired_state = ?")
            values.append(payload.desired_state)
        if payload.state is not None:
            assignments.append("state_json = ?")
            values.append(json.dumps(payload.state, separators=(",", ":"), allow_nan=False))
        if payload.last_tick_at is not None:
            assignments.append("last_tick_at = ?")
            values.append(float(payload.last_tick_at))
        if "last_error" in payload.model_fields_set:
            assignments.append("last_error = ?")
            values.append(payload.last_error)
        if payload.balance is not None:
            assignments.append("balance = ?")
            values.append(float(payload.balance))
        if payload.currency is not None:
            assignments.append("currency = ?")
            values.append(payload.currency)
        if "active_contract" in payload.model_fields_set:
            assignments.append("active_contract = ?")
            values.append(payload.active_contract)
        if payload.status == "STOPPED" or payload.desired_state == "STOPPED":
            assignments.extend(["token_ciphertext = NULL", "worker_id = NULL", "worker_lease_until = NULL"])
        values.append(payload.runner_id)
        db.execute(
            f"UPDATE runner_sessions SET {', '.join(assignments)} WHERE runner_id = ?",
            tuple(values),
        )
        events_to_push = [
            event for event in (payload.state.get("events", []) if isinstance(payload.state, dict) else [])
            if isinstance(event, dict)
            and str(event.get("type", "")) in RUNNER_PURCHASE_EVENT_TYPES | RUNNER_RESULT_EVENT_TYPES
        ]
        persisted_telemetry_seq = 0
        if payload.state is not None:
            NEURAL._persist_runner_event_rows(
                payload.runner_id, payload.state.get("events")
            )
            persisted_telemetry_seq = NEURAL._persist_runner_tick_telemetry(
                payload.runner_id, payload.state.get("tickTelemetryHistory")
            )
        persisted_telemetry_row = db.execute(
            "SELECT COALESCE(MAX(seq),0) FROM runner_tick_telemetry WHERE runner_id=?",
            (payload.runner_id,),
        ).fetchone()
        persisted_telemetry_seq = max(
            persisted_telemetry_seq, int(persisted_telemetry_row[0] or 0)
        )
        persisted_event_row = db.execute(
            "SELECT COALESCE(MAX(event_seq),0) FROM runner_events WHERE runner_id=?",
            (payload.runner_id,),
        ).fetchone()
        persisted_event_seq = int(persisted_event_row[0] or 0)
        db.commit()
    for event in events_to_push:
        _broadcast_runner_stream(
            payload.runner_id,
            {"type": "runner_event", "event": event},
        )
    return JSONResponse(
        content={
            "ok": True,
            "updated_at": now,
            "persisted_event_seq": persisted_event_seq,
            "persisted_telemetry_seq": persisted_telemetry_seq,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(
        content={
            "status": "ok",
            "app": "Albert Einstein AI - Deriv Even/Odd",
            "mode": "demo-only",
            "neural_engine": "18-agents-plus-evidence-first-einstein-intelligence-v6",
            "intelligence_modules": [
                "leave-one-agent-and-group-out-contribution",
                "prequential-probability-calibration-and-uncertainty",
                "newey-west-regime-diagnostics",
                "conservative-expected-value-diagnostics",
                "newey-west-professor-promotion",
                "economic-and-data-integrity-supervisor",
            ],
            "ev_calibration_minimum_samples": 30,
            "ev_minimum_margin_rate": 0.02,
            "professor_einstein_version": ProfessorEinstein.VERSION,
            "trade_direction": "equal-weight-six-core-agents-4-of-6-with-median-probability-confirmation",
            "majority_votes_required": MAJORITY_VOTES_REQUIRED,
            "decision_policy_version": DECISION_POLICY_VERSION,
            "windows": list(WINDOWS),
            "architecture_version": ARCHITECTURE_VERSION,
            "feature_count": FEATURE_COUNT,
            "correlation_minimum_samples": MIN_CORRELATION_SAMPLES,
            "minimum_evaluations": MIN_EVALUATIONS,
            "trade_mode": "high-frequency-demo-only",
            "trade_policy_version": TRADE_POLICY_VERSION,
            "server_runner_available": bool(NEURAL.db_backend == "postgresql" and os.getenv("RUNNER_ENCRYPTION_KEY") and os.getenv("RUNNER_INTERNAL_SECRET") and os.getenv("RUNNER_WORKER_ENABLED", "").strip().lower() in {"1", "true", "yes"}),
            "correlation_refresh_every": CORRELATION_REFRESH_EVERY,
            "state_save_interval_ticks": 1,
            "database_backend": NEURAL.db_backend,
            "max_tick_batch": MAX_TICK_BATCH,
            "prediction_storage": NEURAL.persistence_status(),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/local-diagnostics")
def local_diagnostics(request: Request) -> JSONResponse:
    """Exportação allowlist de diagnóstico, somente leitura e restrita a loopback."""
    _require_loopback_diagnostics_request(request)
    return JSONResponse(
        content=_build_local_diagnostics_report(NEURAL),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.post("/api/accounts")
async def get_demo_accounts(credentials: Credentials) -> JSONResponse:
    records = await _fetch_accounts(credentials.token, credentials.app_id)
    demos = _normalise_demo_accounts(records)
    return JSONResponse(content={"accounts": demos}, headers={"Cache-Control": "no-store"})


@app.post("/api/otp")
async def create_demo_otp(payload: OTPRequest) -> JSONResponse:
    # Revalida a conta no proprio endpoint de OTP; nao confia apenas no filtro da interface.
    records = await _fetch_accounts(payload.token, payload.app_id)
    demos = _normalise_demo_accounts(records)
    if not any(item["account_id"] == payload.account_id for item in demos):
        raise HTTPException(status_code=403, detail="Conta nao autorizada: somente contas DEMO explicitamente identificadas.")

    endpoint = f"{API_BASE}/trading/v1/options/accounts/{quote(payload.account_id, safe='')}/otp"
    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            follow_redirects=False,
            trust_env=True,
        ) as client:
            response = await client.post(endpoint, headers=_headers(payload.token, payload.app_id))
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="A Deriv demorou para gerar a conexao demo.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Nao foi possivel solicitar a conexao demo a Deriv.") from exc

    body = _parse_json_response(response)
    if not response.is_success:
        raise _upstream_http_error(response, body)
    data = body.get("data") if isinstance(body, dict) else None
    ws_url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(ws_url, str) or not ws_url:
        raise HTTPException(status_code=502, detail="A Deriv nao devolveu uma URL WebSocket valida.")

    try:
        parsed = urlsplit(ws_url)
        query = parse_qs(parsed.query, keep_blank_values=True)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="URL WebSocket malformada recebida da Deriv.") from exc

    otp_values = query.get("otp", [])
    is_demo_url = (
        parsed.scheme == "wss"
        and parsed.hostname == "api.derivws.com"
        and parsed.port is None
        and parsed.path == "/trading/v1/options/ws/demo"
        and len(otp_values) == 1
        and bool(otp_values[0])
        and not parsed.username
        and not parsed.password
        and not parsed.fragment
    )
    if not is_demo_url:
        raise HTTPException(status_code=403, detail="Conexao bloqueada: a Deriv nao retornou URL exclusiva de DEMO.")
    return JSONResponse(
        content={"url": ws_url, "mode": "demo"},
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


# As rotas neurais executam cálculo/modelagem e I/O de banco sincronamente.
# Mantê-las como def faz o FastAPI despachá-las no thread pool, sem bloquear
# o event loop que atende /api/health e as demais conexões durante um replay pesado.
@app.post("/api/neural/seed")
def neural_seed(payload: NeuralSeedRequest) -> JSONResponse:
    """Inicializa o contexto sem bloquear o lock global durante o replay walk-forward."""
    with NEURAL.session_lock(payload.client_id, payload.symbol):
        # Capture only the state needed to decide whether a replay is required.
        # Expensive replay runs on a detached session, outside NEURAL.lock.
        with NEURAL.lock:
            session = NEURAL.get(payload.client_id, payload.symbol)
            had_previous_state = bool(
                session.ensemble_n
                or session.council.n
                or any(model.n for model in session.models.values())
                or session.last_response
            )
            cached_time_machine = isinstance(session.time_machine_report, dict)
            expected_last_seq = int(session.last_seq)

        prepared_time_machine: dict[str, Any] | None = None
        prepared_trainer: NeuralSession | None = None
        if not (had_previous_state and cached_time_machine):
            prepared_trainer = NeuralSession(payload.client_id, payload.symbol)
            try:
                prepared_time_machine = prepared_trainer._run_time_machine(
                    payload.digits, adopt=not had_previous_state
                )
            except (ArithmeticError, OverflowError, ValueError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail="A preparação walk-forward do motor neural falhou. A sessão ativa foi preservada.",
                ) from exc

        # Only the short state swap, feedback sync and persistence run under the
        # registry lock. Same-session tick routes use this same per-session lock.
        with NEURAL.lock:
            session = NEURAL.get(payload.client_id, payload.symbol)
            if int(session.last_seq) != expected_last_seq:
                raise HTTPException(
                    status_code=409,
                    detail="A sessão neural mudou durante a preparação. Reenvie o histórico antes de operar.",
                )
            seed_info = session.seed(
                payload.digits,
                prepared_time_machine=prepared_time_machine,
                prepared_trainer=prepared_trainer,
            )
            if seed_info.get("interrupted_forecast_id"):
                NEURAL._write_prediction_events(
                    payload.client_id, payload.symbol, None, None,
                    str(seed_info["interrupted_forecast_id"]), session=session,
                )
            else:
                NEURAL._persist_session_state(session)
            result = NEURAL.snapshot(payload.client_id, payload.symbol, 30)
            result.update({
                "resumed": bool(seed_info.get("resumed")),
                "time_machine": seed_info.get("time_machine"),
                "training_ms": seed_info.get("training_ms"),
                "message": (
                    "Estado neural restaurado; replay diagnóstico reutilizado ou executado fora do lock global."
                    if seed_info.get("resumed") else
                    "Histórico Deriv reproduzido em ordem cronológica; o modelo inicial foi preparado fora do lock global."
                ),
            })
            return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/tick")
def neural_tick(
    payload: NeuralTickRequest,
    x_runner_key: str | None = Header(default=None, alias="X-Runner-Key"),
) -> JSONResponse:
    """Calcula o sinal e o publica antes do I/O de persistência."""
    if payload.runner_id:
        expected = _runner_internal_key()
        if not x_runner_key or not hmac.compare_digest(x_runner_key, expected):
            raise HTTPException(status_code=403, detail="Acesso interno do worker negado.")

    source_tick_id = str(payload.deriv_tick_id or '').strip()
    if payload.runner_id:
        # O worker autenticado encaminha somente eventos tick recebidos do stream.
        source_tick_id = source_tick_id or (f'{payload.symbol}:{payload.deriv_epoch}' if payload.deriv_epoch is not None else '')
        tick_source = 'worker_live_subscription'
        live_source_valid = bool(payload.deriv_epoch is not None and source_tick_id)
    else:
        tick_source = 'live_subscription'
        expected_tick_id = f'{payload.symbol}:{payload.deriv_epoch}' if payload.deriv_epoch is not None else ''
        live_source_valid = bool(payload.deriv_tick_source == 'live_subscription' and source_tick_id == expected_tick_id)
    if not live_source_valid:
        raise HTTPException(status_code=422, detail='Tick rejeitado: a origem não corresponde a uma assinatura ao vivo identificada da Deriv.')

    tick_clock = {
        "symbol": payload.symbol,
        "tick_received_at": (
            float(payload.tick_received_at) if _is_finite_number(payload.tick_received_at)
            else float(payload.worker_received_at) if _is_finite_number(payload.worker_received_at)
            else None
        ),
        "tick_received_monotonic_ms": (
            float(payload.tick_received_monotonic_ms)
            if _is_finite_number(payload.tick_received_monotonic_ms) else None
        ),
        "tick_received_monotonic_source": (
            str(payload.tick_received_monotonic_source)[:40]
            if payload.tick_received_monotonic_source else None
        ),
        "deriv_server_time": int(payload.deriv_server_time) if isinstance(payload.deriv_server_time, int) and payload.deriv_server_time > 0 else None,
        "deriv_server_time_at_tick": float(payload.deriv_server_time_at_tick) if _is_finite_number(payload.deriv_server_time_at_tick) else None,
        "tick_age_ms": float(payload.tick_age_ms) if _is_finite_number(payload.tick_age_ms) else None,
        "local_clock_offset_ms": float(payload.local_clock_offset_ms) if _is_finite_number(payload.local_clock_offset_ms) else None,
        "clock_sync_rtt_ms": float(payload.clock_sync_rtt_ms) if _is_finite_number(payload.clock_sync_rtt_ms) else None,
        "clock_sync_uncertainty_ms": float(payload.clock_sync_uncertainty_ms) if _is_finite_number(payload.clock_sync_uncertainty_ms) else None,
        "neural_queue_delay_ms": float(payload.neural_queue_delay_ms) if _is_finite_number(payload.neural_queue_delay_ms) else None,
        "clock_source": "DERIV_TIME_ENDPOINT" if payload.deriv_server_time is not None else "UNSYNCED",
    }
    request_started = time.perf_counter()
    request_started_wall = time.time()
    lock_started = time.perf_counter()
    with NEURAL.session_lock(payload.client_id, payload.symbol), NEURAL.lock:
        lock_wait_ms = (time.perf_counter() - lock_started) * 1000.0
        session = NEURAL.get(payload.client_id, payload.symbol)
        cadence_interval_ms = (
            payload.deriv_tick_interval_ms
            if payload.deriv_tick_interval_ms is not None
            else payload.worker_tick_interval_ms
        )
        cadence_valid = bool(
            payload.deriv_epoch is not None
            and live_source_valid
            and _is_valid_deriv_tick_interval(cadence_interval_ms)
        )
        model_started = time.perf_counter()
        try:
            previous_pending_forecast = (
                copy.deepcopy(session.ensemble_pending)
                if isinstance(session.ensemble_pending, dict) else None
            )
            result = session.process_tick(
                payload.seq, payload.digit, allow_forecast=cadence_valid
            )

            # A previsão anterior só recebe o tick sucessor quando esse tick
            # realmente chega pela assinatura ao vivo e resolve a sequência exata.
            resolved_forecast = result.get("resolved_forecast")
            if (
                isinstance(resolved_forecast, dict)
                and isinstance(previous_pending_forecast, dict)
                and str(resolved_forecast.get("forecast_id") or "")
                    == str(previous_pending_forecast.get("forecast_id") or "")
                and int(resolved_forecast.get("target_seq", 0) or 0) == int(payload.seq)
                and int(resolved_forecast.get("seq", 0) or 0) + 1 == int(payload.seq)
                and payload.deriv_epoch is not None
            ):
                successor_audit = {
                    "next_tick_symbol": payload.symbol,
                    "next_tick_epoch": float(payload.deriv_epoch),
                    "next_tick_identity": source_tick_id,
                    "next_tick_source": tick_source,
                    "next_tick_received_at": tick_clock.get("tick_received_at"),
                    "next_tick_received_monotonic_ms": tick_clock.get("tick_received_monotonic_ms"),
                    "next_tick_received_monotonic_source": tick_clock.get("tick_received_monotonic_source"),
                    "next_tick_relation": "IMMEDIATE_SUCCESSOR_SEQUENCE",
                    "next_tick_status": "OBSERVED",
                }
                resolved_forecast.update(successor_audit)
                resolved_audit = (
                    dict(resolved_forecast.get("audit"))
                    if isinstance(resolved_forecast.get("audit"), dict) else {}
                )
                resolved_audit.update(successor_audit)
                resolved_forecast["audit"] = resolved_audit

            source_forecast = result.get("new_forecast")
            if cadence_valid and isinstance(source_forecast, dict):
                # O epoch de origem é sempre o valor oficial recebido da Deriv.
                # O horário do sucessor permanece ausente até o próximo tick real.
                source_epoch = float(payload.deriv_epoch)
                origin_audit = {
                    "symbol": payload.symbol,
                    "forecast_id": source_forecast.get("forecast_id"),
                    "deriv_epoch": source_epoch,
                    "deriv_tick_id": source_tick_id,
                    "tick_source": tick_source,
                    "timestamp_source": "DERIV_LIVE_TICK",
                    "tick_received_at": tick_clock.get("tick_received_at"),
                    "tick_received_monotonic_ms": tick_clock.get("tick_received_monotonic_ms"),
                    "tick_received_monotonic_source": tick_clock.get("tick_received_monotonic_source"),
                    "next_tick_epoch": None,
                    "next_tick_identity": None,
                    "next_tick_status": "WAITING_FOR_ACTUAL_SUCCESSOR",
                }
                tick_clock["forecast_id"] = source_forecast.get("forecast_id")
                tick_clock["tick_identity"] = source_tick_id
                tick_clock["next_tick_status"] = "WAITING_FOR_ACTUAL_SUCCESSOR"
                source_forecast.update({
                    **origin_audit,
                    "created_at": source_epoch,
                    "tick_clock": dict(tick_clock),
                })
                source_audit = (
                    dict(source_forecast.get("audit"))
                    if isinstance(source_forecast.get("audit"), dict) else {}
                )
                source_audit.update(origin_audit)
                source_audit["tick_clock"] = dict(tick_clock)
                source_forecast["audit"] = source_audit

                # O estado pendente precisa carregar a mesma identidade para que
                # o feedback receba o sucessor exato sem depender da interface.
                pending = session.ensemble_pending
                if (
                    isinstance(pending, dict)
                    and str(pending.get("forecast_id") or "")
                        == str(source_forecast.get("forecast_id") or "")
                ):
                    pending.update(origin_audit)
                    pending["audit"] = copy.deepcopy(source_audit)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ArithmeticError, OverflowError) as exc:
            NEURAL.save_if_needed(force=True)
            raise HTTPException(
                status_code=503,
                detail="Neural Math Guardian bloqueou o calculo. Nenhum sinal de operacao foi autorizado.",
            ) from exc
        model_ms = (time.perf_counter() - model_started) * 1000.0
        result["tick_source"] = tick_source
        result["deriv_tick_id"] = source_tick_id
        result["deriv_epoch"] = payload.deriv_epoch
        result["timestamp_source"] = 'DERIV_LIVE_TICK'
        # O fingerprint é imutável para a sequência. Se o cliente perder a resposta
        # HTTP e repetir exatamente o mesmo tick, process_tick devolve este resultado
        # sem avançar pesos, sequência, forecast ou feedback pela segunda vez.
        if not result.get("duplicate"):
            result["request_identity"] = {
                "client_id": payload.client_id,
                "symbol": payload.symbol,
                "seq": payload.seq,
                "digit": payload.digit,
                "deriv_epoch": payload.deriv_epoch,
                "deriv_tick_id": source_tick_id,
                "deriv_tick_source": tick_source,
            }
        result["cadence_valid"] = cadence_valid
        result["cadence_interval_ms"] = (
            float(cadence_interval_ms)
            if _is_finite_number(cadence_interval_ms) else None
        )
        result["tick_clock"] = tick_clock

        # O worker e o painel recebem o resultado assim que o cálculo termina.
        # A gravação do histórico continua obrigatória, mas não segura a exibição
        # do sinal recém-calculado no WebSocket.
        if payload.runner_id and not result.get("duplicate") and result.get("new_forecast"):
            ensemble = result.get("ensemble") if isinstance(result.get("ensemble"), dict) else {}
            professor = ensemble.get("professor") if isinstance(ensemble.get("professor"), dict) else {}
            forecast = result.get("new_forecast") if isinstance(result.get("new_forecast"), dict) else {}
            server_compute_ms = lock_wait_ms + model_ms
            live_timing = {
                "lock_wait_ms": round(lock_wait_ms, 2),
                "model_ms": round(model_ms, 2),
                "server_compute_ms": round(server_compute_ms, 2),
                "persistence_ms": None,
                "server_total_ms": None,
                "worker_to_server_ms": (
                    round(max(0.0, (request_started_wall - payload.worker_received_at) * 1000.0), 2)
                    if payload.worker_received_at is not None else None
                ),
                "deriv_epoch": payload.deriv_epoch,
                "forecast_epoch": (
                    source_forecast.get("deriv_epoch")
                    if isinstance(source_forecast, dict) else None
                ),
                "deriv_tick_id": source_tick_id,
                "tick_source": tick_source,
                "deriv_tick_interval_ms": (
                    float(cadence_interval_ms)
                    if _is_finite_number(cadence_interval_ms) else None
                ),
                "clock_sync_uncertainty_ms": tick_clock.get("clock_sync_uncertainty_ms"),
                "tick_received_monotonic_ms": tick_clock.get("tick_received_monotonic_ms"),
                "tick_received_monotonic_source": tick_clock.get("tick_received_monotonic_source"),
                "queue_wait_ms": payload.worker_queue_wait_ms,
                "worker_arrival_interval_ms": payload.worker_arrival_interval_ms,
                "websocket_dispatch_wait_ms": payload.worker_websocket_dispatch_wait_ms,
                "processor_queue_wait_ms": payload.worker_processor_queue_wait_ms,
                "queue_depth_at_enqueue": payload.worker_queue_depth_at_enqueue,
            }
            _broadcast_runner_stream(payload.runner_id, {
                "type": "prediction",
                "runner_id": payload.runner_id,
                "symbol": payload.symbol,
                "seq": int(result.get("seq", payload.seq)),
                "digit": payload.digit,
                "decision": str(ensemble.get("decision", "WAIT")),
                "p_even": ensemble.get("p_even"),
                "p_odd": ensemble.get("p_odd"),
                "votes_even": int(ensemble.get("votes_even", 0) or 0),
                "votes_odd": int(ensemble.get("votes_odd", 0) or 0),
                "votes_neutral": int(ensemble.get("votes_neutral", 0) or 0),
                "decision_probability": ensemble.get("decision_probability"),
                "forecast_id": forecast.get("forecast_id"),
                "deriv_epoch": forecast.get("deriv_epoch", payload.deriv_epoch),
                "deriv_tick_id": forecast.get("deriv_tick_id", source_tick_id),
                "tick_received_monotonic_ms": forecast.get("tick_received_monotonic_ms"),
                "next_tick_epoch": forecast.get("next_tick_epoch"),
                "next_tick_status": forecast.get("next_tick_status"),
                "created_at": forecast.get("created_at", payload.deriv_epoch),
                "context_key": professor.get("context_key"),
                "forecast_count": int(result.get("forecast_count", 0) or 0),
                "timing": live_timing,
            })

        persistence_started = time.perf_counter()
        if not result.get("duplicate"):
            NEURAL._write_prediction_events(
                payload.client_id,
                payload.symbol,
                result.get("resolved_forecast"),
                result.get("new_forecast"),
                session=session,
            )
        persistence_ms = (time.perf_counter() - persistence_started) * 1000.0
        total_ms = (time.perf_counter() - request_started) * 1000.0
        timing = {
            "lock_wait_ms": round(lock_wait_ms, 2),
            "model_ms": round(model_ms, 2),
            "server_compute_ms": round(lock_wait_ms + model_ms, 2),
            "persistence_ms": round(persistence_ms, 2),
            "server_total_ms": round(total_ms, 2),
            "worker_to_server_ms": (
                round(max(0.0, (request_started_wall - payload.worker_received_at) * 1000.0), 2)
                if payload.worker_received_at is not None else None
            ),
            "deriv_epoch": payload.deriv_epoch,
            "deriv_tick_id": source_tick_id,
            "tick_source": tick_source,
            "deriv_tick_interval_ms": (
                float(cadence_interval_ms)
                if _is_finite_number(cadence_interval_ms) else None
            ),
            "clock_sync_uncertainty_ms": tick_clock.get("clock_sync_uncertainty_ms"),
            "queue_wait_ms": payload.worker_queue_wait_ms,
            "worker_arrival_interval_ms": payload.worker_arrival_interval_ms,
            "websocket_dispatch_wait_ms": payload.worker_websocket_dispatch_wait_ms,
            "processor_queue_wait_ms": payload.worker_processor_queue_wait_ms,
            "queue_depth_at_enqueue": payload.worker_queue_depth_at_enqueue,
        }

        if payload.runner_id:
            ensemble = result.get("ensemble") if isinstance(result.get("ensemble"), dict) else {}
            professor = ensemble.get("professor") if isinstance(ensemble.get("professor"), dict) else {}
            forecast = result.get("new_forecast") if isinstance(result.get("new_forecast"), dict) else {}
            compact = {
                "ok": True,
                "symbol": payload.symbol,
                "seq": int(result.get("seq", payload.seq)),
                "digit": payload.digit,
                "forecast_count": int(result.get("forecast_count", 0) or 0),
                "ensemble": {
                    "decision": str(ensemble.get("decision", "WAIT")),
                    "p_even": ensemble.get("p_even"),
                    "p_odd": ensemble.get("p_odd"),
                    "votes_even": int(ensemble.get("votes_even", 0) or 0),
                    "votes_odd": int(ensemble.get("votes_odd", 0) or 0),
                    "votes_neutral": int(ensemble.get("votes_neutral", 0) or 0),
                    "decision_probability": ensemble.get("decision_probability"),
                    "professor": {"context_key": professor.get("context_key")},
                },
                "new_forecast": (
                    {
                        "forecast_id": forecast.get("forecast_id"),
                        "deriv_epoch": forecast.get("deriv_epoch", payload.deriv_epoch),
                        "deriv_tick_id": forecast.get("deriv_tick_id", source_tick_id),
                        "tick_received_monotonic_ms": forecast.get("tick_received_monotonic_ms"),
                        "tick_received_monotonic_source": forecast.get("tick_received_monotonic_source"),
                        "next_tick_epoch": forecast.get("next_tick_epoch"),
                        "next_tick_status": forecast.get("next_tick_status"),
                        "tick_source": forecast.get("tick_source", tick_source),
                        "created_at": forecast.get("created_at", payload.deriv_epoch),
                        "tick_clock": forecast.get("tick_clock", tick_clock),
                    }
                    if forecast.get("forecast_id") else None
                ),
                "cadence_valid": cadence_valid,
                "cadence_interval_ms": (
                    float(cadence_interval_ms)
                    if _is_finite_number(cadence_interval_ms) else None
                ),
                "eligible_for_demo_trade": bool(result.get("eligible_for_demo_trade")),
                "trade_block_reason": str(result.get("trade_block_reason", ""))[:180],
                "duplicate": bool(result.get("duplicate")),
                "request_identity": result.get("request_identity"),
                "server_processing_ms": round(total_ms, 2),
                "model_processing_ms": round(model_ms, 2),
                "persistence_ms": round(persistence_ms, 2),
                "lock_wait_ms": round(lock_wait_ms, 2),
                "tick_timing": timing,
            }
            if not result.get("duplicate"):
                session.last_response = copy.deepcopy(result)
            return JSONResponse(content=compact, headers={"Cache-Control": "no-store"})

        persistence = NEURAL.persistence_status()
        result["persistence"] = persistence
        result["server_processing_ms"] = round(total_ms, 2)
        result["model_processing_ms"] = round(model_ms, 2)
        result["persistence_ms"] = round(persistence_ms, 2)
        result["lock_wait_ms"] = round(lock_wait_ms, 2)
        result["tick_timing"] = timing
        if not result.get("duplicate") and not (
            persistence.get("prediction_history_saved") and persistence.get("model_state_saved")
        ):
            result["persistence_warning"] = "Persistencia incompleta; o sinal em memoria continua valido, mas o historico pode nao sobreviver a uma reinicializacao."
        if not result.get("duplicate"):
            session.last_response = copy.deepcopy(result)
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/tick_batch")
def neural_tick_batch(payload: NeuralTickBatchRequest) -> JSONResponse:
    """Processa um lote ordenado de ticks numa única ida e volta HTTP."""
    request_started = time.perf_counter()
    lock_started = request_started
    lock_wait_ms = 0.0
    model_ms = 0.0
    persistence_ms = 0.0
    with NEURAL.session_lock(payload.client_id, payload.symbol), NEURAL.lock:
        lock_wait_ms = (time.perf_counter() - lock_started) * 1000.0
        session = NEURAL.get(payload.client_id, payload.symbol)
        result: dict[str, Any] | None = None
        batch_events: list[dict[str, Any]] = []
        for offset, digit in enumerate(payload.digits):
            seq = payload.seq_start + offset
            try:
                # Lotes não carregam o epoch individual de cada tick; não podem
                # produzir previsões operacionais sem identidade e cronologia por tick.
                model_started = time.perf_counter()
                tick_result = session.process_tick(
                    seq, int(digit), allow_forecast=False
                )
                model_ms += (time.perf_counter() - model_started) * 1000.0
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (ArithmeticError, OverflowError) as exc:
                NEURAL.save_if_needed(force=True)
                raise HTTPException(
                    status_code=503,
                    detail="Neural Math Guardian bloqueou o cálculo. Nenhum sinal de operação foi autorizado.",
                ) from exc

            if tick_result.get("duplicate"):
                # Lotes sempre começam no próximo número de sequência do cliente.
                # Uma duplicação no meio do lote sinaliza dessincronização e não é ignorada.
                if len(payload.digits) == 1 and offset == 0:
                    result = tick_result
                    break
                raise HTTPException(status_code=409, detail="Lote duplicado ou fora de sincronismo. Reenvie o histórico.")

            resolved_event = tick_result.get("resolved_forecast")
            created_event = tick_result.get("new_forecast")
            persistence_started = time.perf_counter()
            NEURAL._write_prediction_events(
                payload.client_id,
                payload.symbol,
                resolved_event,
                created_event,
                session=session,
            )
            persistence_ms += (time.perf_counter() - persistence_started) * 1000.0
            if resolved_event:
                batch_events.append({"kind": "resolved", "forecast": resolved_event})
            if created_event:
                batch_events.append({"kind": "created", "forecast": created_event})
            result = tick_result

        if result is None:
            raise HTTPException(status_code=503, detail="O lote não produziu uma previsão válida.")

        persistence = NEURAL.persistence_status()
        result["persistence"] = persistence
        result["batch_size"] = len(payload.digits)
        result["batch_seq_start"] = payload.seq_start
        result["batch_events"] = batch_events
        total_ms = (time.perf_counter() - request_started) * 1000.0
        result["server_processing_ms"] = round(total_ms, 2)
        result["model_processing_ms"] = round(model_ms, 2)
        result["persistence_ms"] = round(persistence_ms, 2)
        result["lock_wait_ms"] = round(lock_wait_ms, 2)
        result["tick_timing"] = {
            "lock_wait_ms": round(lock_wait_ms, 2),
            "model_ms": round(model_ms, 2),
            "server_compute_ms": round(lock_wait_ms + model_ms, 2),
            "persistence_ms": round(persistence_ms, 2),
            "server_total_ms": round(total_ms, 2),
            "batch_size": len(payload.digits),
        }
        if not result.get("duplicate") and not (
            persistence.get("prediction_history_saved") and persistence.get("model_state_saved")
        ):
            result["persistence_warning"] = "Persistência incompleta; o sinal em memória continua válido, mas o histórico pode não sobreviver a uma reinicialização."
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/restore_client")
def neural_restore_client(payload: NeuralStateRequest) -> JSONResponse:
    """Seleciona o cliente com o maior arquivo de previsões deste ativo."""
    with NEURAL.lock:
        if NEURAL.db is None:
            return JSONResponse(
                content={
                    "ok": True,
                    "client_id": payload.client_id,
                    "forecast_total": 0,
                    "restored": False,
                    "message": "Banco local indisponível; mantendo o identificador atual.",
                },
                headers={"Cache-Control": "no-store"},
            )
        try:
            current_row = NEURAL.db.execute(
                "SELECT COUNT(*) FROM forecasts WHERE client_id=? AND symbol=?",
                (payload.client_id, payload.symbol),
            ).fetchone()
            current_count = int(current_row[0] or 0) if current_row else 0
            best = NEURAL.db.execute(
                """SELECT client_id, COUNT(*) AS forecast_count, MAX(created_at) AS latest
                   FROM forecasts
                   WHERE symbol=?
                   GROUP BY client_id
                   ORDER BY forecast_count DESC, latest DESC
                   LIMIT 1""",
                (payload.symbol,),
            ).fetchone()
            selected_id = payload.client_id
            selected_count = current_count
            if best and int(best[1] or 0) > current_count:
                selected_id = str(best[0])
                selected_count = int(best[1] or 0)
            return JSONResponse(
                content={
                    "ok": True,
                    "client_id": selected_id,
                    "forecast_total": selected_count,
                    "restored": selected_id != payload.client_id,
                    "message": (
                        "Arquivo de previsões anterior localizado."
                        if selected_id != payload.client_id
                        else "Identificador atual já contém o histórico mais completo."
                    ),
                },
                headers={"Cache-Control": "no-store"},
            )
        except Exception as exc:
            NEURAL.database_error = (
                "Não foi possível localizar o histórico anterior: "
                + " ".join(str(exc).split())[:180]
            )
            raise HTTPException(
                status_code=503,
                detail="Não foi possível localizar o identificador do histórico anterior.",
            ) from exc


@app.post("/api/neural/state")
def neural_state(payload: NeuralStateRequest) -> JSONResponse:
    with NEURAL.lock:
        result = NEURAL.snapshot(payload.client_id, payload.symbol, 30)
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/arena")
def neural_arena(payload: NeuralStateRequest) -> JSONResponse:
    """Retorna auditoria da Arena em memória e replay independente do arquivo."""
    with NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        live_report = session.prequential_arena.snapshot()
        replay_report = NEURAL.prequential_arena_replay(
            payload.client_id, payload.symbol
        )
        return JSONResponse(
            content={
                "ok": True,
                "symbol": payload.symbol,
                "live": live_report,
                "replay": replay_report,
                "decision_effect": "DIAGNOSTIC_ONLY",
                "influence_enabled": False,
                "message": (
                    "A Arena mede os 18 agentes em ordem cronológica. "
                    "Ela não altera a previsão, o quorum 4/6 ou a execução."
                ),
            },
            headers={"Cache-Control": "no-store"},
        )


@app.post("/api/neural/settings")
def neural_settings(payload: NeuralSettingsRequest) -> JSONResponse:
    with NEURAL.session_lock(payload.client_id, payload.symbol), NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        session.require_brier_improvement = bool(payload.require_brier_improvement)
        session.brier_policy_initialized = True
        session.updated_at = time.time()
        NEURAL._persist_session_state(session)
        return JSONResponse(
            content={
                "ok": True,
                "require_brier_improvement": session.require_brier_improvement,
                "message": (
                    "Alerta Brier ativo: erro recente exibido como diagnóstico; não bloqueia a previsão combinada."
                    if session.require_brier_improvement else
                    "Alerta Brier dispensado; a entrada continua seguindo somente a previsão combinada."
                ),
                "persistence": NEURAL.persistence_status(),
            },
            headers={"Cache-Control": "no-store"},
        )


@app.post("/api/neural/forecasts")
def neural_forecasts(payload: NeuralForecastRequest) -> JSONResponse:
    with NEURAL.lock:
        forecasts, total = NEURAL.recent_forecasts(payload.client_id, payload.symbol, payload.limit)
        return JSONResponse(
            content={
                "ok": True,
                "symbol": payload.symbol,
                "forecasts": forecasts,
                "total": total,
                "persistence": NEURAL.persistence_status(),
            },
            headers={"Cache-Control": "no-store"},
        )


@app.post("/api/neural/trade_result")
def neural_trade_result(payload: TradeOutcomeRequest) -> JSONResponse:
    """Registra o P/L recebido pelo navegador no evento de liquidação Deriv; não consulta PAT ou conta."""
    with NEURAL.session_lock(payload.client_id, payload.symbol):
        try:
            result = NEURAL.record_trade_outcome(
            payload.client_id, payload.symbol, payload.contract_id,
            payload.forecast_id, payload.direction, payload.stake, payload.profit,
            payload.context_key, payload.prediction_probability,
            payload.ask_price, payload.payout, payload.votes_for,
            payload.prediction_epoch, payload.purchase_epoch, payload.deriv_tick_id, payload.tick_source,
                payload.entry_epoch, payload.settled_epoch, payload.proposal_spot_epoch,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(content={"ok": True, **result}, headers={"Cache-Control": "no-store"})


@app.post("/api/neural/audit")
def neural_audit(payload: NeuralStateRequest) -> JSONResponse:
    """Consulta a auditoria do Professor Einstein e o Supervisor Einstein."""
    with NEURAL.lock:
        session = NEURAL.get(payload.client_id, payload.symbol)
        intelligence = build_intelligence_report(
            list(session.ensemble_rolling),
            session.auditor.trade_history,
            current_probability=(
                session.last_response.get("ensemble", {}).get("decision_probability")
                if isinstance(session.last_response, dict) else None
            ),
            current_agents=(
                session.last_response.get("ensemble", {}).get("professor", {}).get("agent_predictions", [])
                if isinstance(session.last_response, dict) else []
            ),
            current_decision=(
                session.last_response.get("ensemble", {}).get("decision", "WAIT")
                if isinstance(session.last_response, dict) else "WAIT"
            ),
            p_even=(
                session.last_response.get("ensemble", {}).get("p_even")
                if isinstance(session.last_response, dict) else None
            ),
        )
        return JSONResponse(
            content={
                "ok": True, "symbol": payload.symbol,
                "professor": session.auditor.snapshot(),
                "intelligence": intelligence,
            },
            headers={"Cache-Control": "no-store"},
        )


@app.post("/api/neural/reset")
def neural_reset(payload: NeuralResetRequest) -> JSONResponse:
    with NEURAL.session_lock(payload.client_id, payload.symbol), NEURAL.lock:
        NEURAL.reset(payload.client_id, payload.symbol, payload.reset_weights)
        NEURAL.save_if_needed(force=True)
        return JSONResponse(
            content={"ok": True, "message": "Estado neural reiniciado conforme solicitado."},
            headers={"Cache-Control": "no-store"},
        )

@app.on_event("shutdown")
def save_neural_state_on_shutdown() -> None:
    NEURAL.save_if_needed(force=True)
    if NEURAL.db is not None:
        try:
            NEURAL.db.commit()
            NEURAL.db.close()
        except Exception:
            pass
