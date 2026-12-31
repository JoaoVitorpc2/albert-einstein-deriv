"""Always-on DEMO worker for the Albert Einstein AI Deriv bot.

The worker owns the authenticated Deriv WebSocket. The web process remains the
single owner of neural model state; this worker forwards ticks to its API.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import time
from collections import deque
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import websockets
from cryptography.fernet import Fernet

API_BASE = "https://api.derivws.com"
DEFAULT_API_URL = "https://albert-einstein-deriv.onrender.com"
SYMBOLS = {"R_10", "R_25", "R_50", "R_75", "R_100"}
MIN_STAKE = 0.35
MAX_STAKE = 100000.0
CONTROL_POLL_SECONDS = 2.0
TICK_STALE_SECONDS = 75.0
CONTRACT_RESULT_WATCHDOG_SECONDS = 4.0
CONTRACT_RESULT_WATCHDOG_MAX_SECONDS = 30.0
MAX_PENDING_TRADE_TASKS = 8
MAX_ACTIVE_CONTRACTS = 5
MAX_EXECUTABLE_TICK_AGE_MS = 10_000.0
MIN_BUY_INTERVAL_MS = 1_700.0
EXPECTED_TICK_INTERVAL_MS = 2_000.0
WORKER_ID = os.getenv("RENDER_INSTANCE_ID") or f"albert-einstein-worker-{os.getpid()}"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("albert-einstein-runner")


class RunnerError(RuntimeError):
    pass


class DerivRequestTimeout(TimeoutError):
    def __init__(self, req_id: int, message: str):
        self.req_id = int(req_id)
        super().__init__(message)


class DerivRequestError(RunnerError):
    def __init__(self, code: str, message: str, req_id: int | None = None):
        self.code = str(code or "DERIV_ERROR")
        self.message = " ".join(str(message or "Erro retornado pela Deriv.").split())[:220]
        self.req_id = int(req_id) if req_id is not None else None
        super().__init__(f"{self.code}: {self.message}")


class DerivConnection:
    """Multiplexes request responses and streaming events over one WebSocket."""

    def __init__(self, websocket: Any, on_tick_received: Any = None):
        self.websocket = websocket
        self.on_tick_received = on_tick_received
        self.inbox: asyncio.Queue[dict[str, Any] | BaseException] = asyncio.Queue()
        self.deferred: deque[dict[str, Any]] = deque()
        self.request_id = 100
        self.pending_requests: dict[str, asyncio.Future] = {}
        self.send_lock = asyncio.Lock()
        self.reader_task = asyncio.create_task(self._reader())

    async def _reader(self) -> None:
        try:
            async for raw in self.websocket:
                try:
                    message = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if isinstance(message, dict):
                    request_id = str(message.get("req_id", ""))
                    waiter = self.pending_requests.get(request_id)
                    if waiter is not None and not waiter.done():
                        waiter.set_result(message)
                        continue
                    if message.get("msg_type") == "tick" and isinstance(message.get("tick"), dict):
                        received_at = time.time()
                        received_monotonic = time.perf_counter()
                        observation = (
                            self.on_tick_received(received_at, received_monotonic)
                            if callable(self.on_tick_received) else None
                        )
                        receive_counter, arrival_interval_ms = (
                            observation if isinstance(observation, tuple) and len(observation) == 2
                            else (None, None)
                        )
                        message["_runner_received_at"] = received_at
                        message["_runner_received_monotonic"] = received_monotonic
                        message["_runner_receive_counter"] = receive_counter
                        message["_runner_arrival_interval_ms"] = arrival_interval_ms
                    await self.inbox.put(message)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            failure = RunnerError("A conexão WebSocket com a Deriv foi interrompida.")
            for waiter in list(self.pending_requests.values()):
                if not waiter.done():
                    waiter.set_exception(failure)
            await self.inbox.put(exc)

    def next_request_id(self) -> int:
        self.request_id += 1
        return self.request_id

    async def request(self, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        request = dict(payload)
        supplied_req_id = request.get("req_id")
        if isinstance(supplied_req_id, int) and not isinstance(supplied_req_id, bool) and supplied_req_id > 0:
            request_id = int(supplied_req_id)
            self.request_id = max(self.request_id, request_id)
        else:
            request_id = self.next_request_id()
        request["req_id"] = request_id
        waiter = asyncio.get_running_loop().create_future()
        self.pending_requests[str(request_id)] = waiter
        try:
            async with self.send_lock:
                await self.websocket.send(json.dumps(request, separators=(",", ":")))
            try:
                item = await asyncio.wait_for(asyncio.shield(waiter), timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise DerivRequestTimeout(
                    request_id,
                    "A Deriv não confirmou a solicitação dentro do prazo.",
                ) from exc
            if item.get("error"):
                error = item["error"]
                raise DerivRequestError(error.get("code"), error.get("message"), request_id)
            return item
        finally:
            self.pending_requests.pop(str(request_id), None)
            if not waiter.done():
                waiter.cancel()

    async def next_message(self, timeout: float = 5.0) -> dict[str, Any]:
        if self.deferred:
            return self.deferred.popleft()
        item = await asyncio.wait_for(self.inbox.get(), timeout=timeout)
        if isinstance(item, BaseException):
            raise RunnerError("A conexão WebSocket com a Deriv foi interrompida.") from item
        return item

    async def close(self) -> None:
        for waiter in list(self.pending_requests.values()):
            if not waiter.done():
                waiter.set_exception(RunnerError("A conexão WebSocket com a Deriv foi encerrada."))
        self.pending_requests.clear()
        if self.reader_task:
            self.reader_task.cancel()
            try:
                await self.reader_task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await self.websocket.close()
        except Exception:
            pass


def finite_number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def expected_tick_gap(
    previous_epoch: Any,
    current_epoch: Any,
    expected_interval_seconds: int = 2,
) -> dict[str, Any] | None:
    """Descreve slots de cadência sem criar ticks ou alterar epochs reais."""
    previous = finite_number(previous_epoch)
    current = finite_number(current_epoch)
    interval = int(expected_interval_seconds)
    if (
        previous is None or current is None or interval <= 0
        or current <= previous or not previous.is_integer() or not current.is_integer()
    ):
        return None
    elapsed = int(current - previous)
    if elapsed <= interval:
        return None
    missing_epochs = [
        int(previous) + slot * interval
        for slot in range(1, math.ceil(elapsed / interval))
        if int(previous) + slot * interval < int(current)
    ]
    if not missing_epochs:
        return None
    return {
        "expected_interval_ms": float(interval * 1000),
        "actual_interval_ms": float(elapsed * 1000),
        "missing_expected_tick_count": len(missing_epochs),
        "missing_expected_epochs": missing_epochs,
    }


def deriv_contract_is_terminal(contract: dict[str, Any]) -> bool:
    """Deriv contract completion: terminal status or explicit sold/expired flags."""
    status = str(contract.get("status") or "").strip().lower()
    return (
        status in {"won", "lost", "sold", "cancelled"}
        or finite_number(contract.get("is_expired")) == 1
        or finite_number(contract.get("is_sold")) == 1
    )


def last_digit_from_quote(quote: Any, pip_size: Any) -> int | None:
    value = finite_number(quote)
    precision = finite_number(pip_size)
    if value is None:
        return None
    decimals = int(max(0, min(10, precision if precision is not None else 2)))
    digits = "".join(character for character in f"{value:.{decimals}f}" if character.isdigit())
    return int(digits[-1]) if digits else None


def is_demo_account(account: dict[str, Any]) -> bool:
    """Only active DEMO accounts from the New Options API are eligible for connection."""
    kind = account.get("account_type")
    account_status = account.get("status")
    return (
        isinstance(kind, str)
        and kind.strip().lower() == "demo"
        and isinstance(account_status, str)
        and account_status.strip().lower() == "active"
    )


def account_records(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        return []
    data = body.get("data", body)
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get("accounts") or data.get("items") or data.get("data")
        if not isinstance(records, list) and (data.get("account_id") or data.get("id")):
            records = [data]
    else:
        records = []
    return [item for item in records if isinstance(item, dict)] if isinstance(records, list) else []


def validate_demo_ws_url(url: Any) -> str:
    if not isinstance(url, str) or not url:
        raise RunnerError("A Deriv não retornou uma URL WebSocket.")
    parsed = urlsplit(url)
    query = parse_qs(parsed.query, keep_blank_values=True)
    valid = (
        parsed.scheme == "wss"
        and parsed.hostname == "api.derivws.com"
        and parsed.port is None
        and parsed.path == "/trading/v1/options/ws/demo"
        and len(query.get("otp", [])) == 1
        and bool(query["otp"][0])
        and not parsed.username
        and not parsed.password
        and not parsed.fragment
    )
    if not valid:
        raise RunnerError("Conexão recusada: somente o endpoint exclusivo de DEMO é permitido.")
    return url


class DemoRunner:
    def __init__(self, api: httpx.AsyncClient, encryption_key: bytes, internal_secret: str):
        self.api = api
        self.fernet = Fernet(encryption_key)
        self.internal_secret = internal_secret
        self.connection: DerivConnection | None = None
        self.session: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self.desired_state = "PAUSED"
        self.last_control_poll = 0.0
        self.last_tick_at = 0.0
        self.seq = 0
        self.pip_size: int | None = None
        self.last_deriv_epoch: int | None = None
        self.last_deriv_tick_id: str | None = None
        self.tick_stream_req_id: int | None = None
        self.tick_stream_subscription_id: str | None = None
        self.execution_meta_by_forecast: dict[str, dict[str, Any]] = {}
        self.latest_received_tick_counter = 0
        self.last_tick_received_monotonic: float | None = None
        self.last_buy_request_monotonic: float | None = None
        self.buy_send_lock = asyncio.Lock()
        self.contract_idle_event = asyncio.Event()
        self.contract_idle_event.set()
        self.tick_queue: asyncio.Queue | None = None
        self.balance: float | None = None
        self.currency: str | None = None
        self.active_contract: str | None = None
        self.active_contracts: dict[str, dict[str, Any]] = {}
        self.pending_contract_updates: dict[str, dict[str, Any]] = {}
        self.pending_settlement_updates: dict[str, dict[str, Any]] = {}
        self.settling_contracts: set[str] = set()
        self.pending_meta: dict[str, Any] | None = None
        self.trade_tasks: dict[int, asyncio.Task] = {}
        self.settlement_tasks: dict[str, asyncio.Task] = {}
        self.contract_recovery_tasks: dict[str, asyncio.Task] = {}
        self.contract_recovery_attempts: dict[str, int] = {}
        self.contract_watchdog_tasks: dict[str, asyncio.Task] = {}
        self.contract_watchdog_events: dict[str, asyncio.Event] = {}
        self.contract_last_update_monotonic: dict[str, float] = {}
        self.contract_watchdog_attempts: dict[str, int] = {}
        self.settlement_retry_contracts: set[str] = set()
        self.update_lock = asyncio.Lock()
        self.shutdown_requested = False

    async def api_post(self, path: str, payload: dict[str, Any], *, internal: bool = False) -> dict[str, Any]:
        headers = {"Cache-Control": "no-store"}
        if internal:
            headers["X-Runner-Key"] = self.internal_secret
        response = await self.api.post(path, json=payload, headers=headers, timeout=20.0)
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not response.is_success:
            detail = body.get("detail") if isinstance(body, dict) else None
            error = RunnerError(str(detail or f"API do projeto respondeu HTTP {response.status_code}.")[:240])
            error.status_code = int(response.status_code)
            raise error
        if not isinstance(body, dict):
            raise RunnerError("A API do projeto retornou uma resposta inválida.")
        return body

    async def get_lease(self) -> dict[str, Any] | None:
        response = await self.api_post(
            "/api/runner/internal/lease",
            {"worker_id": WORKER_ID, "runner_id": self.session.get("runner_id")},
            internal=True,
        )
        self.last_control_poll = time.monotonic()
        item = response.get("session")
        return item if isinstance(item, dict) else None

    async def update(self, status: str, *, error: str | None = None, desired_state: str | None = None) -> None:
        """Serialize snapshots so concurrent buys and settlements cannot overwrite event cursors."""
        async with self.update_lock:
            if not self.session:
                return
            self._sync_active_contract_state()
            worker_state = self.session.get("state", {})
            worker_state = worker_state if isinstance(worker_state, dict) else {}
            persisted_event_seq = int(worker_state.get("persistedEventSeq", 0) or 0)
            persisted_telemetry_seq = int(worker_state.get("persistedTelemetrySeq", 0) or 0)
            pending_events = [
                item for item in worker_state.get("events", [])
                if isinstance(item, dict) and int(item.get("id", 0) or 0) > persisted_event_seq
            ] if isinstance(worker_state.get("events"), list) else []
            pending_telemetry = [
                item for item in worker_state.get("tickTelemetryHistory", [])
                if isinstance(item, dict) and int(item.get("seq", 0) or 0) > persisted_telemetry_seq
            ] if isinstance(worker_state.get("tickTelemetryHistory"), list) else []
            state_payload = {
                **worker_state,
                "events": pending_events,
                "tickTelemetryHistory": pending_telemetry,
            }
            payload: dict[str, Any] = {
                "runner_id": self.session["runner_id"],
                "worker_id": WORKER_ID,
                "status": status,
                "state": state_payload,
                "balance": self.balance,
                "currency": self.currency,
                "active_contract": self.active_contract,
                "last_tick_at": self.last_tick_at or None,
            }
            payload["last_error"] = (
                str(error).replace("Bearer ", "Bearer [oculto] ")[:240]
                if error is not None else None
            )
            if desired_state is not None:
                payload["desired_state"] = desired_state
            response = await self.api_post("/api/runner/internal/update", payload, internal=True)
            acknowledged_event_seq = finite_number(response.get("persisted_event_seq"))
            if acknowledged_event_seq is not None:
                acknowledged_seq = int(acknowledged_event_seq)
                worker_state["persistedEventSeq"] = max(
                    persisted_event_seq, acknowledged_seq
                )
                worker_state["eventSeq"] = max(
                    int(worker_state.get("eventSeq", 0) or 0), acknowledged_seq
                )
            acknowledged_telemetry_seq = finite_number(response.get("persisted_telemetry_seq"))
            if acknowledged_telemetry_seq is not None:
                worker_state["persistedTelemetrySeq"] = max(
                    persisted_telemetry_seq, int(acknowledged_telemetry_seq)
                )

    async def create_otp_url(self) -> str:
        token = self.fernet.decrypt(self.session["token_ciphertext"].encode()).decode()
        app_id = str(self.session["app_id"])
        account_id = str(self.session["account_id"])
        headers = {
            "Authorization": f"Bearer {token}",
            "Deriv-App-ID": app_id,
            "Accept": "application/json",
        }
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
            accounts_response = await client.get(
                f"{API_BASE}/trading/v1/options/accounts",
                headers=headers,
            )
            if not accounts_response.is_success:
                if accounts_response.status_code in (401, 403):
                    raise PermissionError("A Deriv recusou a autenticação. Revise o PAT e a permissão trade.")
                raise RunnerError(f"Não foi possível revalidar a conta demo na Deriv (HTTP {accounts_response.status_code}).")
            records = account_records(accounts_response.json())
            if not any(
                is_demo_account(item)
                and str(item.get("account_id") or item.get("id") or item.get("accountId") or "") == account_id
                for item in records
            ):
                raise PermissionError("A conta selecionada não foi confirmada como DEMO pela Deriv.")
            otp_response = await client.post(
                f"{API_BASE}/trading/v1/options/accounts/{account_id}/otp",
                headers=headers,
            )
            if not otp_response.is_success:
                if otp_response.status_code in (401, 403):
                    raise PermissionError("A Deriv recusou o PAT para gerar a conexão DEMO.")
                raise RunnerError(f"A Deriv não gerou a conexão WebSocket DEMO (HTTP {otp_response.status_code}).")
            body = otp_response.json()
            data = body.get("data") if isinstance(body, dict) else None
            return validate_demo_ws_url(data.get("url") if isinstance(data, dict) else None)

    def state_defaults(self) -> dict[str, Any]:
        existing = self.session.get("state")
        if isinstance(existing, dict):
            state = existing
        else:
            state = {}
        state.setdefault("trades", 0)
        state.setdefault("wins", 0)
        state.setdefault("losses", 0)
        state.setdefault("pl", 0.0)
        state.setdefault("lossStreak", 0)
        state.setdefault("martingaleStep", 0)
        state.setdefault("lastStake", 0.0)
        state.setdefault("settledIds", [])
        state.setdefault("activeContract", None)
        state.setdefault("activeContractMeta", None)
        active_contracts = state.get("activeContracts")
        if not isinstance(active_contracts, dict):
            active_contracts = {}
        if not active_contracts and state.get("activeContract"):
            legacy_id = str(state.get("activeContract"))
            active_contracts[legacy_id] = (
                state.get("activeContractMeta")
                if isinstance(state.get("activeContractMeta"), dict) else {}
            )
        state["activeContracts"] = {
            str(contract_id): meta
            for contract_id, meta in active_contracts.items()
            if str(contract_id) and isinstance(meta, dict)
        }
        pending_buy_requests = state.get("pendingBuyRequests")
        if not isinstance(pending_buy_requests, dict):
            pending_buy_requests = {}
        state["pendingBuyRequests"] = pending_buy_requests
        state.setdefault("buyUncertain", False)
        if any(
            isinstance(meta, dict) and (meta.get("buyReqId") or meta.get("uncertain"))
            for meta in pending_buy_requests.values()
        ):
            # Only attempts with a buy req_id can represent an uncertain order.
            # Proposal-only requests never sent a purchase and are safe to retire.
            state["buyUncertain"] = True
        state.setdefault("lastPrediction", None)
        state.setdefault("lastTradeSeq", -100000)
        state.setdefault("lastBuyRequestAtMs", 0)
        state.setdefault("persistedTelemetrySeq", 0)
        state.setdefault("tickTelemetryHistory", [])
        if not isinstance(state.get("tickTelemetryHistory"), list):
            state["tickTelemetryHistory"] = []
        else:
            state["tickTelemetryHistory"] = [
                item for item in state["tickTelemetryHistory"]
                if isinstance(item, dict) and item.get("forecast_id")
            ][-500:]
        state.setdefault("eventSeq", 0)
        state.setdefault("persistedEventSeq", 0)
        if not isinstance(state.get("events"), list):
            state["events"] = []
        if state["events"]:
            state["eventSeq"] = max(
                int(state.get("eventSeq", 0) or 0),
                max(
                    int(item.get("id", 0) or 0)
                    for item in state["events"] if isinstance(item, dict)
                ),
            )
        return state

    def _refresh_contract_idle_event(self) -> None:
        state = self.session.get("state", {}) if isinstance(self.session, dict) else {}
        pending_buys = state.get("pendingBuyRequests", {}) if isinstance(state, dict) else {}
        has_pending_buy = isinstance(pending_buys, dict) and bool(pending_buys)
        if self.active_contracts or self.settling_contracts or self.settlement_retry_contracts or has_pending_buy:
            self.contract_idle_event.clear()
        else:
            self.contract_idle_event.set()

    def _discard_superseded_unbought_proposals(self, current_seq: int) -> int:
        """Free proposal-only slots made stale by a newer real tick."""
        state = self.session.get("state", {}) if isinstance(self.session, dict) else {}
        pending = state.get("pendingBuyRequests", {}) if isinstance(state, dict) else {}
        if not isinstance(pending, dict):
            return 0
        removed = 0
        for key, meta in list(pending.items()):
            if not isinstance(meta, dict):
                continue
            sequence_value = finite_number(meta.get("predictionSeq"))
            if sequence_value is None:
                try:
                    sequence_value = float(key)
                except (TypeError, ValueError):
                    continue
            # Never discard a request once a buy req_id has been reserved or
            # a buy is marked uncertain. Only the quote phase is replaceable.
            if int(sequence_value) >= int(current_seq) or meta.get("buyReqId") or meta.get("uncertain"):
                continue
            meta["supersededByTickSeq"] = int(current_seq)
            pending.pop(key, None)
            forecast_key = str(meta.get("forecastId") or "")
            if forecast_key and self.execution_meta_by_forecast.get(forecast_key) is meta:
                self.execution_meta_by_forecast.pop(forecast_key, None)
            removed += 1
        if removed:
            self._refresh_contract_idle_event()
        return removed

    async def _wait_for_contract_idle(self, prediction: dict[str, Any]) -> tuple[bool, str, float | None]:
        self._refresh_contract_idle_event()
        if self.settlement_retry_contracts:
            return False, "settlement_persistence_pending", None
        if not self.active_contracts and not self.settling_contracts:
            return True, "ready", 0.0
        received_monotonic = finite_number(prediction.get("tickReceivedMonotonic"))
        if received_monotonic is None:
            return False, "invalid_tick_clock", None
        age_ms = max(0.0, (time.perf_counter() - received_monotonic) * 1000.0)
        remaining_ms = max(0.0, MAX_EXECUTABLE_TICK_AGE_MS - age_ms)
        if remaining_ms <= 0:
            return False, "tick_expired_waiting_for_contract", age_ms
        try:
            await asyncio.wait_for(self.contract_idle_event.wait(), timeout=remaining_ms / 1000.0)
        except asyncio.TimeoutError:
            age_ms = max(0.0, (time.perf_counter() - received_monotonic) * 1000.0)
            return False, "tick_expired_waiting_for_contract", age_ms
        age_ms = max(0.0, (time.perf_counter() - received_monotonic) * 1000.0)
        if self.settlement_retry_contracts:
            return False, "settlement_persistence_pending", age_ms
        if self.active_contracts or self.settling_contracts:
            return False, "prior_contract_still_open", age_ms
        if age_ms >= MAX_EXECUTABLE_TICK_AGE_MS:
            return False, "tick_expired_waiting_for_contract", age_ms
        return True, "ready", age_ms

    def _sync_active_contract_state(self) -> None:
        if not self.session:
            return
        state = self.session.setdefault("state", {})
        state["activeContracts"] = {
            str(contract_id): dict(meta)
            for contract_id, meta in self.active_contracts.items()
        }
        if self.active_contracts:
            contract_id = next(reversed(self.active_contracts))
            self.active_contract = str(contract_id)
            self.pending_meta = self.active_contracts[contract_id]
            state["activeContract"] = self.active_contract
            state["activeContractMeta"] = dict(self.pending_meta)
        else:
            self.active_contract = None
            self.pending_meta = None
            state["activeContract"] = None
            state["activeContractMeta"] = None
        self._refresh_contract_idle_event()

    def has_open_contracts(self) -> bool:
        return bool(self.active_contracts)

    def runtime_status(self) -> str:
        if (
            self.settlement_retry_contracts
            or self.settling_contracts
            or any(bool(meta.get("portfolioReviewPending")) for meta in self.active_contracts.values())
        ):
            return "SETTLEMENT_REVIEW"
        if self.has_open_contracts() and self.desired_state == "PAUSED":
            return "PAUSED"
        if self.has_open_contracts():
            return "CONTRACT_OPEN"
        if self.desired_state in {"DISCONNECT", "STOPPED"}:
            return "STOPPED"
        return "PAUSED" if self.desired_state != "RUNNING" else "RUNNING"

    def _schedule_contract_reconciliation(self, contract_id: str, *, immediate: bool = False) -> None:
        contract_id = str(contract_id)
        if (
            not self.connection or self.shutdown_requested
            or contract_id not in self.active_contracts
        ):
            return
        current = self.contract_recovery_tasks.get(contract_id)
        if current is not None and not current.done():
            return
        attempt = self.contract_recovery_attempts.get(contract_id, 0)
        delay = 0.0 if immediate else min(60.0, 2.0 ** min(attempt, 5))
        self.contract_recovery_attempts[contract_id] = attempt + 1

        async def reconcile() -> None:
            retry = False
            try:
                if delay:
                    await asyncio.sleep(delay)
                if (
                    not self.connection or self.shutdown_requested
                    or contract_id not in self.active_contracts
                ):
                    return
                try:
                    portfolio_response = await self.connection.request({"portfolio": 1}, timeout=8.0)
                    portfolio = portfolio_response.get("portfolio", {})
                    rows = portfolio.get("contracts") if isinstance(portfolio, dict) else None
                    portfolio_ids = {
                        str(item.get("contract_id"))
                        for item in rows
                        if isinstance(item, dict) and item.get("contract_id") is not None
                    } if isinstance(rows, list) else None
                except Exception as exc:
                    portfolio_ids = None
                    log.warning(
                        "Reconciliação da carteira falhou para o contrato %s: %s",
                        contract_id, str(exc)[:160],
                    )

                meta = self.active_contracts.get(contract_id)
                if not isinstance(meta, dict):
                    return

                listed = portfolio_ids is not None and contract_id in portfolio_ids
                if not listed:
                    # A ausência em portfolio não encerra o contrato por si só.
                    # Ela muda o estado para revisão e exige snapshot individual
                    # sem subscribe, evitando criar stream para um ID antigo.
                    meta["portfolioReviewPending"] = True
                    meta["portfolioReviewStatus"] = (
                        "NOT_IN_PORTFOLIO" if portfolio_ids is not None
                        else "PORTFOLIO_UNAVAILABLE"
                    )
                    if meta.get("subscriptionSource") != "proposal_open_contract":
                        meta["subscriptionId"] = None
                        meta["subscriptionSource"] = None
                    await self.update(
                        "SETTLEMENT_REVIEW",
                        error="Contrato ausente da carteira ou carteira indisponível; liquidação em revisão.",
                        desired_state="PAUSED" if self.desired_state == "PAUSED" else None,
                    )
                    try:
                        restored = await self.connection.request({
                            "proposal_open_contract": 1,
                            "contract_id": int(contract_id),
                        }, timeout=8.0)
                    except Exception as exc:
                        retry = True
                        log.warning(
                            "Snapshot individual de contrato em revisão %s falhou: %s",
                            contract_id, str(exc)[:160],
                        )
                        return
                    contract = restored.get("proposal_open_contract")
                    if isinstance(contract, dict):
                        if deriv_contract_is_terminal(contract):
                            self._schedule_contract_update(contract)
                            settlement_task = self.settlement_tasks.get(contract_id)
                            if settlement_task is not None and not settlement_task.done():
                                try:
                                    await asyncio.shield(settlement_task)
                                except Exception as exc:
                                    retry = True
                                    log.warning(
                                        "Liquidação do contrato %s segue pendente após snapshot: %s",
                                        contract_id, str(exc)[:160],
                                    )
                            if contract_id in self.active_contracts:
                                retry = True
                        else:
                            retry = True
                            log.warning(
                                "Contrato %s fora da carteira; snapshot individual ainda não confirmou estado terminal. "
                                "Mantido em revisão, sem remover o resultado pendente.",
                                contract_id,
                            )
                    else:
                        retry = True
                        log.warning(
                            "Deriv não devolveu proposal_open_contract para %s durante revisão; ID preservado.",
                            contract_id,
                        )
                    return

                # Só sai de revisão quando portfolio confirma que o contrato está aberto.
                was_review = bool(meta.get("portfolioReviewPending"))
                meta["portfolioReviewPending"] = False
                meta["portfolioReviewStatus"] = None
                had_subscription = (
                    meta.get("subscriptionSource") == "proposal_open_contract"
                    and bool(meta.get("subscriptionId"))
                )
                contract_request = {
                    "proposal_open_contract": 1,
                    "contract_id": int(contract_id),
                }
                if not had_subscription:
                    contract_request["subscribe"] = 1
                restored = await self.connection.request(contract_request, timeout=8.0)
                meta = self.active_contracts.get(contract_id)
                if not isinstance(meta, dict):
                    return
                subscription = restored.get("subscription")
                if isinstance(subscription, dict) and subscription.get("id"):
                    meta["subscriptionId"] = str(subscription["id"])
                    meta["subscriptionSource"] = "proposal_open_contract"
                elif not had_subscription:
                    meta["subscriptionId"] = None
                    meta["subscriptionSource"] = None
                if was_review:
                    await self.update(self.runtime_status())

                contract = restored.get("proposal_open_contract")
                if isinstance(contract, dict):
                    status = str(contract.get("status") or "").strip().lower()
                    if deriv_contract_is_terminal(contract):
                        self._schedule_contract_update(contract)
                        settlement_task = self.settlement_tasks.get(contract_id)
                        if settlement_task is not None and not settlement_task.done():
                            try:
                                await asyncio.shield(settlement_task)
                            except Exception as exc:
                                retry = True
                                log.warning(
                                    "Liquidação do contrato %s segue pendente após reconciliação: %s",
                                    contract_id, str(exc)[:160],
                                )
                        if contract_id in self.active_contracts:
                            retry = True
                        return
                    if status == "open":
                        if not meta.get("subscriptionId"):
                            retry = True
                        else:
                            self.contract_recovery_attempts.pop(contract_id, None)
                            self._schedule_contract_watchdog(contract_id)
                        return
                retry = True
                log.warning(
                    "A Deriv confirmou a posição na carteira, mas não devolveu estado individual válido para %s; "
                    "o acompanhamento será reconstruído.",
                    contract_id,
                )
            except Exception as exc:
                retry = True
                log.warning(
                    "Falha ao reconstruir o acompanhamento do contrato %s: %s",
                    contract_id, str(exc)[:180],
                )
            finally:
                current_task = asyncio.current_task()
                task_cancelled = bool(current_task and current_task.cancelling())
                if self.contract_recovery_tasks.get(contract_id) is current_task:
                    self.contract_recovery_tasks.pop(contract_id, None)
                if (
                    retry and not task_cancelled
                    and contract_id in self.active_contracts
                    and not self.shutdown_requested
                ):
                    self._schedule_contract_reconciliation(contract_id)

        task = asyncio.create_task(reconcile())
        self.contract_recovery_tasks[contract_id] = task

    def record_event(self, event_type: str, message: str, **details: Any) -> dict[str, Any]:
        """Journal sequenciado; eventos de operação usam o epoch da própria Deriv."""
        state = self.session.setdefault("state", self.state_defaults())
        active_contracts = getattr(self, "active_contracts", {})
        if not isinstance(active_contracts, dict):
            active_contracts = {}
        execution_meta_by_forecast = getattr(self, "execution_meta_by_forecast", {})
        if not isinstance(execution_meta_by_forecast, dict):
            execution_meta_by_forecast = {}
        trace_event_types = {
            "TICK_AUDIT", "TICK_GAP", "ENTRY_SKIPPED", "PROPOSAL_SUBMITTED",
            "PROPOSAL_DELAYED", "PROPOSAL_REJECTED", "PROPOSAL_UNCONFIRMED",
            "ENTRY_REJECTED", "ENTRY_UNCONFIRMED", "BUY_CORRELATION_UNCERTAIN",
            "TRADE_OPENED", "CONTRACT_STREAM_ATTACHED", "CONTRACT_TRACKING_RETRY",
            "CONTRACT_STREAM_ERROR", "TRADE_SETTLED",
        }
        if event_type in trace_event_types:
            meta = None
            sequence = finite_number(details.get("seq"))
            pending = state.get("pendingBuyRequests", {})
            if sequence is not None and isinstance(pending, dict):
                candidate = pending.get(str(int(sequence)))
                if isinstance(candidate, dict):
                    meta = candidate
            if meta is None:
                contract_id = details.get("contract_id")
                if contract_id is not None:
                    candidate = active_contracts.get(str(contract_id))
                    if isinstance(candidate, dict):
                        meta = candidate
            if meta is None and details.get("forecast_id"):
                forecast_id = str(details.get("forecast_id"))
                candidates = []
                if isinstance(pending, dict):
                    candidates.extend(item for item in pending.values() if isinstance(item, dict))
                candidates.extend(item for item in active_contracts.values() if isinstance(item, dict))
                meta = next(
                    (item for item in candidates if str(item.get("forecastId") or "") == forecast_id),
                    None,
                )
                cached_meta = execution_meta_by_forecast.get(forecast_id)
                if isinstance(cached_meta, dict):
                    meta = cached_meta
            trace = {
                "symbol": (meta.get("symbol") if isinstance(meta, dict) else None) or self.session.get("symbol"),
                "tick_identity": meta.get("derivTickId") if isinstance(meta, dict) else details.get("deriv_tick_id"),
                "forecast_id": meta.get("forecastId") if isinstance(meta, dict) else details.get("forecast_id"),
                "proposal_req_id": meta.get("proposalReqId") if isinstance(meta, dict) else None,
                "proposal_response_req_id": meta.get("proposalResponseReqId") if isinstance(meta, dict) else None,
                "proposal_response_error_code": meta.get("proposalResponseErrorCode") if isinstance(meta, dict) else None,
                "proposal_timeout_req_id": meta.get("proposalTimeoutReqId") if isinstance(meta, dict) else None,
                "proposal_id": meta.get("proposalId") if isinstance(meta, dict) else None,
                "proposal_spot_time": meta.get("proposalSpotEpoch") if isinstance(meta, dict) else None,
                "buy_req_id": meta.get("buyReqId") if isinstance(meta, dict) else None,
                "buy_response_req_id": meta.get("buyResponseReqId") if isinstance(meta, dict) else None,
                "buy_response_error_code": meta.get("buyResponseErrorCode") if isinstance(meta, dict) else None,
                "buy_timeout_req_id": meta.get("buyTimeoutReqId") if isinstance(meta, dict) else None,
                "contract_id": (
                    details.get("contract_id")
                    or (meta.get("contractId") if isinstance(meta, dict) else None)
                ),
                "proposal_open_contract_req_id": meta.get("proposalOpenContractReqId") if isinstance(meta, dict) else None,
                "proposal_open_contract_response_req_id": meta.get("proposalOpenContractResponseReqId") if isinstance(meta, dict) else None,
                "proposal_open_contract_error_code": meta.get("proposalOpenContractErrorCode") if isinstance(meta, dict) else None,
                "proposal_open_contract_timeout_req_id": meta.get("proposalOpenContractTimeoutReqId") if isinstance(meta, dict) else None,
                "proposal_open_contract_subscription_id": meta.get("proposalOpenContractSubscriptionId") if isinstance(meta, dict) else None,
                "proposal_open_contract_data_id": meta.get("proposalOpenContractDataId") if isinstance(meta, dict) else None,
                "proposal_open_contract_last_update_req_id": meta.get("lastContractUpdateReqId") if isinstance(meta, dict) else None,
                "proposal_open_contract_last_update_subscription_id": meta.get("lastContractUpdateSubscriptionId") if isinstance(meta, dict) else None,
                "proposal_open_contract_last_update_error_code": meta.get("lastContractUpdateErrorCode") if isinstance(meta, dict) else None,
                "tick_stream_req_id": getattr(self, "tick_stream_req_id", None),
                "tick_stream_subscription_id": getattr(self, "tick_stream_subscription_id", None),
            }
            for key, value in trace.items():
                if key not in details and value is not None:
                    details[key] = value
        event_at = finite_number(details.pop("event_at", None))
        if event_at is None or event_at <= 0:
            event_at = time.time()
        event_id = int(state.get("eventSeq", 0) or 0) + 1
        event = {
            "id": event_id,
            "event_id": f"{self.session.get('runner_id', 'runner')}:{event_id}",
            "at": float(event_at),
            "type": str(event_type)[:40],
            "message": str(message)[:240],
            "details": {
                key: value for key, value in details.items()
                if value is None or isinstance(value, (str, int, float, bool))
                or (
                    key == "timing"
                    and isinstance(value, dict)
                    and all(
                        item is None or isinstance(item, (str, int, float, bool))
                        for item in value.values()
                    )
                )
            },
        }
        state["eventSeq"] = event_id
        events = state.get("events")
        if not isinstance(events, list):
            events = []
        events.append(event)
        state["events"] = events[-200:]
        return event

    def _record_tick_audit(
        self,
        *,
        seq: int,
        epoch: int | float | None,
        tick_id: str | None,
        status: str,
        reason_code: str,
        reason: str,
        decision: str | None = None,
        forecast_id: str | None = None,
        interval_ms: float | None = None,
        active_contracts: int | None = None,
        pending_buys: int | None = None,
        timing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Registra o destino de cada tick recebido sem alterar a política de entrada."""
        return self.record_event(
            "TICK_AUDIT",
            f"Tick #{seq} · {status} · {reason}",
            seq=int(seq),
            tick_epoch=epoch,
            deriv_tick_id=tick_id,
            status=status,
            reason_code=reason_code,
            decision=decision,
            forecast_id=forecast_id,
            interval_ms=interval_ms,
            active_contracts=active_contracts,
            pending_buys=pending_buys,
            timing=timing if isinstance(timing, dict) else None,
            event_at=epoch,
        )

    async def connect_and_run(self) -> None:
        reconnect_delay = 2.0
        while not self.shutdown_requested:
            lease = await self.get_lease()
            if lease is None:
                return
            self.session.update(lease)
            self.config = self.session.get("settings", {})
            self.desired_state = str(self.session.get("desired_state", "PAUSED")).upper()
            self.session["state"] = self.state_defaults()
            self.active_contracts = dict(self.session["state"].get("activeContracts", {}))
            # Subscription IDs belong to one WebSocket connection only. Never
            # reuse a saved ID after reconnect; every restored position must be
            # checked against portfolio before it can be called open.
            for meta in self.active_contracts.values():
                meta["subscriptionId"] = None
                meta["subscriptionSource"] = None
                meta["portfolioReviewPending"] = True
                meta["portfolioReviewStatus"] = "AWAITING_PORTFOLIO"
            self._sync_active_contract_state()
            if self.desired_state == "STOPPED":
                return
            if self.desired_state == "DISCONNECT" and not self.has_open_contracts():
                await self.update("STOPPED", desired_state="STOPPED")
                return
            if self.session["state"].get("buyUncertain"):
                await self.update(
                    "MANUAL_REVIEW",
                    error="A confirmação de uma compra ficou incerta após uma interrupção. Novas ordens permanecem bloqueadas para evitar duplicidade.",
                    desired_state="PAUSED",
                )
                await asyncio.sleep(5)
                continue
            try:
                await self.update("CONNECTING")
                url = await self.create_otp_url()
                async with websockets.connect(
                    url,
                    ping_interval=25,
                    ping_timeout=20,
                    close_timeout=10,
                    open_timeout=20,
                    max_size=2**20,
                ) as websocket:
                    self.connection = DerivConnection(
                        websocket,
                        on_tick_received=self.observe_tick_received,
                    )
                    await self.initialise_stream()
                    reconnect_delay = 2.0
                    await self.stream_loop()
            except PermissionError as exc:
                await self.update("NEEDS_AUTH", error=str(exc), desired_state="PAUSED")
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = str(exc)[:220]
                log.warning("Sessão %s: conexão interrompida (%s)", self.session.get("runner_id"), message)
                await self.update("RECONNECTING", error=message)
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(30.0, reconnect_delay * 2)
            finally:
                if self.connection:
                    await self.connection.close()
                    self.connection = None
            if self.desired_state == "DISCONNECT" and not self.has_open_contracts():
                await self.update("STOPPED", desired_state="STOPPED")
                return

    async def initialise_stream(self) -> None:
        if not self.connection:
            raise RunnerError("WebSocket DEMO não está conectado.")
        symbol = str(self.session.get("symbol", ""))
        if symbol not in SYMBOLS:
            raise RunnerError("Ativo não permitido no worker.")
        history_response = await self.connection.request({
            "ticks_history": symbol,
            "count": 1000,
            "end": "latest",
            "style": "ticks",
            "subscribe": 1,
        }, timeout=25.0)
        self.tick_stream_req_id = (
            int(history_response["req_id"])
            if isinstance(history_response.get("req_id"), int) else None
        )
        history_subscription = history_response.get("subscription")
        self.tick_stream_subscription_id = (
            str(history_subscription.get("id"))
            if isinstance(history_subscription, dict) and history_subscription.get("id") else None
        )
        history = history_response.get("history", {})
        prices = history.get("prices", []) if isinstance(history, dict) else []
        history_times = history.get("times", []) if isinstance(history, dict) else []
        reported_pip_size = finite_number(history_response.get("pip_size"))
        if reported_pip_size is None or not reported_pip_size.is_integer():
            raise RunnerError("A Deriv não informou pip_size válido no histórico; o worker não vai inventar a precisão da cotação.")
        self.pip_size = int(reported_pip_size)
        self.last_deriv_epoch = (
            int(finite_number(history_times[-1]))
            if isinstance(history_times, list) and history_times
            and finite_number(history_times[-1]) is not None else None
        )
        self.last_deriv_tick_id = None
        digits = [
            value for value in (last_digit_from_quote(price, self.pip_size) for price in prices)
            if value is not None
        ][-1000:]
        if not digits:
            raise RunnerError("A Deriv não retornou ticks históricos para inicializar a análise.")
        client_id = str(self.session["client_id"])
        seed = await self.api_post("/api/neural/seed", {
            "client_id": client_id,
            "symbol": symbol,
            "digits": digits,
        })
        self.seq = int(seed.get("last_seq", 0) or 0)
        self.session["state"]["lastTradeSeq"] = -100000
        await self.api_post("/api/neural/settings", {
            "client_id": self.session["client_id"],
            "symbol": symbol,
            "require_brier_improvement": bool(self.settings().get("require_brier_improvement", False)),
        })
        self.last_tick_at = time.time()
        # Não publicar RUNNING/CONTRACT_OPEN antes da conciliação inicial da carteira.
        # ticks_history com subscribe=1 já entrega o histórico e mantém o stream
        # contínuo na mesma assinatura, sem janela entre duas requisições.
        balance_response = await self.connection.request({"balance": 1, "subscribe": 1})
        self._accept_balance(balance_response.get("balance"))
        saved_state = self.session.get("state", {})
        self.active_contracts = dict(saved_state.get("activeContracts", {}))
        self._sync_active_contract_state()
        # A carteira é a autoridade para classificar uma posição restaurada como
        # aberta. Se o ID não estiver nela (ou a resposta estiver indisponível),
        # consultamos o estado individual SEM subscribe e mantemos revisão.
        try:
            portfolio_response = await self.connection.request({"portfolio": 1}, timeout=8.0)
            portfolio_data = portfolio_response.get("portfolio", {})
            portfolio_rows = portfolio_data.get("contracts") if isinstance(portfolio_data, dict) else None
            portfolio_ids = {
                str(item.get("contract_id"))
                for item in portfolio_rows
                if isinstance(item, dict) and item.get("contract_id") is not None
            } if isinstance(portfolio_rows, list) else None
            if portfolio_ids is None:
                log.warning("Resposta portfolio sem contracts válida; posições restauradas permanecem em revisão.")
        except Exception as exc:
            portfolio_ids = None
            log.warning("Carteira DEMO ainda não pôde ser consultada na reconexão: %s", str(exc)[:160])

        for contract_id, meta in list(self.active_contracts.items()):
            listed = portfolio_ids is not None and str(contract_id) in portfolio_ids
            if not listed:
                meta["portfolioReviewPending"] = True
                meta["portfolioReviewStatus"] = "NOT_IN_PORTFOLIO" if portfolio_ids is not None else "PORTFOLIO_UNAVAILABLE"
                meta["subscriptionId"] = None
                meta["subscriptionSource"] = None
                self._sync_active_contract_state()
                try:
                    snapshot = await self.connection.request({
                        "proposal_open_contract": 1,
                        "contract_id": int(contract_id),
                    }, timeout=8.0)
                except Exception as exc:
                    log.warning("Snapshot individual do contrato %s falhou durante revisão: %s", contract_id, str(exc)[:160])
                    self._schedule_contract_reconciliation(contract_id, immediate=True)
                    continue
                contract = snapshot.get("proposal_open_contract")
                if isinstance(contract, dict):
                    await self.handle_contract(contract)
                if contract_id in self.active_contracts:
                    self._schedule_contract_reconciliation(contract_id, immediate=True)
                continue

            meta["portfolioReviewPending"] = False
            meta["portfolioReviewStatus"] = None
            try:
                restored_contract = await self.connection.request({
                    "proposal_open_contract": 1,
                    "contract_id": int(contract_id),
                    "subscribe": 1,
                }, timeout=8.0)
            except Exception as exc:
                meta["subscriptionId"] = None
                meta["subscriptionSource"] = None
                log.warning("Não foi possível assinar o acompanhamento do contrato %s: %s", contract_id, str(exc)[:160])
                self._schedule_contract_reconciliation(contract_id, immediate=True)
                continue

            subscription = restored_contract.get("subscription")
            if isinstance(subscription, dict) and subscription.get("id"):
                meta["subscriptionId"] = str(subscription["id"])
                meta["subscriptionSource"] = "proposal_open_contract"
            else:
                meta["subscriptionId"] = None
                meta["subscriptionSource"] = None
            if contract_id in self.active_contracts and meta.get("subscriptionId"):
                self._schedule_contract_watchdog(contract_id)
            contract = restored_contract.get("proposal_open_contract")
            if isinstance(contract, dict):
                await self.handle_contract(contract)
            if contract_id in self.active_contracts and not meta.get("subscriptionId"):
                self._schedule_contract_reconciliation(contract_id, immediate=True)

        await self.update(self.runtime_status(), error=None)
        log.info("Conexão DEMO ativa para %s / %s.", self.session.get("account_id"), symbol)

    def _accept_balance(self, balance: Any) -> None:
        if not isinstance(balance, dict):
            return
        value = finite_number(balance.get("balance"))
        if value is not None:
            self.balance = value
        currency = balance.get("currency")
        if isinstance(currency, str) and currency:
            self.currency = currency

    def observe_tick_received(
        self, received_at: float, received_monotonic: float
    ) -> tuple[int, float | None]:
        """Marca o tick no instante em que o leitor recebe o frame WebSocket."""
        previous = self.last_tick_received_monotonic
        arrival_interval_ms = (
            (received_monotonic - previous) * 1000.0
            if previous is not None else None
        )
        self.last_tick_received_monotonic = received_monotonic
        self.latest_received_tick_counter += 1
        return self.latest_received_tick_counter, arrival_interval_ms

    async def _tick_processing_loop(self) -> None:
        if self.tick_queue is None:
            raise RunnerError("Fila de ticks não foi inicializada.")
        while not self.shutdown_requested:
            (
                tick, received_at, received_monotonic, received_counter,
                arrival_interval_ms, dispatched_monotonic, queue_depth_at_enqueue,
            ) = await self.tick_queue.get()
            try:
                await self.handle_tick(
                    tick,
                    received_at=received_at,
                    received_monotonic=received_monotonic,
                    received_counter=received_counter,
                    arrival_interval_ms=arrival_interval_ms,
                    dispatched_monotonic=dispatched_monotonic,
                    queue_depth_at_enqueue=queue_depth_at_enqueue,
                )
            finally:
                self.tick_queue.task_done()

    def _observe_settlement_task(self, contract_id: str, task: asyncio.Task) -> None:
        if self.settlement_tasks.get(contract_id) is task:
            self.settlement_tasks.pop(contract_id, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            self.settlement_retry_contracts.add(contract_id)
            self._stop_contract_watchdog(contract_id)
            log.warning(
                "Falha ao registrar liquidação do contrato %s: %s. "
                "O estado será reconciliado com portfolio e proposal_open_contract.",
                contract_id,
                str(error)[:220],
            )
            self._schedule_contract_reconciliation(contract_id)
            return

        # A websocket reader can enqueue OPEN and terminal updates back-to-back.
        # Never discard the terminal update merely because an OPEN handler task
        # has not been scheduled by the event loop yet.
        pending = self.pending_settlement_updates.pop(contract_id, None)
        if (
            isinstance(pending, dict)
            and contract_id in self.active_contracts
            and not self.shutdown_requested
        ):
            self._schedule_contract_update(pending)

    def _stop_contract_watchdog(self, contract_id: str) -> None:
        """Wake the monitor and release per-contract watchdog state after settlement."""
        key = str(contract_id)
        wake = self.contract_watchdog_events.get(key)
        if wake is not None:
            wake.set()
        task = self.contract_watchdog_tasks.get(key)
        if task is None or task.done():
            self.contract_watchdog_tasks.pop(key, None)
            self.contract_watchdog_events.pop(key, None)
            self.contract_last_update_monotonic.pop(key, None)
            self.contract_watchdog_attempts.pop(key, None)

    def _schedule_contract_watchdog(self, contract_id: str) -> None:
        """Check a silent contract stream after four seconds, then reattach with backoff."""
        key = str(contract_id)
        if (
            not self.connection or self.shutdown_requested
            or key not in self.active_contracts
            or key in self.settlement_retry_contracts
        ):
            return
        current = self.contract_watchdog_tasks.get(key)
        if current is not None and not current.done():
            return
        self.contract_last_update_monotonic.setdefault(key, time.monotonic())
        self.contract_watchdog_events.setdefault(key, asyncio.Event())

        async def monitor() -> None:
            interval = CONTRACT_RESULT_WATCHDOG_SECONDS
            try:
                while (
                    self.connection and not self.shutdown_requested
                    and key in self.active_contracts
                    and key not in self.settlement_retry_contracts
                    and key not in self.settling_contracts
                ):
                    wake = self.contract_watchdog_events.get(key)
                    if wake is None:
                        return
                    wake.clear()
                    last_update = self.contract_last_update_monotonic.get(key, time.monotonic())
                    remaining = max(0.05, interval - (time.monotonic() - last_update))
                    try:
                        await asyncio.wait_for(wake.wait(), timeout=remaining)
                        interval = CONTRACT_RESULT_WATCHDOG_SECONDS
                        continue
                    except asyncio.TimeoutError:
                        pass

                    if (
                        key not in self.active_contracts
                        or key in self.settlement_retry_contracts
                        or key in self.settling_contracts
                    ):
                        return
                    connection = self.connection
                    if connection is None:
                        return
                    probe_started_after = self.contract_last_update_monotonic.get(key, 0.0)
                    probe_started_at = time.monotonic()
                    try:
                        snapshot = await connection.request({
                            "proposal_open_contract": 1,
                            "contract_id": int(key),
                        }, timeout=8.0)
                        if (
                            key not in self.active_contracts
                            or key in self.settlement_retry_contracts
                            or key in self.settling_contracts
                        ):
                            return
                        contract = snapshot.get("proposal_open_contract")
                        if not isinstance(contract, dict):
                            raise RunnerError(
                                f"A Deriv não devolveu o contrato {key} na verificação de silêncio."
                            )

                        if deriv_contract_is_terminal(contract):
                            log.info(
                                "Watchdog encontrou a liquidação do contrato %s após %.0f ms sem atualização do stream.",
                                key,
                                max(0.0, (probe_started_at - probe_started_after) * 1000.0),
                            )
                            self._schedule_contract_update(contract)
                            settlement_task = self.settlement_tasks.get(key)
                            if settlement_task is not None and not settlement_task.done():
                                await asyncio.shield(settlement_task)
                            return

                        latest_update = self.contract_last_update_monotonic.get(key, 0.0)
                        if latest_update > probe_started_after:
                            interval = CONTRACT_RESULT_WATCHDOG_SECONDS
                            continue

                        meta = self.active_contracts.get(key)
                        if not isinstance(meta, dict):
                            return
                        old_subscription = (
                            str(meta.get("subscriptionId") or "")
                            if meta.get("subscriptionSource") == "proposal_open_contract"
                            else ""
                        )
                        if old_subscription:
                            try:
                                await connection.request({"forget": old_subscription}, timeout=3.0)
                            except Exception as exc:
                                log.warning(
                                    "Não foi possível liberar a assinatura silenciosa %s do contrato %s: %s",
                                    old_subscription, key, str(exc)[:140],
                                )
                        meta["subscriptionId"] = None
                        meta["subscriptionSource"] = None
                        refreshed = await connection.request({
                            "proposal_open_contract": 1,
                            "contract_id": int(key),
                            "subscribe": 1,
                        }, timeout=8.0)
                        if (
                            key not in self.active_contracts
                            or key in self.settlement_retry_contracts
                            or key in self.settling_contracts
                        ):
                            return
                        subscription = refreshed.get("subscription")
                        if isinstance(subscription, dict) and subscription.get("id"):
                            meta["subscriptionId"] = str(subscription["id"])
                            meta["subscriptionSource"] = "proposal_open_contract"
                        refreshed_contract = refreshed.get("proposal_open_contract")
                        if isinstance(refreshed_contract, dict):
                            self.contract_last_update_monotonic[key] = time.monotonic()
                            if deriv_contract_is_terminal(refreshed_contract):
                                self._schedule_contract_update(refreshed_contract)
                                settlement_task = self.settlement_tasks.get(key)
                                if settlement_task is not None and not settlement_task.done():
                                    await asyncio.shield(settlement_task)
                                return
                        if not meta.get("subscriptionId"):
                            self._schedule_contract_reconciliation(key, immediate=True)

                        attempts = self.contract_watchdog_attempts.get(key, 0) + 1
                        self.contract_watchdog_attempts[key] = attempts
                        interval = min(
                            CONTRACT_RESULT_WATCHDOG_MAX_SECONDS,
                            CONTRACT_RESULT_WATCHDOG_SECONDS * (2 ** attempts),
                        )
                        log.warning(
                            "Stream do contrato %s ficou silencioso; snapshot ainda aberto e assinatura reconstruída. Próxima revisão em %.0f s.",
                            key, interval,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        attempts = self.contract_watchdog_attempts.get(key, 0) + 1
                        self.contract_watchdog_attempts[key] = attempts
                        interval = min(
                            CONTRACT_RESULT_WATCHDOG_MAX_SECONDS,
                            CONTRACT_RESULT_WATCHDOG_SECONDS * (2 ** attempts),
                        )
                        log.warning(
                            "Watchdog não conseguiu reconciliar o contrato %s: %s. Nova tentativa em %.0f s.",
                            key, str(exc)[:160], interval,
                        )
            except asyncio.CancelledError:
                raise
            finally:
                current_task = asyncio.current_task()
                if self.contract_watchdog_tasks.get(key) is current_task:
                    self.contract_watchdog_tasks.pop(key, None)
                if key not in self.active_contracts:
                    self.contract_watchdog_events.pop(key, None)
                    self.contract_last_update_monotonic.pop(key, None)
                    self.contract_watchdog_attempts.pop(key, None)

        task = asyncio.create_task(monitor())
        self.contract_watchdog_tasks[key] = task

    def _schedule_contract_update(self, contract: dict[str, Any]) -> None:
        contract_id = str(contract.get("contract_id") or "")
        if not contract_id:
            return
        if contract_id not in self.active_contracts and contract_id != str(self.active_contract or ""):
            # A assinatura pode entregar o primeiro resultado antes de o worker
            # terminar de registrar o ACK da compra. Guarda o evento e associa-o
            # assim que o contract_id entrar no mapa persistido.
            previous = self.pending_contract_updates.get(contract_id)
            previous_time = finite_number(previous.get("exit_spot_time")) if isinstance(previous, dict) else None
            current_time = finite_number(contract.get("exit_spot_time"))
            if previous is None or (current_time is not None and (previous_time is None or current_time >= previous_time)):
                self.pending_contract_updates[contract_id] = dict(contract)
            return
        self.contract_last_update_monotonic[contract_id] = time.monotonic()
        self.contract_watchdog_attempts[contract_id] = 0
        wake = self.contract_watchdog_events.get(contract_id)
        if wake is not None:
            wake.set()
        current = self.settlement_tasks.get(contract_id)
        if current is not None and not current.done():
            pending = self.pending_settlement_updates.get(contract_id)
            if (
                pending is None
                or deriv_contract_is_terminal(contract)
                or not deriv_contract_is_terminal(pending)
            ):
                self.pending_settlement_updates[contract_id] = dict(contract)
            return
        task = asyncio.create_task(self.handle_contract(contract))
        self.settlement_tasks[contract_id] = task
        task.add_done_callback(
            lambda completed, key=contract_id: self._observe_settlement_task(key, completed)
        )

    async def _control_poll_loop(self) -> None:
        """Refresh leases and controls without delaying the WebSocket consumer."""
        while not self.shutdown_requested:
            await asyncio.sleep(CONTROL_POLL_SECONDS)
            if self.shutdown_requested:
                return
            await self.update(self.runtime_status())
            lease = await self.get_lease()
            if lease is None:
                raise RunnerError("A sessão do worker não possui mais um lease válido.")
            self.session.update(lease)
            self.config = self.session.get("settings", {})
            self.desired_state = str(self.session.get("desired_state", "PAUSED")).upper()
            if self.desired_state == "DISCONNECT" and not self.has_open_contracts():
                await self.update("STOPPED", desired_state="STOPPED")
                return
            if self.session.get("status") == "MANUAL_REVIEW":
                return

    async def stream_loop(self) -> None:
        if not self.connection:
            return
        # WebSocket dispatch, neural processing and HTTP control polling run
        # independently. Slow DB/API control calls must never block contract results.
        self.tick_queue = asyncio.Queue()
        processor = asyncio.create_task(self._tick_processing_loop())
        control_poller = asyncio.create_task(self._control_poll_loop())
        try:
            while not self.shutdown_requested:
                if processor.done():
                    error = processor.exception()
                    if error is not None:
                        raise RunnerError("A fila de processamento neural falhou.") from error
                    raise RunnerError("A fila de processamento neural foi encerrada inesperadamente.")
                if control_poller.done():
                    error = control_poller.exception()
                    if error is not None:
                        raise RunnerError("A atualização de controle do worker falhou.") from error
                    return

                try:
                    message = await self.connection.next_message(timeout=1.0)
                except asyncio.TimeoutError:
                    if self.last_tick_at and time.time() - self.last_tick_at > TICK_STALE_SECONDS:
                        raise RunnerError("O fluxo de ticks ficou sem atualização por mais de 75 segundos.")
                    continue
                if message.get("error"):
                    error = message.get("error", {})
                    echo = message.get("echo_req", {}) if isinstance(message.get("echo_req"), dict) else {}
                    log.warning("Deriv respondeu erro %s: %s", error.get("code"), str(error.get("message", ""))[:160])
                    if "proposal_open_contract" in echo:
                        raw_contract_id = echo.get("contract_id")
                        if raw_contract_id is not None:
                            failed_contract_id = str(raw_contract_id)
                            meta = self.active_contracts.get(failed_contract_id)
                            if isinstance(meta, dict):
                                response_req_id = message.get("req_id")
                                if response_req_id is None:
                                    response_req_id = echo.get("req_id")
                                if response_req_id is not None:
                                    meta["lastContractUpdateReqId"] = response_req_id
                                meta["lastContractUpdateErrorCode"] = str(error.get("code") or "DERIV_ERROR")
                                self.record_event(
                                    "CONTRACT_STREAM_ERROR",
                                    f"A Deriv retornou erro no acompanhamento proposal_open_contract do contrato {failed_contract_id}.",
                                    forecast_id=meta.get("forecastId"),
                                    contract_id=failed_contract_id,
                                    proposal_open_contract_last_update_req_id=response_req_id,
                                    proposal_open_contract_last_update_error_code=meta["lastContractUpdateErrorCode"],
                                    error_code=meta["lastContractUpdateErrorCode"],
                                    event_at=meta.get("purchaseEpoch") or meta.get("predictionEpoch"),
                                )
                                meta["subscriptionId"] = None
                                self._schedule_contract_reconciliation(failed_contract_id)
                    continue
                kind = message.get("msg_type")
                if kind == "tick" and isinstance(message.get("tick"), dict):
                    queued_at = finite_number(message.get("_runner_received_at"))
                    queued_monotonic = finite_number(message.get("_runner_received_monotonic"))
                    received_counter = finite_number(message.get("_runner_receive_counter"))
                    arrival_interval_ms = finite_number(message.get("_runner_arrival_interval_ms"))
                    dispatched_monotonic = time.perf_counter()
                    queue_depth_at_enqueue = self.tick_queue.qsize()
                    self.tick_queue.put_nowait((
                        message["tick"],
                        queued_at if queued_at is not None else time.time(),
                        queued_monotonic if queued_monotonic is not None else dispatched_monotonic,
                        int(received_counter) if received_counter is not None else self.latest_received_tick_counter,
                        arrival_interval_ms,
                        dispatched_monotonic,
                        queue_depth_at_enqueue,
                    ))
                elif kind == "balance":
                    # The next independent control poll publishes the new balance;
                    # never await HTTP persistence in the WebSocket dispatcher.
                    self._accept_balance(message.get("balance"))
                elif kind == "proposal_open_contract" and isinstance(message.get("proposal_open_contract"), dict):
                    contract_update = dict(message["proposal_open_contract"])
                    response_req_id = message.get("req_id")
                    if response_req_id is None and isinstance(message.get("echo_req"), dict):
                        response_req_id = message["echo_req"].get("req_id")
                    if response_req_id is not None:
                        contract_update["_runner_response_req_id"] = response_req_id
                    subscription = message.get("subscription")
                    if isinstance(subscription, dict) and subscription.get("id"):
                        contract_update["_runner_subscription_id"] = str(subscription["id"])
                    self._schedule_contract_update(contract_update)
        finally:
            for task in (processor, control_poller):
                if not task.done():
                    task.cancel()
            await asyncio.gather(processor, control_poller, return_exceptions=True)
            watchdogs = list(self.contract_watchdog_tasks.values())
            for task in watchdogs:
                if not task.done():
                    task.cancel()
            if watchdogs:
                await asyncio.gather(*watchdogs, return_exceptions=True)
            self.contract_watchdog_tasks.clear()
            self.contract_watchdog_events.clear()
            self.contract_last_update_monotonic.clear()
            self.contract_watchdog_attempts.clear()
            self.tick_queue = None

    async def handle_tick(
        self,
        tick: dict[str, Any],
        *,
        received_at: float | None = None,
        received_monotonic: float | None = None,
        received_counter: int | None = None,
        arrival_interval_ms: float | None = None,
        dispatched_monotonic: float | None = None,
        queue_depth_at_enqueue: int | None = None,
    ) -> None:
        if tick.get("symbol") and tick.get("symbol") != self.session.get("symbol"):
            return

        # pip_size é o único campo garantido no objeto tick da API Deriv.
        # epoch e id são opcionais; quando a Deriv os fornece, servem para
        # identificar duplicatas e medir o intervalo real da fonte.
        reported_precision = finite_number(tick.get("pip_size"))
        if reported_precision is None or not reported_precision.is_integer():
            raise RunnerError("Tick da Deriv sem pip_size inteiro válido; cálculo de último dígito interrompido.")
        self.pip_size = int(reported_precision)

        tick_id_value = tick.get("id")
        tick_id = str(tick_id_value) if tick_id_value is not None else None
        epoch_value = finite_number(tick.get("epoch"))
        deriv_epoch = int(epoch_value) if epoch_value is not None and epoch_value.is_integer() else None

        if tick_id and tick_id == self.last_deriv_tick_id:
            return
        if deriv_epoch is not None and self.last_deriv_epoch is not None:
            if deriv_epoch <= self.last_deriv_epoch:
                return
            tick_interval_ms = float(deriv_epoch - self.last_deriv_epoch) * 1000.0
        else:
            tick_interval_ms = None
        previous_deriv_epoch = self.last_deriv_epoch
        previous_deriv_tick_id = self.last_deriv_tick_id
        cadence_gap = (
            expected_tick_gap(previous_deriv_epoch, deriv_epoch)
            if previous_deriv_epoch is not None and deriv_epoch is not None else None
        )

        quote = finite_number(tick.get("quote"))
        if quote is None:
            raise RunnerError("Tick da Deriv sem quote numérica; nenhuma previsão foi criada.")
        digit = last_digit_from_quote(quote, self.pip_size)
        if digit is None:
            raise RunnerError("Não foi possível extrair o último dígito usando pip_size da Deriv.")

        received_at = received_at if received_at is not None else time.time()
        received_monotonic = received_monotonic if received_monotonic is not None else time.perf_counter()
        received_counter = (
            int(received_counter)
            if received_counter is not None else int(self.latest_received_tick_counter)
        )
        processing_started_monotonic = time.perf_counter()
        queue_wait_ms = max(0.0, (processing_started_monotonic - received_monotonic) * 1000.0)
        websocket_dispatch_wait_ms = (
            max(0.0, (dispatched_monotonic - received_monotonic) * 1000.0)
            if dispatched_monotonic is not None else None
        )
        processor_queue_wait_ms = (
            max(0.0, (processing_started_monotonic - dispatched_monotonic) * 1000.0)
            if dispatched_monotonic is not None else None
        )
        self.last_tick_at = received_at
        tick_identity = (
            tick_id or f"{self.session['symbol']}:{deriv_epoch}"
            if deriv_epoch is not None else tick_id
        )
        if cadence_gap is not None and deriv_epoch is not None:
            expected_epochs_text = ",".join(
                str(value) for value in cadence_gap["missing_expected_epochs"]
            )
            self.record_event(
                "TICK_GAP",
                (
                    f"Lacuna de cadência: {cadence_gap['missing_expected_tick_count']} "
                    f"janela(s) esperada(s) de {EXPECTED_TICK_INTERVAL_MS:.0f} ms sem tick observado. "
                    "Somente os ticks reais recebidos foram processados; nenhum tick foi criado."
                ),
                seq=self.seq + 1,
                symbol=self.session["symbol"],
                previous_tick_identity=(
                    previous_deriv_tick_id
                    or f"{self.session['symbol']}:{previous_deriv_epoch}"
                ),
                previous_tick_epoch=previous_deriv_epoch,
                tick_identity=tick_identity,
                tick_epoch=deriv_epoch,
                expected_interval_ms=cadence_gap["expected_interval_ms"],
                actual_interval_ms=cadence_gap["actual_interval_ms"],
                missing_expected_tick_count=cadence_gap["missing_expected_tick_count"],
                missing_expected_epochs=expected_epochs_text,
                event_at=deriv_epoch,
            )
        if deriv_epoch is not None:
            self.last_deriv_epoch = deriv_epoch
        if tick_id:
            self.last_deriv_tick_id = tick_id

        self.seq += 1
        # A successor real tick makes all older proposal-only attempts stale.
        # Free those capacity slots immediately; buyReqId/uncertain entries stay.
        self._discard_superseded_unbought_proposals(self.seq)
        api_started = time.perf_counter()
        neural_payload = {
            "client_id": self.session["client_id"],
            "symbol": self.session["symbol"],
            "seq": self.seq,
            "digit": digit,
            "runner_id": self.session["runner_id"],
            "deriv_epoch": deriv_epoch,
            "deriv_tick_id": tick_id or (f"{self.session['symbol']}:{deriv_epoch}" if deriv_epoch is not None else None),
            "worker_received_at": received_at,
            "tick_received_monotonic_ms": received_monotonic * 1000.0,
            "tick_received_monotonic_source": "time.perf_counter",
            "worker_tick_interval_ms": tick_interval_ms,
            "worker_queue_wait_ms": queue_wait_ms,
            "worker_arrival_interval_ms": arrival_interval_ms,
            "worker_websocket_dispatch_wait_ms": websocket_dispatch_wait_ms,
            "worker_processor_queue_wait_ms": processor_queue_wait_ms,
            "worker_queue_depth_at_enqueue": queue_depth_at_enqueue,
        }
        try:
            result = None
            retry_delays = (0.25, 0.6, 1.2)
            for attempt in range(len(retry_delays) + 1):
                try:
                    result = await self.api_post("/api/neural/tick", neural_payload, internal=True)
                    break
                except Exception as error:
                    status_code = int(getattr(error, "status_code", 0) or 0)
                    retryable = (
                        isinstance(error, (httpx.TransportError, TimeoutError))
                        or status_code in {408, 425, 429, 500, 502, 503, 504}
                    )
                    if attempt >= len(retry_delays) or not retryable:
                        raise
                    await asyncio.sleep(retry_delays[attempt])
            if not isinstance(result, dict):
                raise RunnerError("A API neural não confirmou o processamento do tick.")
            if result.get("duplicate"):
                identity = result.get("request_identity", {})
                forecast = result.get("new_forecast")
                forecast_matches = (
                    forecast is None
                    or (
                        isinstance(forecast, dict)
                        and bool(forecast.get("forecast_id"))
                        and forecast.get("deriv_epoch") == neural_payload["deriv_epoch"]
                        and str(forecast.get("deriv_tick_id") or "") == str(neural_payload["deriv_tick_id"] or "")
                    )
                )
                exact_replay = (
                    isinstance(identity, dict)
                    and str(identity.get("client_id") or "") == str(neural_payload["client_id"])
                    and str(identity.get("symbol") or "") == str(neural_payload["symbol"])
                    and int(identity.get("seq", -1)) == int(neural_payload["seq"])
                    and int(identity.get("digit", -1)) == int(neural_payload["digit"])
                    and identity.get("deriv_epoch") == neural_payload["deriv_epoch"]
                    and str(identity.get("deriv_tick_id") or "") == str(neural_payload["deriv_tick_id"] or "")
                    and str(identity.get("deriv_tick_source") or "") == "worker_live_subscription"
                    and forecast_matches
                )
                if not exact_replay:
                    raise RunnerError("Resposta duplicada sem identidade exata do tick original; a sequência neural precisa ser reconciliada.")
                result["duplicate"] = False
        except Exception as exc:
            self._record_tick_audit(
                seq=self.seq,
                epoch=deriv_epoch,
                tick_id=tick_id,
                status="FALHA NO PROCESSAMENTO",
                reason_code="neural_api_error",
                reason="API neural não respondeu: " + str(exc)[:140],
                interval_ms=tick_interval_ms,
                active_contracts=len(self.active_contracts),
                timing={
                    "queue_wait_ms": round(queue_wait_ms, 2),
                    "worker_arrival_interval_ms": arrival_interval_ms,
                    "websocket_dispatch_wait_ms": (
                        round(websocket_dispatch_wait_ms, 2)
                        if websocket_dispatch_wait_ms is not None else None
                    ),
                    "processor_queue_wait_ms": (
                        round(processor_queue_wait_ms, 2)
                        if processor_queue_wait_ms is not None else None
                    ),
                    "queue_depth_at_enqueue": queue_depth_at_enqueue,
                    "worker_to_server_ms": round(
                        max(0.0, (time.time() - received_at) * 1000.0), 2
                    ),
                },
            )
            try:
                await self.update(
                    self.runtime_status(),
                    error="Falha ao processar um tick no servidor neural.",
                )
            except Exception:
                pass
            raise
        if (
            result.get("cadence_valid") is not True
            or not isinstance(result.get("new_forecast"), dict)
            or not result["new_forecast"].get("forecast_id")
        ):
            # O tick continua sendo registrado mesmo quando a cadência ou o
            # contexto neural não autorizam uma previsão operacional.
            worker_state = self.session.setdefault("state", self.state_defaults())
            worker_state["lastPrediction"] = None
            reason = str(
                result.get("trade_block_reason")
                or "O backend não criou uma previsão executável para este tick."
            )[:180]
            cadence_ok = result.get("cadence_valid") is True
            self._record_tick_audit(
                seq=self.seq,
                epoch=deriv_epoch,
                tick_id=tick_id,
                status="NÃO OPERADO",
                reason_code="forecast_not_created" if cadence_ok else "invalid_tick_cadence",
                reason=reason,
                interval_ms=tick_interval_ms,
                active_contracts=len(self.active_contracts),
                pending_buys=len(worker_state.get("pendingBuyRequests", {}))
                    if isinstance(worker_state.get("pendingBuyRequests"), dict) else 0,
                timing={
                    "queue_wait_ms": round(queue_wait_ms, 2),
                    "worker_arrival_interval_ms": arrival_interval_ms,
                    "websocket_dispatch_wait_ms": (
                        round(websocket_dispatch_wait_ms, 2)
                        if websocket_dispatch_wait_ms is not None else None
                    ),
                    "processor_queue_wait_ms": (
                        round(processor_queue_wait_ms, 2)
                        if processor_queue_wait_ms is not None else None
                    ),
                    "queue_depth_at_enqueue": queue_depth_at_enqueue,
                    "worker_processing_ms": round((time.perf_counter() - received_monotonic) * 1000.0, 2),
                },
            )
            await self.update(self.runtime_status())
            return
        api_round_trip_ms = (time.perf_counter() - api_started) * 1000.0
        prediction_ready_at = time.time()
        prediction_ready_monotonic = time.perf_counter()
        server_timing = result.get("tick_timing") if isinstance(result.get("tick_timing"), dict) else {}
        forecast_record = result.get("new_forecast") if isinstance(result.get("new_forecast"), dict) else {}
        forecast_id_value = forecast_record.get("forecast_id")
        forecast_id = str(forecast_id_value) if forecast_id_value else None
        worker_processing_ms = round((time.perf_counter() - received_monotonic) * 1000.0, 2)
        telemetry = {
            "forecast_id": forecast_id,
            "seq": self.seq,
            "deriv_epoch": deriv_epoch,
            "deriv_tick_id": tick_id or f"{self.session['symbol']}:{deriv_epoch}",
            "deriv_tick_interval_ms": round(tick_interval_ms, 2) if tick_interval_ms is not None else None,
            "expected_tick_interval_ms": EXPECTED_TICK_INTERVAL_MS,
            "cadence_gap_count": cadence_gap["missing_expected_tick_count"] if cadence_gap else 0,
            "cadence_gap_expected_epochs": (
                ",".join(str(value) for value in cadence_gap["missing_expected_epochs"])
                if cadence_gap else None
            ),
            "cadence_status": "GAP_OBSERVED" if cadence_gap else "NO_GAP_DETECTED",
            "worker_arrival_interval_ms": round(arrival_interval_ms, 2) if arrival_interval_ms is not None else None,
            "websocket_dispatch_wait_ms": (
                round(websocket_dispatch_wait_ms, 2)
                if websocket_dispatch_wait_ms is not None else None
            ),
            "processor_queue_wait_ms": (
                round(processor_queue_wait_ms, 2)
                if processor_queue_wait_ms is not None else None
            ),
            "queue_wait_ms": round(queue_wait_ms, 2),
            "queue_depth_at_enqueue": queue_depth_at_enqueue,
            "queue_depth_at_processing": self.tick_queue.qsize() if self.tick_queue is not None else 0,
            "received_counter": received_counter,
            "api_round_trip_ms": round(api_round_trip_ms, 2),
            "worker_to_server_ms": server_timing.get("worker_to_server_ms"),
            "lock_wait_ms": result.get("lock_wait_ms"),
            "model_ms": result.get("model_processing_ms"),
            "server_compute_ms": server_timing.get("server_compute_ms"),
            "persistence_ms": result.get("persistence_ms"),
            "server_total_ms": result.get("server_processing_ms"),
            "received_at": received_at,
            "tick_received_monotonic_ms": round(received_monotonic * 1000.0, 3),
            "tick_received_monotonic_source": "time.perf_counter",
            "prediction_ready_at": prediction_ready_at,
            "prediction_ready_monotonic_ms": round(prediction_ready_monotonic * 1000.0, 3),
            "worker_processing_ms": worker_processing_ms,
        }
        worker_state = self.session.setdefault("state", self.state_defaults())
        worker_state["lastTickTelemetry"] = telemetry
        if forecast_id:
            history = worker_state.get("tickTelemetryHistory")
            if not isinstance(history, list):
                history = []
            history = [
                item for item in history
                if not isinstance(item, dict) or str(item.get("forecast_id") or "") != forecast_id
            ]
            history.append({
                "forecast_id": forecast_id,
                "seq": self.seq,
                "created_at": prediction_ready_at,
                "timing": {
                    key: value for key, value in telemetry.items()
                    if key not in {"forecast_id", "seq"}
                },
            })
            worker_state["tickTelemetryHistory"] = history[-500:]
        ensemble = result.get("ensemble") if isinstance(result.get("ensemble"), dict) else {}
        decision = str(ensemble.get("decision", "WAIT"))
        prediction = {
            "seq": self.seq,
            "derivEpoch": deriv_epoch,
            "derivTickId": tick_identity,
            "tickStreamReqId": self.tick_stream_req_id,
            "tickStreamSubscriptionId": self.tick_stream_subscription_id,
            "decision": decision,
            "pEven": finite_number(ensemble.get("p_even")),
            "pOdd": finite_number(ensemble.get("p_odd")),
            "votesEven": int(ensemble.get("votes_even", 0) or 0),
            "votesOdd": int(ensemble.get("votes_odd", 0) or 0),
            "votesNeutral": int(ensemble.get("votes_neutral", 0) or 0),
            "eligible": bool(result.get("eligible_for_demo_trade")),
            "forecastId": (result.get("new_forecast") or {}).get("forecast_id"),
            "contextKey": (ensemble.get("professor") or {}).get("context_key"),
            "pDecision": finite_number(ensemble.get("decision_probability")),
            "tradeBlockReason": str(result.get("trade_block_reason", ""))[:180],
            "receiveCounter": received_counter,
            "tickReceivedMonotonic": received_monotonic,
            "predictionReadyMonotonic": prediction_ready_monotonic,
            "tickIntervalMs": tick_interval_ms,
            "timing": telemetry,
        }
        state = self.session["state"]
        state["lastPrediction"] = prediction
        # Previsões permanecem no histórico neural, não no diário de compras.
        # O diário de eventos fica reservado a compras e liquidações.
        # O detalhe de latência de cada previsão segue pelo canal WebSocket ao painel.
        pending_buy_requests = state.get("pendingBuyRequests", {})
        pending_buy_count = len(pending_buy_requests) if isinstance(pending_buy_requests, dict) else 0
        entry_reason_code = ""
        entry_reason = ""
        portfolio_review_pending = any(
            bool(meta.get("portfolioReviewPending"))
            for meta in self.active_contracts.values()
        )
        settlement_review_pending = any(
            bool(meta.get("settlementReviewPending"))
            for meta in self.active_contracts.values()
        )
        settlement_pending = bool(
            self.settlement_retry_contracts
            or portfolio_review_pending
            or settlement_review_pending
        )
        dispatch_allowed = (
            self.desired_state == "RUNNING"
            and decision in ("EVEN", "ODD")
            and not state.get("buyUncertain")
            and not settlement_pending
            and bool(self.settings().get("enabled", True))
        )
        if self.desired_state != "RUNNING":
            entry_reason_code = "automation_paused"
            entry_reason = "Automação pausada; o tick foi analisado, mas nenhuma proposta foi enviada."
        elif settlement_pending:
            entry_reason_code = "settlement_persistence_pending"
            entry_reason = "Existe contrato em revisão de carteira ou liquidação financeira pendente; novas entradas permanecem protegidas até a confirmação da Deriv."
        elif state.get("buyUncertain"):
            entry_reason_code = "buy_confirmation_uncertain"
            entry_reason = "Existe uma compra sem confirmação; revisão da conta necessária antes de novas entradas."
        elif not bool(self.settings().get("enabled", True)):
            entry_reason_code = "worker_trading_disabled"
            entry_reason = "Execução do worker desativada nas configurações."
        elif decision not in ("EVEN", "ODD"):
            entry_reason_code = "no_final_direction"
            entry_reason = f"Previsão {decision}; somente a direção final PAR/ÍMPAR pode gerar proposta."
        elif len(self.active_contracts) + pending_buy_count >= MAX_ACTIVE_CONTRACTS:
            entry_reason_code = "open_contract_capacity"
            entry_reason = "Limite de contratos abertos e compras pendentes atingido."
        elif len(self.trade_tasks) >= MAX_PENDING_TRADE_TASKS:
            entry_reason_code = "pending_proposal_capacity"
            entry_reason = "Fila de propostas pendentes atingiu o limite de segurança."
        # As posições abertas são independentes até o limite configurado.
        # Cada proposta precisa permanecer vinculada à previsão de seu próprio tick.
        if dispatch_allowed and not entry_reason_code:
            self._record_tick_audit(
                seq=self.seq,
                epoch=deriv_epoch,
                tick_id=tick_id,
                status="ENTRADA ELEGÍVEL",
                reason_code="proposal_task_started",
                reason="Previsão elegível; verificação da janela do tick e cotação iniciadas.",
                decision=decision,
                forecast_id=forecast_id,
                interval_ms=tick_interval_ms,
                active_contracts=len(self.active_contracts),
                pending_buys=pending_buy_count,
                timing=telemetry,
            )
            task = asyncio.create_task(self.maybe_trade(result, prediction))
            self.trade_tasks[self.seq] = task
            task.add_done_callback(self._observe_trade_task)
        else:
            self._record_tick_audit(
                seq=self.seq,
                epoch=deriv_epoch,
                tick_id=tick_id,
                status="NÃO OPERADO",
                reason_code=entry_reason_code or "entry_not_dispatched",
                reason=entry_reason or "A entrada não passou pelos controles de execução.",
                decision=decision,
                forecast_id=forecast_id,
                interval_ms=tick_interval_ms,
                active_contracts=len(self.active_contracts),
                pending_buys=pending_buy_count,
                timing=telemetry,
            )
            if entry_reason_code in {"pending_proposal_capacity", "open_contract_capacity"}:
                self.record_event(
                    "ENTRY_SKIPPED",
                    f"Entrada não enviada no tick #{self.seq}: {entry_reason}",
                    seq=self.seq,
                    forecast_id=forecast_id,
                    reason_code=entry_reason_code,
                    active_contracts=len(self.active_contracts),
                    pending_buys=pending_buy_count,
                    event_at=deriv_epoch,
                )
        # A análise dos ticks continua serial; as compras e liquidações têm
        # tarefas independentes vinculadas ao forecast/tick de origem.

    def _observe_trade_task(self, task: asyncio.Task) -> None:
        for seq, registered in list(self.trade_tasks.items()):
            if registered is task:
                self.trade_tasks.pop(seq, None)
                break
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            log.warning(
                "Falha no fluxo de entrada do tick: %s",
                str(error)[:220],
            )

    def settings(self) -> dict[str, Any]:
        settings = self.config if isinstance(self.config, dict) else {}
        return settings

    def _next_deriv_request_id(self) -> int:
        """Reserva req_id antes do envio, inclusive para auditar timeouts."""
        connection = self.connection
        if connection is None:
            raise RunnerError("WebSocket da Deriv indisponível.")
        allocator = getattr(connection, "next_request_id", None)
        if callable(allocator):
            return int(allocator())
        current = int(getattr(connection, "request_id", 100) or 100)
        request_id = current + 1
        try:
            setattr(connection, "request_id", request_id)
        except Exception:
            pass
        return request_id

    def _buy_interval_remaining_ms(self, state: dict[str, Any]) -> float:
        last_buy_at_ms = finite_number(state.get("lastBuyRequestAtMs"))
        if last_buy_at_ms is None or last_buy_at_ms <= 0:
            return 0.0
        if self.last_buy_request_monotonic is not None:
            elapsed_ms = max(
                0.0,
                (time.perf_counter() - self.last_buy_request_monotonic) * 1000.0,
            )
        else:
            elapsed_ms = max(0.0, time.time() * 1000.0 - last_buy_at_ms)
        return max(0.0, MIN_BUY_INTERVAL_MS - elapsed_ms)

    def _prediction_is_current_tick(self, prediction: dict[str, Any]) -> bool:
        prediction_epoch = finite_number(prediction.get("derivEpoch"))
        if (
            prediction_epoch is not None
            and self.last_deriv_epoch is not None
            and int(prediction_epoch) != int(self.last_deriv_epoch)
        ):
            return False
        expected_receive_counter = finite_number(prediction.get("receiveCounter"))
        if expected_receive_counter is not None and expected_receive_counter > 0:
            latest_receive_counter = int(self.latest_received_tick_counter or 0)
            if latest_receive_counter > 0 and int(expected_receive_counter) != latest_receive_counter:
                return False
        prediction_tick_id = str(prediction.get("derivTickId") or "")
        latest_tick_id = str(self.last_deriv_tick_id or "")
        if prediction_tick_id and latest_tick_id and prediction_tick_id != latest_tick_id:
            return False
        return True

    async def maybe_trade(self, result: dict[str, Any], prediction: dict[str, Any]) -> None:
        """Wait for the prior contract outside the buy lock, then process this tick."""
        contract_idle_result = None
        forecast = result.get("new_forecast") if isinstance(result, dict) else None
        forecast_id = str(forecast.get("forecast_id") or "") if isinstance(forecast, dict) else ""
        prediction_seq = int(prediction.get("seq", 0) or 0)
        should_wait_for_contract = (
            isinstance(result, dict)
            and result.get("cadence_valid") is True
            and bool(forecast_id)
            and forecast_id == str(prediction.get("forecastId") or "")
            and prediction_seq > 0
            and prediction.get("decision") in ("EVEN", "ODD")
            and self.desired_state == "RUNNING"
            and not self.settlement_retry_contracts
        )
        if should_wait_for_contract:
            contract_idle_started = time.perf_counter()
            idle, idle_reason, idle_age_ms = await self._wait_for_contract_idle(prediction)
            contract_idle_wait_ms = max(
                0.0, (time.perf_counter() - contract_idle_started) * 1000.0
            )
            contract_idle_result = (
                idle, idle_reason, idle_age_ms, contract_idle_wait_ms
            )

        # Proposal requests are correlated independently by req_id/forecast_id.
        # Do not hold a global lock while waiting for Deriv: a slow quote for an
        # older tick must not stall the proposal pipeline for a newer real tick.
        # buy_send_lock is retained for the final one-at-a-time purchase gate.
        await self._maybe_trade_for_tick(
            result,
            prediction,
            contract_idle_result=contract_idle_result,
        )

    async def _maybe_trade_for_tick(
        self,
        result: dict[str, Any],
        prediction: dict[str, Any],
        *,
        contract_idle_result: tuple[bool, str, float | None, float] | None = None,
    ) -> None:
        """Buy only while the proposal and latest live tick match the prediction."""
        trade_started_monotonic = time.perf_counter()
        prediction_ready_monotonic = finite_number(prediction.get("predictionReadyMonotonic"))
        prediction_to_trade_start_ms = (
            max(0.0, (trade_started_monotonic - prediction_ready_monotonic) * 1000.0)
            if prediction_ready_monotonic is not None else None
        )
        prediction_seq = int(prediction.get("seq", 0) or 0)
        prediction_epoch = finite_number(prediction.get("derivEpoch"))
        forecast = result.get("new_forecast") if isinstance(result, dict) else None
        forecast_id = str(forecast.get("forecast_id") or "") if isinstance(forecast, dict) else ""
        prediction_forecast_id = str(prediction.get("forecastId") or "")
        if (
            not isinstance(result, dict)
            or result.get("cadence_valid") is not True
            or not isinstance(forecast, dict)
            or not forecast_id
            or forecast_id != prediction_forecast_id
            or prediction_seq <= 0
            or prediction.get("decision") not in ("EVEN", "ODD")
        ):
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: sem tick válido, forecast_id correspondente ou direção final PAR/ÍMPAR.",
                seq=prediction_seq,
                forecast_id=forecast_id or prediction_forecast_id or None,
                reason_code="final_forecast_not_executable",
                event_at=prediction_epoch,
            )
            return
        if self.desired_state != "RUNNING":
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: a automação deixou de estar RUNNING antes da cotação.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="automation_paused_before_proposal",
                current_seq=self.seq,
                receive_counter=int(prediction.get("receiveCounter", 0) or 0),
                latest_receive_counter=self.latest_received_tick_counter,
                event_at=prediction_epoch,
            )
            return

        state = self.session["state"]
        if self.settlement_retry_contracts:
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada bloqueada: existe liquidação financeira não confirmada; nenhuma nova compra será feita antes da reconciliação.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="settlement_persistence_pending",
                pending_contracts=sorted(self.settlement_retry_contracts),
                event_at=prediction_epoch,
            )
            return
        if contract_idle_result is None:
            # This can occur only when the state changed between the cheap
            # pre-wait validation and lock acquisition. Never block here while
            # holding the pipeline lock; take a fail-closed instant snapshot.
            self._refresh_contract_idle_event()
            idle = (
                not self.active_contracts
                and not self.settling_contracts
                and not self.settlement_retry_contracts
            )
            idle_reason = (
                "settlement_persistence_pending"
                if self.settlement_retry_contracts
                else "prior_contract_still_open" if not idle else "ready"
            )
            idle_age_ms = None
            contract_idle_wait_ms = 0.0
        else:
            idle, idle_reason, idle_age_ms, contract_idle_wait_ms = contract_idle_result

        # Another task may have opened a contract while this forecast waited
        # outside the lock. Recheck inside the lock to prevent overlapping buys.
        self._refresh_contract_idle_event()
        if self.settlement_retry_contracts:
            idle = False
            idle_reason = "settlement_persistence_pending"
        elif self.active_contracts or self.settling_contracts:
            idle = False
            idle_reason = "prior_contract_still_open"

        trade_timing = dict(
            prediction.get("timing")
            if isinstance(prediction.get("timing"), dict) else {}
        )
        if prediction_to_trade_start_ms is not None:
            trade_timing["prediction_to_trade_start_ms"] = round(prediction_to_trade_start_ms, 2)
        trade_timing["contract_idle_wait_ms"] = round(contract_idle_wait_ms, 2)
        if not idle:
            state["lastTradeSeq"] = max(int(state.get("lastTradeSeq", -100000)), prediction_seq)
            self.record_event(
                "ENTRY_SKIPPED",
                "Sinal descartado enquanto a posição anterior era liquidada; a proposta não será deslocada para outro tick.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code=idle_reason,
                signal_age_ms=idle_age_ms,
                contract_idle_wait_ms=round(contract_idle_wait_ms, 2),
                timing=trade_timing,
                event_at=prediction_epoch,
            )
            return
        if not self._prediction_is_current_tick(prediction):
            state["lastTradeSeq"] = max(int(state.get("lastTradeSeq", -100000)), prediction_seq)
            self.record_event(
                "ENTRY_SKIPPED",
                "Sinal descartado: um tick sucessor já foi recebido enquanto o contrato anterior era liquidado.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="tick_superseded_waiting_for_contract",
                latest_deriv_epoch=self.last_deriv_epoch,
                latest_receive_counter=self.latest_received_tick_counter,
                expected_receive_counter=prediction.get("receiveCounter"),
                event_at=prediction_epoch,
            )
            return
        remaining_buy_interval_ms = self._buy_interval_remaining_ms(state)
        if remaining_buy_interval_ms > 0:
            await asyncio.sleep(remaining_buy_interval_ms / 1000.0)
            received_monotonic_value = finite_number(prediction.get("tickReceivedMonotonic"))
            signal_age_ms = (
                max(0.0, (time.perf_counter() - received_monotonic_value) * 1000.0)
                if received_monotonic_value is not None else float("inf")
            )
            if (
                not self._prediction_is_current_tick(prediction)
                or signal_age_ms >= MAX_EXECUTABLE_TICK_AGE_MS
            ):
                state["lastTradeSeq"] = max(int(state.get("lastTradeSeq", -100000)), prediction_seq)
                self.record_event(
                    "ENTRY_SKIPPED",
                    "Sinal descartado durante o intervalo de 1.700 ms: o tick de origem já não é atual.",
                    seq=prediction_seq,
                    forecast_id=prediction.get("forecastId"),
                    reason_code="tick_superseded_during_buy_interval",
                    minimum_interval_ms=MIN_BUY_INTERVAL_MS,
                    signal_age_ms=round(signal_age_ms, 2) if math.isfinite(signal_age_ms) else None,
                    event_at=prediction_epoch,
                )
                return
        if state.get("buyUncertain") or not bool(self.settings().get("enabled", True)):
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: confirmação de compra incerta ou execução desativada.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="buy_uncertain_or_disabled",
                event_at=prediction_epoch,
            )
            return
        pending_requests = state.setdefault("pendingBuyRequests", {})
        if not isinstance(pending_requests, dict):
            pending_requests = {}
            state["pendingBuyRequests"] = pending_requests
        self._discard_superseded_unbought_proposals(prediction_seq)
        if prediction_seq <= int(state.get("lastTradeSeq", -100000)):
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: a sequência deste tick já foi processada.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="duplicate_trade_sequence",
                event_at=prediction_epoch,
            )
            return
        if len(self.active_contracts) + len(pending_requests) >= MAX_ACTIVE_CONTRACTS:
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: limite de contratos abertos e compras pendentes atingido.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="open_contract_capacity",
                active_contracts=len(self.active_contracts),
                pending_buys=len(pending_requests),
                event_at=prediction_epoch,
            )
            return

        stake_base = finite_number(self.settings().get("stake"))
        multiplier = finite_number(self.settings().get("martingale_multiplier"))
        max_loss = finite_number(self.settings().get("max_loss"))
        max_levels_value = self.settings().get("max_martingale_levels", 5)
        max_levels = None if max_levels_value is None else int(max_levels_value)
        step = int(state.get("martingaleStep", 0) or 0)

        if stake_base is None or stake_base < MIN_STAKE or stake_base > MAX_STAKE:
            await self.update("PAUSED", error="Stake base inválida. Mínimo 0,35.")
            await self._pause_on_server()
            return
        if multiplier is None or not 1.01 <= multiplier <= 10.0:
            await self.update("PAUSED", error="Multiplicador do martingale inválido.")
            await self._pause_on_server()
            return
        if max_loss is None or max_loss < MIN_STAKE:
            await self.update("PAUSED", error="Limite de perda inválido.")
            await self._pause_on_server()
            return
        if max_levels is not None and not 0 <= max_levels <= 5:
            await self.update("PAUSED", error="Quantidade de níveis do martingale inválida.")
            await self._pause_on_server()
            return
        if max_levels == 0:
            step = 0
        if max_levels is not None and step > max_levels:
            await self.update("PAUSED", error="Limite de martingale atingido; novas entradas bloqueadas.")
            await self._pause_on_server()
            return
        if float(state.get("pl", 0.0)) <= -abs(max_loss):
            await self.update("PAUSED", error="Limite de perda da sessão atingido.")
            await self._pause_on_server()
            return

        amount = round(stake_base * (multiplier ** step) + 1e-9, 2)
        if not math.isfinite(amount) or amount < MIN_STAKE or amount > MAX_STAKE:
            await self.update("PAUSED", error="Stake calculada fora do limite numérico seguro.")
            await self._pause_on_server()
            return
        if self.balance is None:
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: aguardando saldo confirmado pela Deriv.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="balance_pending",
                event_at=prediction_epoch,
            )
            return
        if amount > self.balance:
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada bloqueada: saldo DEMO insuficiente para a próxima stake.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="insufficient_balance",
                required_stake=amount,
                available_balance=self.balance,
                event_at=prediction_epoch,
            )
            await self.update("PAUSED", error="Saldo DEMO insuficiente para a próxima stake.")
            await self._pause_on_server()
            return
        if len(self.active_contracts) + len(pending_requests) >= MAX_ACTIVE_CONTRACTS:
            self.record_event(
                "ENTRY_SKIPPED",
                "Entrada não iniciada: limite de contratos abertos e compras pendentes atingido na última verificação.",
                seq=prediction_seq,
                forecast_id=prediction.get("forecastId"),
                reason_code="open_contract_capacity",
                active_contracts=len(self.active_contracts),
                pending_buys=len(pending_requests),
                event_at=prediction_epoch,
            )
            return

        contract_type = "DIGITEVEN" if prediction["decision"] == "EVEN" else "DIGITODD"
        votes_for = prediction["votesEven"] if contract_type == "DIGITEVEN" else prediction["votesOdd"]
        prediction_epoch = finite_number(prediction.get("derivEpoch"))
        currency = self.currency or ""
        meta = {
            "type": contract_type,
            "direction": prediction["decision"],
            "amount": amount,
            "step": step,
            "symbol": self.session["symbol"],
            "forecastId": prediction.get("forecastId"),
            "contextKey": prediction.get("contextKey"),
            "decisionProbability": prediction.get("pDecision"),
            "askPrice": amount,
            "payout": None,
            "votesFor": votes_for,
            "predictionSeq": prediction_seq,
            "predictionEpoch": prediction_epoch,
            "derivTickId": result.get("deriv_tick_id"),
            "tickIntervalMs": result.get("cadence_interval_ms"),
            "timing": trade_timing,
        }
        # O registro pendente é uma cópia inicial, mas passa a ser a referência
        # única para a tentativa; req_ids e IDs de resposta são gravados nela.
        state["lastTradeSeq"] = prediction_seq
        pending_requests[str(prediction_seq)] = dict(meta)
        meta = pending_requests[str(prediction_seq)]
        forecast_trace_key = str(meta.get("forecastId") or "")
        if forecast_trace_key:
            self.execution_meta_by_forecast[forecast_trace_key] = meta
            while len(self.execution_meta_by_forecast) > 500:
                self.execution_meta_by_forecast.pop(next(iter(self.execution_meta_by_forecast)))
        def signal_currentness() -> tuple[bool, str, float | None, float | None]:
            received_monotonic_value = finite_number(prediction.get("tickReceivedMonotonic"))
            interval_ms_value = finite_number(prediction.get("tickIntervalMs"))
            if received_monotonic_value is None or interval_ms_value is None or interval_ms_value <= 0:
                return False, "invalid_tick_clock", None, None
            signal_age_ms = max(0.0, (time.perf_counter() - received_monotonic_value) * 1000.0)
            execution_window_ms = MAX_EXECUTABLE_TICK_AGE_MS
            if self.desired_state != "RUNNING":
                return False, "automation_paused", signal_age_ms, execution_window_ms
            if not self._prediction_is_current_tick(prediction):
                return False, "tick_superseded_before_proposal", signal_age_ms, execution_window_ms
            if signal_age_ms >= execution_window_ms:
                return False, "tick_expired_before_proposal", signal_age_ms, execution_window_ms
            return True, "current", signal_age_ms, execution_window_ms

        def signal_is_current() -> bool:
            return signal_currentness()[0]

        initial_current, initial_reason, initial_age_ms, execution_window_ms = signal_currentness()
        if not initial_current:
            pending_requests.pop(str(prediction_seq), None)
            explanation = (
                "um tick mais recente chegou antes da proposta"
                if initial_reason == "tick_superseded_before_proposal"
                else "a janela segura do tick expirou antes da proposta"
                if initial_reason == "tick_expired_before_proposal"
                else "o relógio do tick ou o estado da automação ficou inválido"
            )
            self.record_event(
                "ENTRY_SKIPPED",
                "Sinal descartado antes da cotação: " + explanation + ".",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                reason_code=initial_reason,
                signal_age_ms=initial_age_ms,
                execution_window_ms=execution_window_ms,
                expected_receive_counter=int(prediction.get("receiveCounter", 0) or 0),
                latest_receive_counter=int(self.latest_received_tick_counter or 0),
                expected_deriv_tick_id=prediction.get("derivTickId"),
                latest_deriv_tick_id=self.last_deriv_tick_id,
                timing=meta.get("timing"),
                event_at=prediction_epoch,
            )
            await self.update(self.runtime_status())
            return

        if not self.connection:
            pending_requests.pop(str(prediction_seq), None)
            self.record_event(
                "ENTRY_SKIPPED",
                "Cotação não enviada: conexão WebSocket da Deriv indisponível.",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                reason_code="deriv_connection_unavailable_before_proposal",
                event_at=prediction_epoch,
            )
            await self.update(self.runtime_status())
            return
        await self.update("BUYING")
        # A atualização de estado pode aguardar I/O. Revalide o tick original
        # imediatamente antes de reservar req_id e enviar a cotação.
        final_current, final_reason, final_age_ms, final_window_ms = signal_currentness()
        if not final_current:
            pending_requests.pop(str(prediction_seq), None)
            explanation = (
                "um tick sucessor chegou durante a atualização do estado"
                if final_reason == "tick_superseded_before_proposal"
                else "a janela do tick expirou durante a atualização do estado"
                if final_reason == "tick_expired_before_proposal"
                else "a automação ou o relógio do tick deixou de ser válido"
            )
            self.record_event(
                "ENTRY_SKIPPED",
                "Sinal descartado antes da cotação: " + explanation + ".",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                reason_code=final_reason,
                signal_age_ms=round(final_age_ms, 2) if final_age_ms is not None else None,
                execution_window_ms=final_window_ms,
                expected_receive_counter=int(prediction.get("receiveCounter", 0) or 0),
                latest_receive_counter=int(self.latest_received_tick_counter or 0),
                expected_deriv_tick_id=prediction.get("derivTickId"),
                latest_deriv_tick_id=self.last_deriv_tick_id,
                timing=meta.get("timing"),
                event_at=prediction_epoch,
            )
            await self.update(self.runtime_status())
            return
        proposal_req_id = self._next_deriv_request_id()
        meta["proposalReqId"] = proposal_req_id
        self.record_event(
            "PROPOSAL_SUBMITTED",
            f"Cotação solicitada à Deriv: {contract_type} · stake {amount:.2f}.",
            seq=prediction_seq,
            forecast_id=meta.get("forecastId"),
            direction=meta.get("direction"),
            ask_price=amount,
            votes_for=votes_for,
            timing=meta.get("timing"),
            event_at=prediction_epoch,
        )

        buy_sent = False
        phase = "proposal"
        proposal_started_monotonic = time.perf_counter()
        proposal_latency_ms: float | None = None
        buy_started_monotonic: float | None = None
        trade_correlation = {
            "prediction_seq": prediction_seq,
            "forecast_id": str(meta.get("forecastId") or ""),
            "deriv_tick_id": str(meta.get("derivTickId") or ""),
            "deriv_epoch": int(prediction_epoch or 0),
        }
        try:
            proposed = await self.connection.request({
                "proposal": 1,
                "amount": amount,
                "basis": "stake",
                "contract_type": contract_type,
                "currency": currency,
                "duration": 1,
                "duration_unit": "t",
                "underlying_symbol": self.session["symbol"],
                "passthrough": trade_correlation,
                "req_id": proposal_req_id,
            }, timeout=8.0)
            proposal_response_monotonic = time.perf_counter()
            meta["proposalResponseReqId"] = proposed.get("req_id") or proposal_req_id
            proposal_echo = proposed.get("echo_req", {}).get("passthrough") if isinstance(proposed.get("echo_req"), dict) else None
            if isinstance(proposal_echo, dict) and any(
                str(proposal_echo.get(key)) != str(value) for key, value in trade_correlation.items()
            ):
                raise RunnerError("A Deriv devolveu uma proposta com passthrough de outro tick.")
            proposal = proposed.get("proposal")
            proposal_id = proposal.get("id") if isinstance(proposal, dict) else None
            proposal_spot_time = finite_number(proposal.get("spot_time")) if isinstance(proposal, dict) else None
            ask_price = finite_number(proposal.get("ask_price")) if isinstance(proposal, dict) else None
            proposal_latency_ms = (time.perf_counter() - proposal_started_monotonic) * 1000.0
            meta["proposalLatencyMs"] = round(proposal_latency_ms, 2)
            meta["timing"]["proposal_request_ms"] = round(proposal_latency_ms, 2)
            if not proposal_id or proposal_spot_time is None or ask_price is None or ask_price <= 0:
                raise RunnerError("A Deriv retornou proposta sem id, spot_time ou ask_price válido.")
            meta["proposalId"] = str(proposal_id)
            meta["proposalSpotEpoch"] = proposal_spot_time
            meta["askPrice"] = ask_price
            meta["payout"] = finite_number(proposal.get("payout"))
            if int(proposal_spot_time) != int(prediction_epoch or 0):
                pending_requests.pop(str(prediction_seq), None)
                self.record_event(
                    "ENTRY_SKIPPED",
                    "Proposta descartada: spot_time não corresponde ao tick que originou a previsão.",
                    seq=prediction_seq,
                    forecast_id=meta.get("forecastId"),
                    reason_code="proposal_spot_time_mismatch",
                    proposal_spot_time=proposal_spot_time,
                    prediction_epoch=prediction_epoch,
                    proposal_latency_ms=round(proposal_latency_ms, 2) if proposal_latency_ms is not None else None,
                    timing=meta.get("timing"),
                    event_at=prediction_epoch,
                )
                await self.update(self.runtime_status())
                return
            # A proposta precisa continuar vinculada ao tick mais recente no
            # instante do envio. Um successor já recebido invalida esta cotação.
            phase = "buy"
            if not self._prediction_is_current_tick(prediction):
                pending_requests.pop(str(prediction_seq), None)
                self.record_event(
                    "ENTRY_SKIPPED",
                    "Proposta descartada: um tick sucessor foi recebido antes do envio do buy; a cotação antiga não será comprada.",
                    seq=prediction_seq,
                    forecast_id=meta.get("ForecastId") or meta.get("forecastId"),
                    reason_code="tick_superseded_before_buy",
                    proposal_spot_time=proposal_spot_time,
                    latest_deriv_epoch=self.last_deriv_epoch,
                    latest_receive_counter=self.latest_received_tick_counter,
                    expected_receive_counter=prediction.get("receiveCounter"),
                    superseded_by_seq=meta.get("supersededByTickSeq"),
                    event_at=prediction_epoch,
                )
                await self.update(self.runtime_status())
                return
            buy_send_lock_wait_started = time.perf_counter()
            async with self.buy_send_lock:
                buy_send_lock_wait_ms = max(
                    0.0, (time.perf_counter() - buy_send_lock_wait_started) * 1000.0
                )
                meta["timing"]["buy_send_lock_wait_ms"] = round(buy_send_lock_wait_ms, 2)

                # A different tick may have arrived while this proposal was
                # waiting for Deriv or for the final buy lock. Revalidate at
                # the last possible point before sending the purchase.
                buy_signal_current, buy_signal_reason, buy_signal_age_ms, buy_window_ms = signal_currentness()
                if not buy_signal_current:
                    pending_requests.pop(str(prediction_seq), None)
                    self.record_event(
                        "ENTRY_SKIPPED",
                        "Proposta descartada no bloqueio final: " + (
                            "um tick sucessor chegou antes do envio do buy."
                            if buy_signal_reason == "tick_superseded_before_proposal"
                            else "a janela de execução do tick expirou antes do envio do buy."
                        ),
                        seq=prediction_seq,
                        forecast_id=meta.get("forecastId"),
                        reason_code=(
                            "tick_superseded_at_buy_lock"
                            if buy_signal_reason == "tick_superseded_before_proposal"
                            else "tick_expired_at_buy_lock"
                            if buy_signal_reason == "tick_expired_before_proposal"
                            else buy_signal_reason
                        ),
                        proposal_id=str(proposal_id),
                        proposal_spot_time=proposal_spot_time,
                        signal_age_ms=round(buy_signal_age_ms, 2) if buy_signal_age_ms is not None else None,
                        execution_window_ms=buy_window_ms,
                        latest_deriv_epoch=self.last_deriv_epoch,
                        latest_receive_counter=self.latest_received_tick_counter,
                        expected_receive_counter=prediction.get("receiveCounter"),
                        timing=meta.get("timing"),
                        event_at=prediction_epoch,
                    )
                    await self.update(self.runtime_status())
                    return

                self._refresh_contract_idle_event()
                if (
                    self.active_contracts
                    or self.settling_contracts
                    or self.settlement_retry_contracts
                    or state.get("buyUncertain")
                ):
                    pending_requests.pop(str(prediction_seq), None)
                    self.record_event(
                        "ENTRY_SKIPPED",
                        "Proposta descartada no bloqueio final: outra posição ou uma confirmação financeira ainda está protegida.",
                        seq=prediction_seq,
                        forecast_id=meta.get("forecastId"),
                        reason_code="contract_or_buy_guard_at_buy_lock",
                        active_contracts=len(self.active_contracts),
                        settling_contracts=len(self.settling_contracts),
                        pending_buy_uncertain=bool(state.get("buyUncertain")),
                        timing=meta.get("timing"),
                        event_at=prediction_epoch,
                    )
                    await self.update(self.runtime_status())
                    return

                if self.desired_state != "RUNNING" or not bool(self.settings().get("enabled", True)):
                    pending_requests.pop(str(prediction_seq), None)
                    self.record_event(
                        "ENTRY_SKIPPED",
                        "Proposta descartada no bloqueio final: a execução foi pausada ou desativada antes do buy.",
                        seq=prediction_seq,
                        forecast_id=meta.get("forecastId"),
                        reason_code="automation_paused_at_buy_lock",
                        timing=meta.get("timing"),
                        event_at=prediction_epoch,
                    )
                    await self.update(self.runtime_status())
                    return

                remaining_buy_interval_ms = self._buy_interval_remaining_ms(state)
                if remaining_buy_interval_ms > 0:
                    pending_requests.pop(str(prediction_seq), None)
                    self.record_event(
                        "ENTRY_SKIPPED",
                        "Proposta descartada no último controle: o intervalo de 1.700 ms não terminou antes da validade deste tick.",
                        seq=prediction_seq,
                        forecast_id=meta.get("forecastId"),
                        reason_code="minimum_buy_interval_before_buy",
                        minimum_interval_ms=MIN_BUY_INTERVAL_MS,
                        remaining_interval_ms=round(remaining_buy_interval_ms, 2),
                        proposal_id=str(proposal_id),
                        event_at=prediction_epoch,
                    )
                    await self.update(self.runtime_status())
                    return
                buy_started_monotonic = time.perf_counter()
                meta["timing"]["proposal_response_to_buy_send_ms"] = round(
                    max(0.0, (buy_started_monotonic - proposal_response_monotonic) * 1000.0), 2
                )
                received_monotonic_value = finite_number(prediction.get("tickReceivedMonotonic"))
                if received_monotonic_value is not None:
                    meta["timing"]["tick_received_to_buy_send_ms"] = round(
                        max(0.0, (buy_started_monotonic - received_monotonic_value) * 1000.0), 2
                    )
                if prediction_ready_monotonic is not None:
                    meta["timing"]["prediction_ready_to_buy_send_ms"] = round(
                        max(0.0, (buy_started_monotonic - prediction_ready_monotonic) * 1000.0), 2
                    )
                buy_req_id = self._next_deriv_request_id()
                meta["buyReqId"] = buy_req_id
                state["lastBuyRequestAtMs"] = int(time.time() * 1000.0)
                self.last_buy_request_monotonic = buy_started_monotonic
                buy_sent = True
                purchased = await self.connection.request({
                    "buy": str(proposal_id),
                    "price": ask_price,
                    "passthrough": trade_correlation,
                    "req_id": buy_req_id,
                }, timeout=8.0)
                meta["buyResponseReqId"] = purchased.get("req_id") or buy_req_id
                meta["buyLatencyMs"] = round(
                    max(0.0, (time.perf_counter() - buy_started_monotonic) * 1000.0), 2
                )
                meta["timing"]["buy_request_ms"] = meta["buyLatencyMs"]
                response_buy = purchased.get("buy")
                if isinstance(response_buy, dict) and response_buy.get("contract_id"):
                    meta["contractId"] = str(response_buy["contract_id"])
        except DerivRequestError as exc:
            if phase == "proposal":
                proposal_failed_ms = max(0.0, (time.perf_counter() - proposal_started_monotonic) * 1000.0)
                meta["proposalLatencyMs"] = round(proposal_failed_ms, 2)
                meta["timing"]["proposal_request_ms"] = round(proposal_failed_ms, 2)
                meta["proposalResponseReqId"] = exc.req_id or meta.get("proposalReqId")
                meta["proposalResponseErrorCode"] = exc.code
            else:
                if buy_started_monotonic is not None:
                    buy_failed_ms = max(0.0, (time.perf_counter() - buy_started_monotonic) * 1000.0)
                    meta["buyLatencyMs"] = round(buy_failed_ms, 2)
                    meta["timing"]["buy_request_ms"] = round(buy_failed_ms, 2)
                meta["buyResponseReqId"] = exc.req_id or meta.get("buyReqId")
                meta["buyResponseErrorCode"] = exc.code
            pending_requests.pop(str(prediction_seq), None)
            state["buyUncertain"] = any(
                bool(item.get("uncertain"))
                for item in pending_requests.values() if isinstance(item, dict)
            )
            if phase == "proposal":
                self.record_event(
                    "PROPOSAL_REJECTED",
                    "A Deriv recusou a solicitação de cotação: " + exc.message,
                    seq=prediction_seq,
                    forecast_id=meta.get("forecastId"),
                    reason_code="deriv_proposal_rejected",
                    error_code=exc.code,
                    proposal_latency_ms=(
                        round((time.perf_counter() - proposal_started_monotonic) * 1000.0, 2)
                    ),
                    timing=meta.get("timing"),
                    event_at=prediction_epoch,
                )
            else:
                self.record_event(
                    "ENTRY_REJECTED",
                    "A Deriv recusou a compra: " + exc.message,
                    seq=prediction_seq,
                    forecast_id=meta.get("forecastId"),
                    reason_code="deriv_buy_rejected",
                    error_code=exc.code,
                    buy_latency_ms=(
                        round((time.perf_counter() - buy_started_monotonic) * 1000.0, 2)
                        if buy_started_monotonic is not None else None
                    ),
                    timing=meta.get("timing"),
                    event_at=prediction_epoch,
                )
            await self.update(
                self.runtime_status(),
                error="A Deriv recusou uma etapa da entrada.",
            )
            return
        except Exception as exc:
            if not buy_sent:
                proposal_failed_ms = max(0.0, (time.perf_counter() - proposal_started_monotonic) * 1000.0)
                meta["proposalLatencyMs"] = round(proposal_failed_ms, 2)
                meta["timing"]["proposal_request_ms"] = round(proposal_failed_ms, 2)
                if isinstance(exc, DerivRequestTimeout):
                    meta["proposalTimeoutReqId"] = exc.req_id
                # Falha/timeout da cotação não envia contrato: não classificar
                # como compra incerta nem pausar por uma ordem inexistente.
                pending_requests.pop(str(prediction_seq), None)
                state["buyUncertain"] = any(
                    bool(item.get("uncertain"))
                    for item in pending_requests.values() if isinstance(item, dict)
                )
                proposal_latency_ms = (time.perf_counter() - proposal_started_monotonic) * 1000.0
                proposal_event_type = "PROPOSAL_DELAYED" if isinstance(exc, TimeoutError) else "PROPOSAL_UNCONFIRMED"
                self.record_event(
                    proposal_event_type,
                    "A cotação não foi confirmada; nenhum buy foi enviado à Deriv.",
                    seq=prediction_seq,
                    forecast_id=meta.get("forecastId"),
                    reason_code="proposal_timeout" if isinstance(exc, TimeoutError) else "proposal_transport_error",
                    error=str(exc)[:180],
                    proposal_latency_ms=round(proposal_latency_ms, 2),
                    timing=meta.get("timing"),
                    event_at=prediction_epoch,
                )
                await self.update(self.runtime_status())
                return
            if isinstance(exc, DerivRequestTimeout):
                meta["buyTimeoutReqId"] = exc.req_id
            if buy_started_monotonic is not None:
                buy_failed_ms = max(0.0, (time.perf_counter() - buy_started_monotonic) * 1000.0)
                meta["buyLatencyMs"] = round(buy_failed_ms, 2)
                meta["timing"]["buy_request_ms"] = round(buy_failed_ms, 2)
            pending_meta = pending_requests.get(str(prediction_seq))
            if isinstance(pending_meta, dict):
                pending_meta["uncertain"] = True
            state["buyUncertain"] = True
            self.record_event(
                "ENTRY_UNCONFIRMED",
                "A confirmação da compra ficou incerta; nenhuma ordem será repetida automaticamente.",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                reason_code="buy_confirmation_timeout_or_transport",
                error=str(exc)[:180],
                buy_latency_ms=(
                    round((time.perf_counter() - buy_started_monotonic) * 1000.0, 2)
                    if buy_started_monotonic is not None else None
                ),
                timing=meta.get("timing"),
                event_at=prediction_epoch,
            )
            await self.update(
                "MANUAL_REVIEW",
                error="A confirmação de compra ficou incerta. Consulte a Statement da Deriv antes de retomar.",
                desired_state="PAUSED",
            )
            self.desired_state = "PAUSED"
            return
        except DerivRequestError as exc:
            pending_requests.pop(str(prediction_seq), None)
            state["buyUncertain"] = any(
                bool(item.get("uncertain"))
                for item in pending_requests.values() if isinstance(item, dict)
            )
            self.record_event(
                "ENTRY_REJECTED",
                "A Deriv recusou a compra: " + exc.message,
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                error_code=exc.code,
                timing=meta.get("timing"),
                event_at=prediction_epoch,
            )
            await self.update(
                self.runtime_status(),
                error="A Deriv recusou uma entrada.",
            )
            return
        except Exception as exc:
            pending_meta = pending_requests.get(str(prediction_seq))
            if isinstance(pending_meta, dict):
                pending_meta["uncertain"] = True
            state["buyUncertain"] = True
            self.record_event(
                "ENTRY_UNCONFIRMED",
                "A confirmação da compra ficou incerta; a automação foi pausada para impedir uma compra duplicada.",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                reason_code="buy_confirmation_uncertain",
                error=str(exc)[:180],
                buy_latency_ms=(
                    round((time.perf_counter() - buy_started_monotonic) * 1000.0, 2)
                    if buy_started_monotonic is not None else None
                ),
                timing=meta.get("timing"),
                event_at=prediction_epoch,
            )
            await self.update(
                "MANUAL_REVIEW",
                error="A confirmação de compra ficou incerta. Consulte a Statement da Deriv antes de retomar; não reenvie esta ordem.",
                desired_state="PAUSED",
            )
            self.desired_state = "PAUSED"
            return

        buy = purchased.get("buy")
        purchased_echo = purchased.get("echo_req", {}).get("passthrough") if isinstance(purchased.get("echo_req"), dict) else None
        if isinstance(purchased_echo, dict) and any(
            str(purchased_echo.get(key)) != str(value) for key, value in trade_correlation.items()
        ):
            pending_meta = pending_requests.get(str(prediction_seq))
            if isinstance(pending_meta, dict):
                pending_meta["uncertain"] = True
            state["buyUncertain"] = True
            self.record_event(
                "BUY_CORRELATION_UNCERTAIN",
                "A resposta buy trouxe passthrough diferente da previsão original; a compra ficará em reconciliação e não será atribuída a outro tick.",
                seq=prediction_seq,
                forecast_id=meta.get("ForecastId") or meta.get("forecastId"),
                reason_code="buy_passthrough_mismatch",
                expected=trade_correlation,
                received=purchased_echo,
                event_at=prediction_epoch,
            )
            await self.update(self.runtime_status(), error="Confirmação buy com correlação divergente; reconciliação necessária.")
            return
        meta["buyReqId"] = purchased.get("req_id")
        if not isinstance(buy, dict) or not buy.get("contract_id"):
            pending_meta = pending_requests.get(str(prediction_seq))
            if isinstance(pending_meta, dict):
                pending_meta["uncertain"] = True
            state["buyUncertain"] = True
            self.record_event(
                "ENTRY_UNCONFIRMED",
                "A Deriv respondeu sem confirmar o identificador do contrato; revisão manual obrigatória.",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                timing=meta.get("timing"),
                event_at=prediction_epoch,
            )
            await self.update(
                "MANUAL_REVIEW",
                error="Resposta de compra sem contract_id. Verifique a Statement da Deriv antes de retomar.",
                desired_state="PAUSED",
            )
            self.desired_state = "PAUSED"
            return

        contract_id = str(buy["contract_id"])
        meta["contractId"] = contract_id
        meta["buyResponseReqId"] = purchased.get("req_id") or meta.get("buyReqId")
        actual_stake = finite_number(buy.get("buy_price"))
        payout = finite_number(buy.get("payout"))
        purchase_epoch = finite_number(buy.get("purchase_time"))
        if purchase_epoch is not None and purchase_epoch <= 0:
            purchase_epoch = None
        contract_start_epoch = finite_number(buy.get("start_time"))
        # subscription.id retornado por buy não é usado para acompanhar o contrato.
        # O stream de posição será criado exclusivamente por proposal_open_contract.
        meta["subscriptionId"] = None
        meta["subscriptionSource"] = None
        meta["amount"] = actual_stake if actual_stake is not None else amount
        meta["askPrice"] = actual_stake if actual_stake is not None else amount
        meta["payout"] = payout
        meta["purchaseEpoch"] = purchase_epoch
        meta["purchaseTimeMissing"] = purchase_epoch is None
        meta["contractStartEpoch"] = contract_start_epoch
        pending_requests.pop(str(prediction_seq), None)
        state["buyUncertain"] = any(
            bool(item.get("uncertain"))
            for item in pending_requests.values() if isinstance(item, dict)
        )
        self.active_contracts[contract_id] = meta
        state["trades"] = int(state.get("trades", 0)) + 1
        state["lastStake"] = float(meta["amount"])
        self._sync_active_contract_state()
        purchase_time_missing = purchase_epoch is None
        purchase_time_pause_reason = (
            f"A Deriv confirmou o contrato {contract_id}, mas omitiu purchase_time. "
            "O contrato continuará em acompanhamento; novas entradas ficam pausadas até revisão."
            if purchase_time_missing else None
        )
        self.record_event(
            "TRADE_OPENED",
            (
                f"Entrada confirmada na Deriv: {contract_type} · contrato {contract_id}. "
                "purchase_time ausente; horário do evento ancorado ao tick de origem."
                if purchase_time_missing
                else f"Entrada confirmada na Deriv: {contract_type} · contrato {contract_id}."
            ),
            seq=prediction_seq,
            proposal_latency_ms=meta.get("proposalLatencyMs"),
            buy_latency_ms=(
                round((time.perf_counter() - buy_started_monotonic) * 1000.0, 2)
                if buy_started_monotonic is not None else None
            ),
            forecast_id=meta.get("forecastId"),
            contract_id=contract_id,
            direction=meta.get("direction"),
            stake=meta["amount"],
            payout=payout,
            votes_for=votes_for,
            prediction_epoch=prediction_epoch,
            purchase_epoch=purchase_epoch,
            timestamp_source=(
                "DERIV_PREDICTION_EPOCH" if purchase_time_missing
                else "DERIV_BUY_PURCHASE_TIME"
            ),
            proposal_spot_epoch=meta.get("proposalSpotEpoch"),
            contract_start_epoch=contract_start_epoch,
            deriv_tick_id=meta.get("derivTickId"),
            event_at=purchase_epoch if purchase_epoch is not None else prediction_epoch,
            timing=meta.get("timing"),
        )
        # contract_id confirms the purchase. A missing optional timestamp is an
        # audit warning, not an uncertain buy and must not permanently stop entries.
        await self.update(
            self.runtime_status(),
            error=purchase_time_pause_reason if purchase_time_missing else None,
        )

        try:
            # Sempre criar a assinatura correta, separada da resposta de buy.
            contract_subscribe_started_monotonic = time.perf_counter()
            proposal_open_contract_req_id = self._next_deriv_request_id()
            meta["proposalOpenContractReqId"] = proposal_open_contract_req_id
            subscription_response = await self.connection.request({
                "proposal_open_contract": 1,
                "contract_id": int(contract_id),
                "subscribe": 1,
                "req_id": proposal_open_contract_req_id,
            }, timeout=8.0)
            meta["proposalOpenContractResponseReqId"] = (
                subscription_response.get("req_id") or proposal_open_contract_req_id
            )
            meta["contractSubscribeLatencyMs"] = round(
                max(0.0, (time.perf_counter() - contract_subscribe_started_monotonic) * 1000.0), 2
            )
            meta["timing"]["contract_subscribe_request_ms"] = meta["contractSubscribeLatencyMs"]
        except Exception as exc:
            meta["contractSubscribeLatencyMs"] = round(
                max(0.0, (time.perf_counter() - contract_subscribe_started_monotonic) * 1000.0), 2
            )
            meta["timing"]["contract_subscribe_request_ms"] = meta["contractSubscribeLatencyMs"]
            if isinstance(exc, DerivRequestError):
                meta["proposalOpenContractResponseReqId"] = exc.req_id or meta.get("proposalOpenContractReqId")
                meta["proposalOpenContractErrorCode"] = exc.code
            elif isinstance(exc, DerivRequestTimeout):
                meta["proposalOpenContractTimeoutReqId"] = exc.req_id
            self.record_event(
                "CONTRACT_TRACKING_RETRY",
                "Compra confirmada; a assinatura própria de proposal_open_contract será recuperada.",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                contract_id=contract_id,
                error=str(exc)[:160],
                timing=meta.get("timing"),
                event_at=purchase_epoch if purchase_epoch is not None else prediction_epoch,
            )
            current_status = self.runtime_status()
            await self.update(
                current_status,
                error="Compra confirmada; recuperando assinatura de proposal_open_contract.",
                desired_state="PAUSED" if self.desired_state == "PAUSED" else None,
            )
            raise
        subscription = subscription_response.get("subscription")
        open_contract = subscription_response.get("proposal_open_contract")
        if isinstance(subscription, dict) and subscription.get("id"):
            meta["subscriptionId"] = str(subscription["id"])
            meta["subscriptionSource"] = "proposal_open_contract"
            meta["proposalOpenContractSubscriptionId"] = str(subscription["id"])
            if isinstance(open_contract, dict) and open_contract.get("id"):
                meta["proposalOpenContractDataId"] = str(open_contract["id"])
            self._sync_active_contract_state()
            self.record_event(
                "CONTRACT_STREAM_ATTACHED",
                f"Acompanhamento proposal_open_contract conectado ao contrato {contract_id}.",
                seq=prediction_seq,
                forecast_id=meta.get("forecastId"),
                contract_id=contract_id,
                proposal_open_contract_req_id=meta.get("proposalOpenContractReqId"),
                proposal_open_contract_response_req_id=meta.get("proposalOpenContractResponseReqId"),
                proposal_open_contract_subscription_id=meta.get("proposalOpenContractSubscriptionId"),
                proposal_open_contract_data_id=meta.get("proposalOpenContractDataId"),
                timing=meta.get("timing"),
                event_at=purchase_epoch if purchase_epoch is not None else prediction_epoch,
            )
            self._schedule_contract_watchdog(contract_id)
            current_status = self.runtime_status()
            await self.update(
                current_status,
                desired_state="PAUSED" if self.desired_state == "PAUSED" else None,
            )
        else:
            meta["subscriptionId"] = None
            meta["subscriptionSource"] = None
            self._schedule_contract_reconciliation(contract_id, immediate=True)
        open_contract = subscription_response.get("proposal_open_contract")
        if isinstance(open_contract, dict):
            await self.handle_contract(open_contract)

        buffered_contract = self.pending_contract_updates.pop(contract_id, None)
        if isinstance(buffered_contract, dict):
            self._schedule_contract_update(buffered_contract)
        log.info("Contrato DEMO %s aberto em %s.", contract_id, contract_type)

    async def _pause_on_server(self) -> None:
        self.desired_state = "PAUSED"
        await self.api_post("/api/runner/internal/update", {
            "runner_id": self.session["runner_id"],
            "worker_id": WORKER_ID,
            "status": "PAUSED",
            "desired_state": "PAUSED",
            "state": self.session["state"],
            "balance": self.balance,
            "currency": self.currency,
            "active_contract": self.active_contract,
        }, internal=True)

    async def handle_contract(self, contract: dict[str, Any]) -> None:
        contract_id = str(contract.get("contract_id") or "")
        meta = self.active_contracts.get(contract_id)
        if not contract_id or not isinstance(meta, dict):
            # Aceita somente a sessão singular antiga durante a migração.
            if contract_id != str(self.active_contract or ""):
                return
            legacy_meta = self.pending_meta or self.session.get("state", {}).get("activeContractMeta")
            if not isinstance(legacy_meta, dict):
                return
            meta = legacy_meta
            self.active_contracts[contract_id] = meta
        response_req_id = contract.get("_runner_response_req_id")
        if response_req_id is not None:
            meta["lastContractUpdateReqId"] = response_req_id
        response_subscription_id = contract.get("_runner_subscription_id")
        if response_subscription_id:
            meta["lastContractUpdateSubscriptionId"] = str(response_subscription_id)
        if contract.get("id"):
            meta["proposalOpenContractDataId"] = str(contract["id"])
        # Deriv can expose terminal state through status and explicit flags.
        status = str(contract.get("status") or "").strip().lower()
        # Financial progress still waits for a confirmed numeric P/L below.
        settled = deriv_contract_is_terminal(contract)
        if not settled:
            return
        state = self.session["state"]
        if contract_id in {str(item) for item in state.get("settledIds", [])}:
            # Recupera crash ocorrido depois de gravar o resultado e antes de
            # remover o contrato ativo do snapshot persistido; não reaplica P/L.
            self._stop_contract_watchdog(contract_id)
            subscription_id = meta.get("subscriptionId")
            if meta.get("subscriptionSource") == "proposal_open_contract" and subscription_id and self.connection:
                try:
                    await self.connection.request({"forget": str(subscription_id)}, timeout=3.0)
                except Exception as exc:
                    log.warning("Não foi possível liberar assinatura já liquidada %s: %s", contract_id, str(exc)[:120])
            self.active_contracts.pop(contract_id, None)
            self.pending_settlement_updates.pop(contract_id, None)
            self.settlement_retry_contracts.discard(contract_id)
            self.contract_recovery_attempts.pop(contract_id, None)
            self.contract_recovery_tasks.pop(contract_id, None)
            self._sync_active_contract_state()
            await self.update(self.runtime_status())
            return
        if contract_id in self.settling_contracts:
            return
        profit = finite_number(contract.get("profit"))
        if status == "sold" or finite_number(contract.get("is_sold")) == 1:
            # For an explicitly sold contract, the completed sale transaction
            # is more authoritative than a stale pre-sale bid shown in profit.
            buy_price = finite_number(contract.get("buy_price"))
            sell_price = finite_number(contract.get("sell_price"))
            if buy_price is not None and sell_price is not None:
                profit = sell_price - buy_price
        if profit is None:
            self._stop_contract_watchdog(contract_id)
            self.settlement_retry_contracts.add(contract_id)
            self._refresh_contract_idle_event()
            self.desired_state = "PAUSED"
            await self.update(
                "SETTLEMENT_REVIEW",
                error="Contrato encerrado sem P/L numérico confirmado; progressão pausada.",
                desired_state="PAUSED",
            )
            self._schedule_contract_reconciliation(contract_id)
            return
        direction = str(meta.get("direction") or ("EVEN" if meta.get("type") == "DIGITEVEN" else "ODD"))
        # Nunca substituir o horário efetivo de entrada por previsão/compra.
        # Se a Deriv não enviar entry_spot_time, registrar ausência para auditoria.
        entry_epoch = finite_number(contract.get("entry_spot_time"))
        # Para contratos por tick, date_expiry não é aplicável; prefira o epoch
        # real de saída e, em venda antecipada, o timestamp de venda.
        settled_epoch = (
            finite_number(contract.get("exit_spot_time"))
            or finite_number(contract.get("sell_time"))
        )
        payload = {
            "client_id": self.session["client_id"],
            "symbol": self.session["symbol"],
            "contract_id": contract_id,
            "forecast_id": meta.get("forecastId"),
            "direction": direction,
            "stake": float(meta.get("amount") or contract.get("buy_price") or 0.35),
            "profit": profit,
            "context_key": meta.get("contextKey"),
            "prediction_probability": meta.get("decisionProbability"),
            "ask_price": meta.get("askPrice"),
            "payout": meta.get("payout"),
            "votes_for": meta.get("votesFor"),
            "prediction_epoch": meta.get("predictionEpoch"),
            "purchase_epoch": meta.get("purchaseEpoch"),
            "proposal_spot_epoch": meta.get("proposalSpotEpoch"),
            "deriv_tick_id": meta.get("derivTickId"),
            "tick_source": "worker_live_subscription",
            "entry_epoch": entry_epoch,
            "settled_epoch": settled_epoch,
        }
        self.settling_contracts.add(contract_id)
        self._refresh_contract_idle_event()
        try:
            trade_result = None
            retry_delays = (0.25, 0.75, 1.5)
            for attempt in range(len(retry_delays) + 1):
                try:
                    # O endpoint é idempotente por client_id + símbolo + contract_id.
                    # Repetimos somente o mesmo resultado confirmado pela Deriv.
                    trade_result = await self.api_post("/api/neural/trade_result", payload)
                    break
                except Exception as error:
                    status_code = int(getattr(error, "status_code", 0) or 0)
                    retryable = (
                        isinstance(error, (httpx.TransportError, TimeoutError))
                        or status_code in {408, 425, 429, 500, 502, 503, 504}
                    )
                    if attempt >= len(retry_delays) or not retryable:
                        raise
                    await asyncio.sleep(retry_delays[attempt])
            if not isinstance(trade_result, dict):
                raise RunnerError("O servidor não confirmou a persistência do resultado.")
        except Exception:
            self.settling_contracts.discard(contract_id)
            self.settlement_retry_contracts.add(contract_id)
            self._refresh_contract_idle_event()
            raise
        operation_feedback = trade_result.get("operation_prequential", {})
        self.record_event(
            "TRADE_SETTLED",
            f"Contrato {contract_id} liquidado: {'VITÓRIA' if profit > 0.0000001 else 'DERROTA' if profit < -0.0000001 else 'EMPATE'} · P/L {profit:.2f}.",
            contract_id=contract_id,
            forecast_id=meta.get("forecastId"),
            timing=meta.get("timing"),
            direction=direction,
            stake=payload["stake"],
            symbol=self.session["symbol"],
            profit=profit,
            outcome="WIN" if profit > 0.0000001 else "LOSS" if profit < -0.0000001 else "BREAKEVEN",
            operation_prequential_status=operation_feedback.get("status") if isinstance(operation_feedback, dict) else None,
            operation_prequential_samples=operation_feedback.get("samples") if isinstance(operation_feedback, dict) else 0,
            entry_epoch=entry_epoch,
            settled_epoch=settled_epoch,
            event_at=settled_epoch,
        )
        settled_forecast_id = str(meta.get("forecastId") or "")
        if settled_forecast_id:
            self.execution_meta_by_forecast.pop(settled_forecast_id, None)
        state["settledIds"] = (list(state.get("settledIds", [])) + [contract_id])[-100:]
        self.settling_contracts.discard(contract_id)
        state["pl"] = float(state.get("pl", 0.0)) + profit
        if profit > 0.0000001:
            state["wins"] = int(state.get("wins", 0)) + 1
            state["lossStreak"] = 0
            state["martingaleStep"] = 0
        elif profit < -0.0000001:
            state["losses"] = int(state.get("losses", 0)) + 1
            state["lossStreak"] = int(state.get("lossStreak", 0)) + 1
            max_levels_value = self.settings().get("max_martingale_levels", 5)
            max_levels = None if max_levels_value is None else int(max_levels_value)
            if max_levels == 0:
                state["martingaleStep"] = 0
            else:
                state["martingaleStep"] = int(state.get("martingaleStep", 0)) + 1
        subscription_id = meta.get("subscriptionId")
        if meta.get("subscriptionSource") == "proposal_open_contract" and subscription_id and self.connection:
            try:
                await self.connection.request({"forget": str(subscription_id)}, timeout=3.0)
            except Exception as exc:
                log.warning("Não foi possível liberar a assinatura do contrato %s: %s", contract_id, str(exc)[:120])
        self.active_contracts.pop(contract_id, None)
        self.pending_settlement_updates.pop(contract_id, None)
        self._refresh_contract_idle_event()
        self._stop_contract_watchdog(contract_id)
        self.settlement_retry_contracts.discard(contract_id)
        self.contract_recovery_attempts.pop(contract_id, None)
        # Uma reconciliação pode estar aguardando esta própria tarefa de liquidação.
        # Retiramos a referência; ela termina naturalmente após observar que o
        # contrato saiu de active_contracts. Tarefas atrasadas também sairão ao
        # acordar, sem iniciar outra compra ou reconciliar um ID já encerrado.
        self.contract_recovery_tasks.pop(contract_id, None)
        self._sync_active_contract_state()
        state["lastSettlementAt"] = settled_epoch or time.time()
        max_loss = abs(float(self.settings().get("max_loss", 35.0)))
        if state["pl"] <= -max_loss:
            self.desired_state = "PAUSED"
            await self.update("PAUSED", error="Limite de perda da sessão atingido.", desired_state="PAUSED")
            return
        max_levels_value = self.settings().get("max_martingale_levels", 5)
        max_levels = None if max_levels_value is None else int(max_levels_value)
        if max_levels is not None and state["martingaleStep"] > max_levels:
            self.desired_state = "PAUSED"
            await self.update("PAUSED", error="Limite de níveis do martingale atingido.", desired_state="PAUSED")
            return
        if self.desired_state == "DISCONNECT" and not self.has_open_contracts():
            await self.update("STOPPED", desired_state="STOPPED")
            return
        await self.update(self.runtime_status())
        log.info("Contrato DEMO %s liquidado. P/L da sessão: %.2f.", contract_id, state["pl"])


async def main() -> None:
    base_url = os.getenv("RUNNER_API_URL", DEFAULT_API_URL).rstrip("/")
    encryption_key = os.getenv("RUNNER_ENCRYPTION_KEY", "").encode()
    internal_secret = os.getenv("RUNNER_INTERNAL_SECRET", "")
    if not encryption_key or not internal_secret:
        raise SystemExit("RUNNER_ENCRYPTION_KEY e RUNNER_INTERNAL_SECRET precisam estar configuradas.")
    try:
        Fernet(encryption_key)
    except Exception as exc:
        raise SystemExit("RUNNER_ENCRYPTION_KEY inválida; use a chave Base64 gerada pelo Render.") from exc

    stop_event = asyncio.Event()

    def request_stop(*_: Any) -> None:
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            asyncio.get_running_loop().add_signal_handler(sig, request_stop)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_args: stop_event.set())

    timeout = httpx.Timeout(25.0, connect=10.0)
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as api:
        while not stop_event.is_set():
            try:
                response = await api.post(
                    "/api/runner/internal/lease",
                    json={"worker_id": WORKER_ID, "runner_id": None},
                    headers={"X-Runner-Key": internal_secret},
                )
                if response.status_code == 204:
                    await asyncio.sleep(3.0)
                    continue
                response.raise_for_status()
                body = response.json()
                session = body.get("session") if isinstance(body, dict) else None
                if not isinstance(session, dict):
                    await asyncio.sleep(3.0)
                    continue
                runner = DemoRunner(api, encryption_key, internal_secret)
                runner.session = session
                runner.config = session.get("settings", {})
                runner.desired_state = str(session.get("desired_state", "PAUSED")).upper()
                runner.last_tick_at = float(session.get("last_tick_at") or 0.0)
                runner.session["state"] = runner.state_defaults()
                runner.active_contracts = dict(runner.session["state"].get("activeContracts", {}))
                runner._sync_active_contract_state()

                async def drain_on_shutdown() -> None:
                    await stop_event.wait()
                    runner.desired_state = "PAUSED"
                    try:
                        await runner.update(
                            "PAUSED",
                            error="Worker reiniciando; novas entradas pausadas durante o encerramento.",
                            desired_state="PAUSED",
                        )
                    except Exception as exc:
                        log.warning("Não foi possível registrar a pausa de encerramento: %s", str(exc)[:160])
                    # Contratos de um tick normalmente liquidam rapidamente. Damos
                    # uma janela curta para registrar o resultado antes de encerrar.
                    deadline = time.monotonic() + 20.0
                    while runner.has_open_contracts() and time.monotonic() < deadline:
                        await asyncio.sleep(0.25)
                    runner.shutdown_requested = True
                    if runner.connection:
                        await runner.connection.close()
                        runner.connection = None

                runner_task = asyncio.create_task(runner.connect_and_run())
                shutdown_task = asyncio.create_task(drain_on_shutdown())
                done, _pending = await asyncio.wait(
                    {runner_task, shutdown_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if shutdown_task in done:
                    try:
                        await asyncio.wait_for(runner_task, timeout=10.0)
                    except asyncio.TimeoutError:
                        runner_task.cancel()
                        await asyncio.gather(runner_task, return_exceptions=True)
                else:
                    shutdown_task.cancel()
                    await asyncio.gather(shutdown_task, return_exceptions=True)
                    await runner_task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("Falha no ciclo do worker: %s", str(exc)[:220])
                await asyncio.sleep(5.0)

    log.info("Worker encerrado de forma controlada.")


if __name__ == "__main__":
    asyncio.run(main())
