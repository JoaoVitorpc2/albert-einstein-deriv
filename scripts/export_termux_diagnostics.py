#!/usr/bin/env python3
"""Exporta um diagnóstico sanitizado do Termux e, opcionalmente, envia a um repo privado."""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_REPORT = (
    Path.home()
    / ".local"
    / "share"
    / "albert-einstein-ai"
    / "diagnostics"
    / "latest.json"
)
GITHUB_API = "https://api.github.com"


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    body = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if payload is not None
        else None
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            decoded = json.loads(raw.decode("utf-8")) if raw else {}
            return int(response.status), decoded if isinstance(decoded, dict) else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            detail = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = {}
        message = detail.get("message") if isinstance(detail, dict) else None
        raise RuntimeError(
            f"HTTP {exc.code} ao acessar {urllib.parse.urlsplit(url).netloc}: "
            f"{str(message or exc.reason)[:180]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Falha de conexão com {urllib.parse.urlsplit(url).netloc}: {exc.reason}"
        ) from exc
    except (TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Resposta inválida ou tempo esgotado: {exc}") from exc


def _validate_local_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Por segurança, a URL deve ser HTTP local, por exemplo http://127.0.0.1:8000."
        )
    return value.rstrip("/") + "/api/local-diagnostics"


def _save_report(path: Path, report: dict[str, Any]) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    temporary.write_text(encoded, encoding="utf-8")
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        pass
    temporary.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "albert-einstein-termux-diagnostics",
        "Content-Type": "application/json; charset=utf-8",
    }


def _upload_to_private_repo(repo: str, report_path: Path, token: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Repositório inválido. Use o formato proprietário/repositorio.")
    if not token.strip():
        raise ValueError("Token do GitHub vazio.")

    headers = _github_headers(token.strip())
    encoded_repo = urllib.parse.quote(repo, safe="/")
    status, metadata = _request(
        f"{GITHUB_API}/repos/{encoded_repo}",
        headers=headers,
    )
    if status != 200 or metadata.get("private") is not True:
        raise RuntimeError(
            "Envio bloqueado: o destino precisa existir e estar marcado como repositório privado."
        )

    remote_path = "diagnostics/latest.json"
    content_url = (
        f"{GITHUB_API}/repos/{encoded_repo}/contents/"
        + urllib.parse.quote(remote_path, safe="/")
    )
    existing_sha = None
    try:
        _, existing = _request(content_url, headers=headers)
        existing_sha = existing.get("sha")
    except RuntimeError as exc:
        # 404 significa primeiro envio; outros erros não devem ser ignorados.
        if "HTTP 404" not in str(exc):
            raise

    file_bytes = report_path.read_bytes()
    payload: dict[str, Any] = {
        "message": "Atualiza diagnóstico local do Termux",
        "content": base64.b64encode(file_bytes).decode("ascii"),
    }
    if isinstance(existing_sha, str) and existing_sha:
        payload["sha"] = existing_sha

    _, saved = _request(
        content_url,
        method="PUT",
        headers=headers,
        payload=payload,
        timeout=30.0,
    )
    commit = saved.get("commit") if isinstance(saved.get("commit"), dict) else {}
    return str(commit.get("html_url") or f"https://github.com/{repo}/blob/HEAD/{remote_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Coleta diagnóstico local e pode sincronizar para um repositório GitHub privado."
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="URL local do painel Termux.")
    parser.add_argument("--output", default=str(DEFAULT_REPORT), help="Caminho do JSON sanitizado.")
    parser.add_argument(
        "--upload",
        metavar="OWNER/REPO",
        help="Envia diagnostics/latest.json para um repositório GitHub que precisa ser privado.",
    )
    args = parser.parse_args()

    try:
        diagnostics_url = _validate_local_url(args.url)
        _, report = _request(
            diagnostics_url,
            headers={"Accept": "application/json", "Cache-Control": "no-cache"},
        )
        if report.get("mode") != "demo-only" or report.get("source") != "termux-local-api":
            raise RuntimeError("A API respondeu, mas não retornou um relatório Termux DEMO reconhecido.")

        output = Path(args.output)
        _save_report(output, report)
        print(f"Relatório salvo localmente: {output}")
        print(f"Sessão neural disponível: {'sim' if report.get('available') else 'não'}")
        if report.get("available"):
            session = report.get("session") if isinstance(report.get("session"), dict) else {}
            ensemble = report.get("ensemble") if isinstance(report.get("ensemble"), dict) else {}
            progress = report.get("progress") if isinstance(report.get("progress"), dict) else {}
            selection = report.get("session_selection") if isinstance(report.get("session_selection"), dict) else {}
            print(
                "Ativo: "
                + str(report.get("symbol"))
                + " | sequência ao vivo: "
                + str(session.get("last_seq", "—"))
                + " | histórico: "
                + str(session.get("history_size", "—"))
                + " ticks"
                + " | amostras prequential: "
                + str(session.get("forecast_count", "—"))
            )
            print(
                "Estado do fluxo: "
                + str(progress.get("state", "UNKNOWN"))
                + " | sessões analisadas: "
                + str(selection.get("candidate_sessions", "—"))
                + " | sessões com ticks ao vivo: "
                + str(selection.get("sessions_with_live_ticks", "—"))
            )
            if progress.get("message"):
                print(str(progress["message"]))
            print(
                "Decisão: "
                + str(ensemble.get("decision", "WAIT"))
                + " | votos PAR/ÍMPAR/NEUTRO: "
                + f"{ensemble.get('votes_even', 0)}/{ensemble.get('votes_odd', 0)}/{ensemble.get('votes_neutral', 0)}"
            )
            if progress.get("state") != "LIVE_TICK_PROCESSED":
                print(
                    "ATENÇÃO: ainda não há tick ao vivo processado nesta sessão. "
                    "Confira no Chrome a conexão DEMO e a assinatura de ticks; "
                    "não é necessário ativar a automação para este teste."
                )

        if args.upload:
            token = getpass.getpass(
                "Token fine-grained do GitHub (entrada oculta; não será salvo): "
            )
            destination = _upload_to_private_repo(args.upload, output, token)
            print(f"Relatório enviado ao repositório privado: {destination}")
            print("O token não foi gravado no relatório nem em arquivo pelo sincronizador.")
        else:
            print("Nenhum dado foi enviado à internet. Use --upload OWNER/REPO somente após criar o repo privado.")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
