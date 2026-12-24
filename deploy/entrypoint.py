"""Load protected runtime secrets before starting the selected process."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from cryptography.fernet import Fernet

SECRET_KEYS = {"DATABASE_URL", "RUNNER_ENCRYPTION_KEY", "RUNNER_INTERNAL_SECRET"}

def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Comando do serviço não informado.")
    secret_path = Path(os.getenv("EINSTEIN_SECRETS_FILE", "/run/secrets/albert-einstein.json"))
    try:
        payload = json.loads(secret_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit("Arquivo de segredos indisponível ou inválido.") from exc
    if not isinstance(payload, dict) or set(payload) != SECRET_KEYS:
        raise SystemExit("O arquivo de segredos contém campos ausentes ou inesperados.")
    if not all(isinstance(payload[key], str) and payload[key] for key in SECRET_KEYS):
        raise SystemExit("Um ou mais segredos obrigatórios estão vazios.")
    database_url = payload["DATABASE_URL"]
    if database_url.startswith("postgres://"):
        database_url = "postgresql://" + database_url[len("postgres://"):]
    if not database_url.startswith("postgresql://"):
        raise SystemExit("DATABASE_URL deve apontar para PostgreSQL.")
    try:
        Fernet(payload["RUNNER_ENCRYPTION_KEY"].encode("ascii"))
    except Exception as exc:
        raise SystemExit("RUNNER_ENCRYPTION_KEY inválida; use a chave Fernet original.") from exc
    if len(payload["RUNNER_INTERNAL_SECRET"]) < 32:
        raise SystemExit("RUNNER_INTERNAL_SECRET precisa ter pelo menos 32 caracteres.")
    os.environ.update({
        "DATABASE_URL": database_url,
        "RUNNER_ENCRYPTION_KEY": payload["RUNNER_ENCRYPTION_KEY"],
        "RUNNER_INTERNAL_SECRET": payload["RUNNER_INTERNAL_SECRET"],
        "RUNNER_WORKER_ENABLED": "true",
    })
    os.execvp(sys.argv[1], sys.argv[1:])

if __name__ == "__main__":
    main()
