#!/usr/bin/env bash
set -Eeuo pipefail
APP_DIR="/opt/albert-einstein-deriv"
COMPOSE_FILE="deploy/oracle-compose.yml"
if [[ "$(id -u)" -ne 0 ]]; then
  echo "Execute como root: sudo bash scripts/oracle-update.sh" >&2
  exit 1
fi
if [[ ! -d "$APP_DIR/.git" || ! -f "$APP_DIR/.env" || ! -f "$APP_DIR/runtime-secrets.json" ]]; then
  echo "Instalação Oracle não encontrada ou segredos locais ausentes." >&2
  exit 1
fi
cd "$APP_DIR"
git fetch origin
git pull --ff-only origin main
docker compose --env-file .env -f "$COMPOSE_FILE" config --quiet
docker compose --env-file .env -f "$COMPOSE_FILE" build
docker compose --env-file .env -f "$COMPOSE_FILE" up -d
docker compose --env-file .env -f "$COMPOSE_FILE" ps
echo "Atualização concluída; volumes PostgreSQL, segredos e certificados foram preservados."
