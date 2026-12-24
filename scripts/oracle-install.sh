#!/usr/bin/env bash
set -Eeuo pipefail

REPO_URL="https://github.com/JoaoVitorpc2/albert-einstein-deriv.git"
APP_DIR="/opt/albert-einstein-deriv"
COMPOSE_FILE="deploy/oracle-compose.yml"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Execute como root: sudo bash oracle-install.sh" >&2
  exit 1
fi
if [[ ! -f /etc/os-release ]]; then
  echo "Sistema operacional não identificado." >&2
  exit 1
fi
# shellcheck disable=SC1091
source /etc/os-release
if [[ "${ID:-}" != "ubuntu" ]]; then
  echo "Este instalador foi preparado para Ubuntu Server." >&2
  exit 1
fi
if [[ -e "$APP_DIR" ]]; then
  echo "A pasta $APP_DIR já existe. Não vou sobrescrever segredos nem dados." >&2
  echo "Use scripts/oracle-update.sh para atualizar uma instalação existente." >&2
  exit 1
fi

echo "Instalação do Albert Einstein AI na Oracle Cloud."
echo "Não informe PAT da Deriv neste instalador."
PUBLIC_IP="$(curl -4 -fsS --max-time 10 https://api.ipify.org || true)"
[[ -n "$PUBLIC_IP" ]] && echo "IPv4 público detectado: $PUBLIC_IP"

read -r -p "Hostname DNS já apontado para este IP (ex.: meu-bot.duckdns.org): " DOMAIN
if [[ ! "$DOMAIN" =~ ^([A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$ ]]; then
  echo "Informe somente o hostname, sem https://, caminho ou porta." >&2
  exit 1
fi
if [[ -z "$PUBLIC_IP" ]] || ! getent ahostsv4 "$DOMAIN" | awk '{print $1}' | grep -Fxq "$PUBLIC_IP"; then
  echo "O DNS de $DOMAIN ainda não aponta para o IPv4 público $PUBLIC_IP." >&2
  echo "Configure o registro A e execute novamente." >&2
  exit 1
fi

read -r -s -p "Connection string DIRECT do Neon usada pelo Render: " NEON_SOURCE_URL
echo
if [[ ! "$NEON_SOURCE_URL" =~ ^postgres(ql)?:// ]] || [[ "$NEON_SOURCE_URL" == *"-pooler"* ]]; then
  echo "Use a URL Direct do Neon (postgres:// ou postgresql://), sem -pooler." >&2
  exit 1
fi
read -r -s -p "RUNNER_ENCRYPTION_KEY original do Render (chave Fernet): " RUNNER_ENCRYPTION_KEY
echo
if [[ -z "$RUNNER_ENCRYPTION_KEY" ]]; then
  echo "A chave Fernet original é necessária para manter legíveis os PATs já criptografados." >&2
  exit 1
fi
python3 - "$RUNNER_ENCRYPTION_KEY" <<'PY'
import base64
import sys
try:
    decoded = base64.urlsafe_b64decode(sys.argv[1].encode("ascii"))
except Exception as exc:
    raise SystemExit("RUNNER_ENCRYPTION_KEY não é Base64 URL-safe válida.") from exc
if len(decoded) != 32:
    raise SystemExit("A chave Fernet precisa decodificar para exatamente 32 bytes.")
PY

echo "Instalando Docker Engine e Docker Compose..."
apt-get update
apt-get install -y ca-certificates curl git gnupg
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
ARCH="$(dpkg --print-architecture)"
CODENAME="${UBUNTU_CODENAME:-$VERSION_CODENAME}"
echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $CODENAME stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
systemctl enable --now docker

echo "Baixando o repositório público do GitHub..."
git clone --depth 1 --branch main "$REPO_URL" "$APP_DIR"
cd "$APP_DIR"
mkdir -p backups
chmod 700 backups

POSTGRES_USER="einstein"
POSTGRES_DB="albert_einstein"
POSTGRES_PASSWORD="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
RUNNER_INTERNAL_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
LOCAL_DATABASE_URL="postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/${POSTGRES_DB}"

DOMAIN="$DOMAIN" POSTGRES_USER="$POSTGRES_USER" POSTGRES_DB="$POSTGRES_DB" POSTGRES_PASSWORD="$POSTGRES_PASSWORD" \
python3 - <<'PY'
import os
from pathlib import Path
root = Path("/opt/albert-einstein-deriv")
content = (
    f"DOMAIN={os.environ['DOMAIN']}\n"
    f"POSTGRES_USER={os.environ['POSTGRES_USER']}\n"
    f"POSTGRES_DB={os.environ['POSTGRES_DB']}\n"
    f"POSTGRES_PASSWORD={os.environ['POSTGRES_PASSWORD']}\n"
)
path = root / ".env"
path.write_text(content, encoding="utf-8")
path.chmod(0o600)
PY

DATABASE_URL="$LOCAL_DATABASE_URL" RUNNER_ENCRYPTION_KEY="$RUNNER_ENCRYPTION_KEY" \
RUNNER_INTERNAL_SECRET="$RUNNER_INTERNAL_SECRET" python3 - <<'PY'
import json
import os
from pathlib import Path
payload = {
    "DATABASE_URL": os.environ["DATABASE_URL"],
    "RUNNER_ENCRYPTION_KEY": os.environ["RUNNER_ENCRYPTION_KEY"],
    "RUNNER_INTERNAL_SECRET": os.environ["RUNNER_INTERNAL_SECRET"],
}
path = Path("/opt/albert-einstein-deriv/runtime-secrets.json")
path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
path.chmod(0o600)
PY

echo "Validando configuração Docker Compose..."
docker compose --env-file .env -f "$COMPOSE_FILE" config --quiet

echo "Criando backup completo do Neon..."
export NEON_SOURCE_URL
docker run --rm -e NEON_SOURCE_URL -v "$APP_DIR/backups:/backup" postgres:18-alpine \
  sh -euc 'pg_dump --no-owner --no-acl --format=custom "$NEON_SOURCE_URL" > /backup/neon-before-oracle.dump'
unset NEON_SOURCE_URL
if [[ ! -s "$APP_DIR/backups/neon-before-oracle.dump" ]]; then
  echo "Backup Neon vazio ou ausente; a origem não foi alterada." >&2
  exit 1
fi
chmod 600 "$APP_DIR/backups/neon-before-oracle.dump"
docker run --rm -v "$APP_DIR/backups:/backup:ro" postgres:18-alpine \
  pg_restore --list /backup/neon-before-oracle.dump >/dev/null

echo "Construindo imagens da aplicação..."
docker compose --env-file .env -f "$COMPOSE_FILE" build

echo "Iniciando PostgreSQL local..."
docker compose --env-file .env -f "$COMPOSE_FILE" up -d db
for attempt in $(seq 1 40); do
  if docker compose --env-file .env -f "$COMPOSE_FILE" exec -T db \
      pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB" >/dev/null 2>&1; then
    break
  fi
  if [[ "$attempt" -eq 40 ]]; then
    echo "PostgreSQL local não ficou pronto. Consulte os logs do serviço db." >&2
    exit 1
  fi
  sleep 3
done

echo "Restaurando Neon no PostgreSQL local..."
docker compose --env-file .env -f "$COMPOSE_FILE" exec -T db \
  pg_restore --no-owner --no-acl --exit-on-error --clean --if-exists \
  -U "$POSTGRES_USER" -d "$POSTGRES_DB" < "$APP_DIR/backups/neon-before-oracle.dump"

echo "Comparando tabelas e quantidades de linhas..."
export NEON_SOURCE_URL
docker compose --env-file .env -f "$COMPOSE_FILE" run --rm --no-deps \
  -e NEON_SOURCE_URL web python /app/deploy/verify_migration.py
unset NEON_SOURCE_URL

echo "Iniciando API, worker contínuo e HTTPS..."
docker compose --env-file .env -f "$COMPOSE_FILE" up -d
WEB_ID="$(docker compose --env-file .env -f "$COMPOSE_FILE" ps -q web)"
for attempt in $(seq 1 60); do
  HEALTH="$(docker inspect --format='{{if .State.Health}}{{.State.Health.Status}}{{else}}starting{{end}}' "$WEB_ID" 2>/dev/null || true)"
  [[ "$HEALTH" == "healthy" ]] && break
  if [[ "$attempt" -eq 60 ]]; then
    docker compose --env-file .env -f "$COMPOSE_FILE" logs --tail=100 web db worker caddy || true
    echo "A API não ficou saudável. O backup Neon continua preservado." >&2
    exit 1
  fi
  sleep 5
done

echo "Validando HTTPS..."
for attempt in $(seq 1 36); do
  if curl -fsS --max-time 8 "https://$DOMAIN/api/health" >/dev/null; then
    break
  fi
  if [[ "$attempt" -eq 36 ]]; then
    docker compose --env-file .env -f "$COMPOSE_FILE" logs --tail=80 caddy || true
    echo "API saudável, mas HTTPS ainda indisponível. Confira DNS e entradas TCP 80/443 na VCN." >&2
    exit 1
  fi
  sleep 5
done

echo
echo "Instalação concluída."
echo "Painel: https://$DOMAIN"
echo "Saúde:  https://$DOMAIN/api/health"
echo "Backup Neon: $APP_DIR/backups/neon-before-oracle.dump"
echo "Worker: $(docker compose --env-file .env -f "$COMPOSE_FILE" ps --status running -q worker | wc -l) container em execução."
echo "O worker começa pausado; autorize a automação manualmente no painel DEMO."
echo "Mantenha o backup e o projeto Neon até validar o novo ambiente."
