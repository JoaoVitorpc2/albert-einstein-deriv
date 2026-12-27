#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

if ! command -v pkg >/dev/null 2>&1; then
  echo "Execute este instalador dentro do aplicativo Termux."
  exit 1
fi

echo "[1/4] Atualizando pacotes do Termux..."
pkg update -y

echo "[2/4] Instalando Python, criptografia e ferramentas de compilação..."
pkg install -y python python-cryptography rust binutils clang make

echo "[3/4] Criando ambiente Python..."
python -m venv --system-site-packages "$PROJECT_DIR/.venv"
PYTHON="$PROJECT_DIR/.venv/bin/python"

echo "[4/4] Instalando dependências compatíveis com Android..."
"$PYTHON" -m pip install --upgrade pip setuptools wheel

# Pydantic 2.13.5 é usado por compatibilidade com Python 3.14.
# A extensão pydantic-core é compilada localmente quando não há wheel Android.
ANDROID_API_LEVEL=24 "$PYTHON" -m pip install \
  --prefer-binary \
  --extra-index-url https://termux-user-repository.github.io/pypi/ \
  -r "$PROJECT_DIR/requirements-termux.txt"

DATA_DIR="$HOME/.local/share/albert-einstein-ai"
mkdir -p "$DATA_DIR"
export NEURAL_STATE_PATH="$DATA_DIR/neural_state.json"
export NEURAL_DB_PATH="$DATA_DIR/predictions.sqlite3"

echo "Verificando importações e inicialização da API..."
"$PYTHON" - <<'PY'
import cryptography
import fastapi
import httpx
import pydantic
import uvicorn
import main

if main.NEURAL.db_backend != "sqlite":
    raise SystemExit("O backend local SQLite não foi inicializado.")

print("FastAPI:", fastapi.__version__)
print("Uvicorn:", uvicorn.__version__)
print("HTTPX:", httpx.__version__)
print("Pydantic:", pydantic.__version__)
print("Cryptography: OK")
print("API:", main.app.title)
print("Banco local:", main.NEURAL.db_backend)
PY
echo
echo "Instalação concluída."
echo "Para iniciar: bash scripts/termux-start.sh"
