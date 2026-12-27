#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -z "\${PREFIX:-}" || "$PREFIX" != "/data/data/com.termux/files/usr" ]]; then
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

# O índice comunitário pode fornecer wheels compiladas para Termux.
# Se não houver wheel compatível, Rust/Clang instalados acima permitem
# que o pip tente compilar pydantic-core localmente.
ANDROID_API_LEVEL=24 "$PYTHON" -m pip install \
  --prefer-binary \
  --extra-index-url https://termux-user-repository.github.io/pypi/ \
  -r "$PROJECT_DIR/requirements-termux.txt"

echo "Verificando importações..."
"$PYTHON" - <<'PY'
import cryptography
import fastapi
import httpx
import pydantic
import uvicorn

print("FastAPI:", fastapi.__version__)
print("Uvicorn:", uvicorn.__version__)
print("HTTPX:", httpx.__version__)
print("Pydantic:", pydantic.__version__)
print("Cryptography: OK")
PY

mkdir -p "$HOME/.local/share/albert-einstein-ai"
echo
echo "Instalação concluída."
echo "Para iniciar: bash scripts/termux-start.sh"
