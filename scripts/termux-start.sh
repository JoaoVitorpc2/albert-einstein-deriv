#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$HOME/.local/share/albert-einstein-ai"
PORT=8000
if [ "$#" -ge 1 ]; then
  PORT="$1"
fi

if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "Ambiente não instalado. Execute primeiro: bash scripts/termux-install.sh"
  exit 1
fi

mkdir -p "$DATA_DIR"
cd "$PROJECT_DIR"

# Mantém estado neural e histórico fora do clone Git, em armazenamento privado
# persistente do Termux (não em /tmp nem em /var/data).
export NEURAL_STATE_PATH="$DATA_DIR/neural_state.json"
export NEURAL_DB_PATH="$DATA_DIR/predictions.sqlite3"
export PYTHONUNBUFFERED=1

echo "Albert Einstein AI iniciado em modo local."
echo "Abra no navegador deste mesmo celular: http://127.0.0.1:$PORT"
echo "A conexão DEMO é feita pelo navegador. Mantenha esta sessão ativa."
echo "Para encerrar, volte aqui e pressione CTRL+C."

exec "$PROJECT_DIR/.venv/bin/python" -m uvicorn main:app \
  --host 127.0.0.1 \
  --port "$PORT" \
  --log-level info
