#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
SCRIPT="$PROJECT_DIR/scripts/export_termux_diagnostics.py"

if [[ ! -x "$PYTHON" ]]; then
  echo "Ambiente Python não encontrado. Execute: bash scripts/termux-install.sh"
  exit 1
fi

if [[ ! -f "$SCRIPT" ]]; then
  echo "Exportador não encontrado. Atualize o repositório para a versão que inclui o diagnóstico local."
  exit 1
fi

exec "$PYTHON" "$SCRIPT" "$@"
