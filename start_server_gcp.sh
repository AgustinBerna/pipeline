#!/usr/bin/env bash
# Levanta la API FastAPI en GCP + un tunel HTTPS automatico con Cloudflare Tunnel
# (sin abrir puertos de firewall ni comprar dominio).
#
# Uso en tmux:
#   chmod +x start_server_gcp.sh
#   PROD_API_TOKEN=mi_clave ./start_server_gcp.sh
set -euo pipefail

cd "$(dirname "$0")"
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
elif [ -f "$HOME/churn_work/pipeline/.venv/bin/activate" ]; then
  source "$HOME/churn_work/pipeline/.venv/bin/activate"
fi

export PROD_HILOS="${PROD_HILOS:-12}"
PORT="${PORT:-8000}"

# 1. Instalar cloudflared localmente si no existe (binario estatico ~35MB, sin sudo)
if ! command -v cloudflared >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/cloudflared" ]; then
  echo "Descargando cloudflared..."
  mkdir -p "$HOME/.local/bin"
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o "$HOME/.local/bin/cloudflared"
  chmod +x "$HOME/.local/bin/cloudflared"
fi
CF_BIN="$(command -v cloudflared || echo "$HOME/.local/bin/cloudflared")"

# 2. Levantar FastAPI en background
echo "Levantando FastAPI en puerto $PORT (PROD_HILOS=$PROD_HILOS)..."
uvicorn api:app --host 127.0.0.1 --port "$PORT" > server_api.log 2>&1 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT
sleep 2

# 3. Abrir tunel HTTPS publico (imprime https://xxxx.trycloudflare.com -> pegar en Vercel o abrir directo)
echo "Abriendo tunel HTTPS... Copia la URL https://*.trycloudflare.com que aparece abajo:"
"$CF_BIN" tunnel --url "http://127.0.0.1:$PORT"
