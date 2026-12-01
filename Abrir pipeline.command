#!/bin/zsh
cd -- "$(dirname -- "$0")" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  print 'Falta configurar Python. Consultá LEEME_PRIMERO.md.'
  read '?Presioná Enter para cerrar.'
  exit 1
fi
PROD_HILOS=4 .venv/bin/python scripts/interfaz.py --entorno "${1:-benchmark_completo}" --abrir
