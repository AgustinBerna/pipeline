#!/bin/zsh
cd -- "$(dirname -- "$0")" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  print 'Falta configurar Python. Consultá LEEME_PRIMERO.md.'
  read '?Presioná Enter para cerrar.'
  exit 1
fi
entorno_pipeline="${1:-${PIPELINE_ENTORNO:-entorno_clase}}"
if [[ ! -f "$entorno_pipeline/estado/bundle.json" ]]; then
  print "Falta preparar el entorno: $entorno_pipeline"
  print 'Consultá LEEME_PRIMERO.md: scripts/preparar_clase.py copia el checkpoint de junio.'
  read '?Presioná Enter para cerrar.'
  exit 1
fi
PROD_HILOS="${PROD_HILOS:-8}" .venv/bin/python scripts/interfaz.py --entorno "$entorno_pipeline" --puerto "${PIPELINE_PUERTO:-8780}" --abrir
