#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Runner GCP (Spot-safe) para Optuna BO (2019) + Confirmación 10 semillas E3A
# ==============================================================================
# Uso en la VM de GCP:
#   BUCKET=mi-bucket \
#   PARQUET_REMOTO=gs://mi-bucket/datos/competencia_02_2019.parquet \
#   INPUTS_REMOTO=gs://mi-bucket/datos/inputs_2020 \
#   TRIALS=50 \
#   ./correr_e3a_gcp.sh
# ==============================================================================

: "${BUCKET:?Definí BUCKET (nombre real del bucket, sin gs://)}"
: "${PARQUET_REMOTO:?Definí PARQUET_REMOTO (URI gs:// al parquet de 2019)}"
: "${INPUTS_REMOTO:?Definí INPUTS_REMOTO (prefijo gs:// con 202001.csv..202008.csv)}"

TRIALS="${TRIALS:-50}"
N_SEMILLAS="${N_SEMILLAS:-10}"
HILOS="${HILOS:-$(nproc)}"
MODE="${MODE:-all}"

INPUTS_REMOTO="${INPUTS_REMOTO%/}"
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$REPO"

WORK="${WORK:-$HOME/churn_work/e3a_gcp}"
DATA_DIR="$WORK/data"
INPUTS_LOCAL="$DATA_DIR/inputs_2020"
CACHE_FEAT="$WORK/feat_cache_e3a"
DB_LOCAL="$WORK/optuna_e3a.db"
OUT_DIR="$REPO/resultados/e3a_extratrees"
REMOTO="gs://$BUCKET/pipeline/e3a-extratrees"
BO_DB_REMOTO="$REMOTO/optuna_e3a.db"

mkdir -p "$DATA_DIR" "$INPUTS_LOCAL" "$OUT_DIR"
exec > >(tee -a "$OUT_DIR/runner_e3a_gcp.log") 2>&1

echo "=== E3A ExtraTrees GCP Runner | TRIALS=$TRIALS | SEMILLAS=$N_SEMILLAS | HILOS=$HILOS | MODE=$MODE ==="

# 1. Dependencias (instala optuna si no está en el venv/python actual)
PY="${PYTHON_BIN:-python3}"
if ! "$PY" -c "import optuna, pyarrow, lightgbm" >/dev/null 2>&1; then
  echo "Instalando dependencias faltantes (optuna/pyarrow/lightgbm)..."
  "$PY" -m pip install -q -r "$REPO/requirements.txt" optuna
fi

# 2. Stage dataset 2019 (archivo o carpeta Parquet) + CSVs 2020 a SSD local (idempotente)
PARQUET_LOCAL="$("$PY" - "$PARQUET_REMOTO" "$DATA_DIR" <<'PY'
from pathlib import Path
import sys, subprocess
import run_spot
run_spot.CACHE = Path(sys.argv[2])
run_spot.gcloud = lambda *args: subprocess.run(["gcloud", "storage", *args], check=True, stdout=sys.stderr)
print(run_spot.stage_parquet(sys.argv[1]))
PY
)"

if [[ ! -f "$INPUTS_LOCAL/202008.csv" ]]; then
  echo "Bajando CSVs 2020 desde $INPUTS_REMOTO -> $INPUTS_LOCAL"
  gcloud storage cp "$INPUTS_REMOTO/20200*.csv" "$INPUTS_LOCAL/"
fi

# 3. Restaurar checkpoint SQLite de Optuna desde GCS si existe (Spot resume)
generacion() {
  local salida
  if salida="$(gcloud storage objects describe "$1" --format='value(generation)' 2>&1)"; then
    printf '%s\n' "$salida"
  elif grep -qiE '(^|[^0-9])404([^0-9]|$)|not found: 404' <<<"$salida"; then
    echo 0
  else
    echo "$salida" >&2
    return 1
  fi
}

BO_GEN="$(generacion "$BO_DB_REMOTO")"
if [[ "$BO_GEN" != "0" ]]; then
  echo "Restaurando SQLite de Optuna desde $BO_DB_REMOTO (gen=$BO_GEN)..."
  gcloud storage cp "$BO_DB_REMOTO" "$DB_LOCAL"
fi

# Restaurar predicciones parciales de 10 semillas si existieran (Spot resume)
gcloud storage rsync -r "$REMOTO/resultados" "$OUT_DIR" >/dev/null 2>&1 || true

# 4. Ejecutar Optuna BO (2019) + Gate (201911-12) + Confirmación 10 semillas (201910-202006)
export BO_CHECKPOINT="$BO_DB_REMOTO"
export BO_GENERACION="$BO_GEN"
export PROD_HILOS="$HILOS"

"$PY" -u "$REPO/bo_e3a_extratrees.py" \
  --dataset "$PARQUET_LOCAL" \
  --inputs "$INPUTS_LOCAL" \
  --trials "$TRIALS" \
  --n-semillas "$N_SEMILLAS" \
  --hilos "$HILOS" \
  --storage "sqlite:///$DB_LOCAL" \
  --out-dir "$OUT_DIR" \
  --cache-dir "$CACHE_FEAT" \
  --mode "$MODE" \
  --sync-gs "$REMOTO/resultados"

echo "=== LISTO! Resultados en $OUT_DIR y $REMOTO/resultados/ ==="
