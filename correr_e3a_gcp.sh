#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Runner GCP (Zero-Config para VM DM en EyF: ~/datasets + ~/buckets/b1)
# Optuna BO (2019) + Gate (201911-12) + Confirmación 10 semillas (201910-202006)
# ==============================================================================
# Uso directo en la VM (sin definir BUCKET!):
#   ./correr_e3a_gcp.sh
#
# Opcionales:
#   TRIALS=50 N_SEMILLAS=10 HILOS=$(nproc) MODE=all ./correr_e3a_gcp.sh
#   DATASET=~/datasets/mi_archivo.parquet INPUTS_DIR=~/datasets/inputs ./correr_e3a_gcp.sh
# ==============================================================================

TRIALS_N1="${TRIALS_N1:-50}"
TRIALS="${TRIALS:-100}"
N_SEMILLAS="${N_SEMILLAS:-10}"
# Evita contención libgomp en VMs con hyperthreading: usa cores físicos - 1 (ej. 5 en VM de 12 vCPUs / 6 cores)
PHYS_CORES="$(lscpu 2>/dev/null | awk -F: '/Core\(s\) per socket/{c=$2} /Socket\(s\)/{s=$2} END{if(c*s>0) print c*s; else print 4}' | tr -d ' ')"
DEFAULT_HILOS="$(( PHYS_CORES > 2 ? PHYS_CORES - 1 : PHYS_CORES ))"
HILOS="${HILOS:-$DEFAULT_HILOS}"
MODE="${MODE:-all}"

export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$REPO"

DATASETS_DIR="${DATASETS_DIR:-$HOME/datasets}"
BUCKET_DIR="${BUCKET_DIR:-$HOME/buckets/b1/exp/e3a_extratrees}"
WORK="${WORK:-$HOME/e3a_work}"
CACHE_FEAT="$WORK/feat_cache_e3a"
DB_LOCAL="$WORK/optuna_e3a.db"
OUT_LOCAL="$WORK/resultados"

mkdir -p "$WORK" "$OUT_LOCAL" "$BUCKET_DIR"
exec > >(tee -a "$OUT_LOCAL/runner_e3a_gcp.log") 2>&1

echo "=== E3A ExtraTrees GCP Runner ==="
echo "  TRIALS=$TRIALS | SEMILLAS=$N_SEMILLAS | HILOS=$HILOS | MODE=$MODE"
echo "  DATASETS_DIR=$DATASETS_DIR"
echo "  BUCKET_DIR=$BUCKET_DIR"
echo "  WORK(SSD local)=$WORK"

# 1. Auto-detectar dataset de 2019 (o completo) dentro de ~/datasets
if [[ -z "${DATASET:-}" ]]; then
  for cand in \
    "$DATASETS_DIR/competencia_02_2019.parquet" \
    "$DATASETS_DIR/competencia_02.parquet" \
    "$DATASETS_DIR/competencia_02_crudo.csv.gz" \
    "$DATASETS_DIR/competencia_02.csv.gz" \
    "$DATASETS_DIR/competencia_02_2019.csv.gz" \
    "$DATASETS_DIR/competencia_02.csv"; do
    if [[ -e "$cand" ]]; then
      DATASET="$cand"
      break
    fi
  done
fi

if [[ -z "${DATASET:-}" ]]; then
  # Fallback: primer parquet o csv.gz que contenga 'competencia' o '2019' en ~/datasets
  DATASET="$(find "$DATASETS_DIR" -maxdepth 2 \( -name '*competencia*.parquet' -o -name '*2019*.parquet' -o -name '*competencia*.csv.gz' -o -name '*competencia*.csv' \) | sort | head -n 1 || true)"
fi

if [[ -z "${DATASET:-}" || ! -e "$DATASET" ]]; then
  echo "ERROR: No encontré el dataset en $DATASETS_DIR. Contenido disponible:"
  ls -la "$DATASETS_DIR" || true
  echo "Pasalo explícito con: DATASET=/ruta/al/archivo ./correr_e3a_gcp.sh"
  exit 2
fi
echo "  DATASET detectado: $DATASET"

# 2. Auto-detectar carpeta con CSVs mensuales 202001.csv..202008.csv (si existen aparte)
if [[ -z "${INPUTS_DIR:-}" ]]; then
  for cand_dir in "$DATASETS_DIR" "$DATASETS_DIR/inputs" "$DATASETS_DIR/inputs_2020" "$DATASETS_DIR/2020" "$REPO/input"; do
    if [[ -f "$cand_dir/202001.csv" || -f "$cand_dir/202001.csv.gz" ]]; then
      INPUTS_DIR="$cand_dir"
      break
    fi
  done
fi
echo "  INPUTS_DIR detectado: ${INPUTS_DIR:-'(ninguno aparte; se leerá 2020 desde DATASET si está incluido)'}"

# 3. Dependencias (instala optuna si falta)
PY="${PYTHON_BIN:-python3}"
if ! "$PY" -c "import optuna, pyarrow, lightgbm, sklearn, duckdb" >/dev/null 2>&1; then
  echo "Instalando dependencias faltantes (requirements.txt + optuna)..."
  "$PY" -m pip install -q -r "$REPO/requirements.txt" optuna
fi

# 4. Restaurar checkpoints desde ~/buckets/b1/exp/e3a_extratrees/ (Spot resume)
if [[ -f "$BUCKET_DIR/optuna_e3a.db" && ! -f "$DB_LOCAL" ]]; then
  echo "Restaurando SQLite de Optuna desde $BUCKET_DIR/optuna_e3a.db ..."
  cp -f "$BUCKET_DIR/optuna_e3a.db" "$DB_LOCAL"
fi
if [[ -d "$BUCKET_DIR/preds_semillas" ]]; then
  echo "Restaurando predicciones previas desde $BUCKET_DIR ..."
  cp -ru "$BUCKET_DIR/"* "$OUT_LOCAL/" 2>/dev/null || true
fi

# 5. Correr Optuna BO (2019) + Gate (201911-12) + Confirmación 10 semillas (201910-202006)
export PROD_HILOS="$HILOS"
EXTRA_ARGS=()
if [[ -n "${INPUTS_DIR:-}" ]]; then
  EXTRA_ARGS+=(--inputs "$INPUTS_DIR")
fi

"$PY" -u "$REPO/bo_e3a_extratrees.py" \
  --dataset "$DATASET" \
  "${EXTRA_ARGS[@]}" \
  --trials-n1 "$TRIALS_N1" \
  --trials "$TRIALS" \
  --n-semillas "$N_SEMILLAS" \
  --hilos "$HILOS" \
  --storage "sqlite:///$DB_LOCAL" \
  --out-dir "$OUT_LOCAL" \
  --cache-dir "$CACHE_FEAT" \
  --mode "$MODE" \
  --sync-gs "$BUCKET_DIR"

# 6. Copia final del log al bucket b1 y también a resultados/e3a_extratrees/ del repo (solo livianos)
cp -f "$OUT_LOCAL/runner_e3a_gcp.log" "$BUCKET_DIR/runner_e3a_gcp.log" 2>/dev/null || true
mkdir -p "$REPO/resultados/e3a_extratrees"
cp -f "$OUT_LOCAL"/*.csv "$OUT_LOCAL"/*.json "$OUT_LOCAL"/*.md "$REPO/resultados/e3a_extratrees/" 2>/dev/null || true

echo "=== COMPLETADO ==="
echo "  Bucket b1 : $BUCKET_DIR"
echo "  Repo local: $REPO/resultados/e3a_extratrees/"
