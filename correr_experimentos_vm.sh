#!/usr/bin/env bash
set -euo pipefail

: "${BUCKET:?Definí BUCKET (nombre real del bucket, sin gs://)}"
: "${PARQUET_REMOTO:?Definí PARQUET_REMOTO (archivo o prefijo gs://)}"
: "${INPUTS_REMOTO:?Definí INPUTS_REMOTO (prefijo gs:// con 202001.csv a 202008.csv)}"
TRIALS_BO="${TRIALS_BO:-60}"
[[ "$BUCKET" =~ ^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$ ]] || { echo "BUCKET inválido"; exit 2; }
[[ "$PARQUET_REMOTO" == gs://*/* && "$INPUTS_REMOTO" == gs://*/* ]] || { echo "Usá URIs gs:// para los datos"; exit 2; }
[[ "$TRIALS_BO" =~ ^[1-9][0-9]*$ ]] || { echo "TRIALS_BO debe ser un entero positivo"; exit 2; }
INPUTS_REMOTO="${INPUTS_REMOTO%/}"
CONTROL_020_DIR="${CONTROL_020_DIR:-}"
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$REPO"
[[ "$(git branch --show-current)" == experimento-senales ]] || { echo "Ejecutá desde la rama experimento-senales"; exit 2; }
REV="$(git rev-parse HEAD)"
WORK="$HOME/churn_work"
RESUMEN="$REPO/resumen_experimentos"
BO_LOCAL="$WORK/exp_bo_nivel1"
REMOTO="gs://$BUCKET/pipeline/exp-nivel1-2019"
if [[ -n "$CONTROL_020_DIR" && -d "$CONTROL_020_DIR" ]]; then
  CONTROL_020_DIR="$(cd "$CONTROL_020_DIR" && pwd -P)"
fi
python3 -c 'from pathlib import Path; from run_spot import require_local_disk; require_local_disk(Path.cwd()); require_local_disk(Path.home())'
mkdir -p "$RESUMEN" "$BO_LOCAL" "$WORK"
exec > >(tee -a "$RESUMEN/runner.log") 2>&1
exec 9>"$BO_LOCAL/runner.lock"
flock -n 9 || { echo "Ya hay un runner en esta VM"; exit 1; }
command -v gcloud >/dev/null
python3 -c 'import optuna' || { echo "Instalá Optuna en el entorno activo: pip install optuna"; exit 2; }

# Distingue un objeto inexistente de un fallo de acceso, red o autenticación.
generacion() {
  local salida
  if salida="$(gcloud storage objects describe "$1" --format='value(generation)' 2>&1)"; then
    [[ "$salida" =~ ^[0-9]+$ ]] || { echo "$salida" >&2; return 1; }
    printf '%s\n' "$salida"
  elif grep -qiE '(^|[^0-9])404([^0-9]|$)|not found: 404' <<<"$salida"; then
    echo 0
  else
    echo "$salida" >&2
    return 1
  fi
}

# El Parquet se sincroniza una sola vez al disco local para todas las variantes.
DATASET="$(python3 - "$PARQUET_REMOTO" "$BO_LOCAL" <<'PY'
from pathlib import Path
import sys
import subprocess
import run_spot

run_spot.CACHE = Path(sys.argv[2])


def gcloud_en_stderr(*args):
    subprocess.run(["gcloud", "storage", *args], check=True, stdout=sys.stderr)


run_spot.gcloud = gcloud_en_stderr
print(run_spot.stage_parquet(sys.argv[1]))
PY
)"
CONFIG_N1="$BO_LOCAL/bo_nivel1_best.json"

estado_confirmado() {
  local uri="$1" gen="$2"
  python3 - "$uri" "$gen" <<'PY'
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import run_spot

uri, gen = sys.argv[1:]
cache = run_spot.CACHE
cache.mkdir(exist_ok=True)
marker = cache / "checkpoint.json"
if not marker.exists() or json.loads(marker.read_text(encoding="utf-8")) != [uri, gen] or not all(
    (Path.cwd() / nombre).is_dir() for nombre in run_spot.DIRECTORIES
):
    marker.unlink(missing_ok=True)
    with TemporaryDirectory(dir=cache) as temporal:
        checkpoint = Path(temporal) / "checkpoint.zip"
        run_spot.gcloud("cp", f"{uri}#{gen}", str(checkpoint))
        run_spot.restore(checkpoint)
    marker.write_text(json.dumps([uri, gen]), encoding="utf-8")
PY
}

correr() {
  local nombre="$1" variante="$2" sampling="$3"
  local dir="$WORK/exp_$nombre" ck="$REMOTO/$nombre/checkpoint.zip" gen mes modo
  local -a spot=(python3 -u run_spot.py --checkpoint "$ck"
                 --experimento-senales "$variante" --sampling-experimento "$sampling")
  if [[ "$variante" == n1_bo ]]; then
    spot+=(--config-n1 "$CONFIG_N1")
  fi
  if [[ ! -d "$dir/.git" ]]; then
    git clone --no-hardlinks --no-checkout "$REPO" "$dir"
    git -C "$dir" checkout --detach "$REV"
  fi
  [[ "$(git -C "$dir" rev-parse HEAD)" == "$REV" ]] || {
    echo "Revisión distinta en $dir; retomá con el commit original"; return 1;
  }
  cd "$dir"
  gen="$(generacion "$ck")"
  if [[ "$gen" == 0 ]]; then
    [[ ! -f estado/bundle.json ]] || { echo "Hay una base local sin checkpoint en $dir"; return 1; }
    "${spot[@]}" --iniciar entrenar_base --dataset "$DATASET"
  else
    estado_confirmado "$ck" "$gen"
    if [[ ! -f estado/bundle.json ]]; then
      "${spot[@]}" entrenar_base --dataset "$DATASET"
    fi
  fi
  python3 - "$variante" "$sampling" "$CONFIG_N1" <<'PY'
import hashlib, json, sys
from pathlib import Path
from exp_senales import cargar_config_n1
variante, sampling, config = sys.argv[1:]
esperado = {"variante": variante, "frac_continua_m3": float(sampling), "semillas": [101, 202, 303]}
if variante == "n1_bo":
    params = cargar_config_n1(Path(config))
    esperado["config_n1_sha256"] = hashlib.sha256(
        json.dumps(params, sort_keys=True).encode("utf-8")
    ).hexdigest()
if json.loads(Path("estado/experimento_senales.json").read_text()) != esperado:
    raise SystemExit("El checkpoint no coincide con la variante, sampling o BO solicitados")
PY
  for mes in 202001 202002 202003 202004 202005 202006 202007 202008; do
    if python3 - "$mes" <<'PY'
import json, sys
from pathlib import Path
p = Path("estado/procesados.json")
sys.exit(0 if p.exists() and int(sys.argv[1]) in json.loads(p.read_text()) else 1)
PY
    then
      echo "Mes $mes ya confirmado para $nombre"
      continue
    fi
    modo=recalibrar
    if (( mes >= 202007 )); then modo=score; fi
    time "${spot[@]}" --input-remoto "$INPUTS_REMOTO/$mes.csv" procesar "$mes" --modo "$modo"
  done
  cd "$REPO"
}

comparar() {
  python3 "$REPO/exp_senales.py" comparar "$CONTROL" "$WORK/exp_$1" \
    --salida "$RESUMEN/$1.csv"
  gcloud storage cp "$RESUMEN/$1.csv" "$RESUMEN/${1}_cierre_2019.csv" "$REMOTO/resultados/"
}

if [[ -n "$CONTROL_020_DIR" && -d "$CONTROL_020_DIR" ]]; then
  CONTROL="$CONTROL_020_DIR"
  python3 - "$CONTROL" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
estado = p / "estado"
esperado = {"variante": "control", "frac_continua_m3": .20, "semillas": [101, 202, 303]}
if (not (estado / "experimento_senales.json").is_file()
    or json.loads((estado / "experimento_senales.json").read_text()) != esperado):
    raise SystemExit(f"Control incompatible: {p}")
for m in range(202001, 202007):
    if not (p / "output" / f"churn_{m}.csv").is_file():
        raise SystemExit(f"Falta ranking {m} en {p}")
for m in range(202002, 202009):
    if not (estado / "historia" / f"{m}.parquet").is_file():
        raise SystemExit(f"Falta foto {m} en {p}")
PY
else
  CONTROL="$WORK/exp_m3_control_020"
  correr m3_control_020 control 0.20
fi

for par in m3_sampling_040:0.40 m3_sampling_100:1.00; do
  nombre="${par%:*}"
  correr "$nombre" control "${par#*:}"
  comparar "$nombre"
done

DB="$BO_LOCAL/optuna_n1.db"
BO_CHECKPOINT="$REMOTO/bo/optuna_n1.db"
BO_GENERACION="$(generacion "$BO_CHECKPOINT")"
if [[ "$BO_GENERACION" != 0 ]]; then
  gcloud storage cp "$BO_CHECKPOINT#$BO_GENERACION" "$DB.part"
  mv -f "$DB.part" "$DB"
  rm -f -- "$DB-wal" "$DB-shm"
fi
BO_CHECKPOINT="$BO_CHECKPOINT" BO_GENERACION="$BO_GENERACION" \
  python3 -u bo_nivel1.py --dataset "$DATASET" --storage "sqlite:///$DB" \
  --trials "$TRIALS_BO" --salida "$CONFIG_N1"
cp "$CONFIG_N1" "$BO_LOCAL/bo_nivel1_trials.csv" "$RESUMEN/"
gcloud storage cp "$RESUMEN/bo_nivel1_best.json" "$RESUMEN/bo_nivel1_trials.csv" "$REMOTO/bo/"

for variante in n1_semillas n1_bo n1_6m_lags; do
  correr "$variante" "$variante" 0.20
  comparar "$variante"
done
echo "Resultados en $RESUMEN y $REMOTO/resultados/"
