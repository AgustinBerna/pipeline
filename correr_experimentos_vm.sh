#!/usr/bin/env bash
set -euo pipefail

: "${BUCKET:?Definí BUCKET (nombre real del bucket, sin gs://)}"
: "${PARQUET_REMOTO:?Definí PARQUET_REMOTO (archivo o prefijo gs://)}"
: "${INPUTS_REMOTO:?Definí INPUTS_REMOTO (prefijo gs:// con 202001.csv a 202008.csv)}"
[[ "$BUCKET" =~ ^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$ ]] || { echo "BUCKET inválido"; exit 2; }
[[ "$PARQUET_REMOTO" == gs://*/* && "$INPUTS_REMOTO" == gs://*/* ]] || { echo "Usá URIs gs:// para los datos"; exit 2; }
INPUTS_REMOTO="${INPUTS_REMOTO%/}"
CONTROL_020_DIR="${CONTROL_020_DIR:-}"
PROBAR_NULOS_ACTIVAS="${PROBAR_NULOS_ACTIVAS:-0}"
PROBAR_JUNIO_FFILL="${PROBAR_JUNIO_FFILL:-0}"
PROBAR_FFILL_ROTAS="${PROBAR_FFILL_ROTAS:-0}"
PROBAR_FFILL_ESTADO="${PROBAR_FFILL_ESTADO:-0}"
PROBAR_SIN_STACK="${PROBAR_SIN_STACK:-0}"
[[ "$PROBAR_SIN_STACK" =~ ^[01]$ ]] || { echo "PROBAR_SIN_STACK debe ser 0 o 1"; exit 2; }
[[ "$PROBAR_FFILL_ESTADO" =~ ^[01]$ ]] || { echo "PROBAR_FFILL_ESTADO debe ser 0 o 1"; exit 2; }
[[ "$PROBAR_FFILL_ROTAS" =~ ^[01]$ ]] || { echo "PROBAR_FFILL_ROTAS debe ser 0 o 1"; exit 2; }
[[ "$PROBAR_JUNIO_FFILL" =~ ^[01]$ ]] || { echo "PROBAR_JUNIO_FFILL debe ser 0 o 1"; exit 2; }
[[ "$PROBAR_NULOS_ACTIVAS" =~ ^[01]$ ]] || { echo "PROBAR_NULOS_ACTIVAS debe ser 0 o 1"; exit 2; }
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$REPO"
[[ "$(git branch --show-current)" == experimento-senales ]] || { echo "Ejecutá desde la rama experimento-senales"; exit 2; }
REV="$(git rev-parse HEAD)"
WORK="$HOME/churn_work"
RESUMEN="$REPO/resumen_experimentos"
CACHE_LOCAL="$WORK/exp_cache_nivel1"
REMOTO="gs://$BUCKET/pipeline/exp-nivel1-2019"
if [[ -n "$CONTROL_020_DIR" && -d "$CONTROL_020_DIR" ]]; then
  CONTROL_020_DIR="$(cd "$CONTROL_020_DIR" && pwd -P)"
fi
python3 -c 'from pathlib import Path; from run_spot import require_local_disk; require_local_disk(Path.cwd()); require_local_disk(Path.home())'
mkdir -p "$RESUMEN" "$CACHE_LOCAL" "$WORK"
exec > >(tee -a "$RESUMEN/runner.log") 2>&1
exec 9>"$CACHE_LOCAL/runner.lock"
flock -n 9 || { echo "Ya hay un runner en esta VM"; exit 1; }
command -v gcloud >/dev/null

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
DATASET="$(python3 - "$PARQUET_REMOTO" "$CACHE_LOCAL" <<'PY'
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
  local nombre="$1" variante="$2" sampling="$3" base_multiclase="${4:-}"
  local dir="$WORK/exp_$nombre" ck="$REMOTO/$nombre/checkpoint.zip" gen mes modo
  local -a spot=(python3 -u run_spot.py --checkpoint "$ck"
                 --experimento-senales "$variante" --sampling-experimento "$sampling")
  if [[ "$variante" == n1_multiclase ]]; then
    spot+=(--base-multiclase "$base_multiclase")
  fi
  if [[ ! -d "$dir/.git" ]]; then
    git clone --no-hardlinks --no-checkout "$REPO" "$dir"
    git -C "$dir" checkout --detach "$REV"
  elif [[ "$(git -C "$dir" rev-parse HEAD)" != "$REV" ]]; then
    git -C "$dir" fetch "$REPO" "$REV"
    git -C "$dir" merge-base --is-ancestor HEAD "$REV" || {
      echo "Revisiones incompatibles en $dir"; return 1;
    }
    git -C "$dir" diff --quiet HEAD -- || {
      echo "Hay cambios locales en $dir; revisalos antes de actualizar"; return 1;
    }
    git -C "$dir" checkout --detach "$REV"
  fi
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
  python3 - "$variante" "$sampling" "$base_multiclase" <<'PY'
import json, sys
from pathlib import Path
variante, sampling, base_multiclase = sys.argv[1:]
esperado = {"variante": variante, "frac_continua_m3": float(sampling), "semillas": [101, 202, 303]}
if variante == "n1_multiclase":
    esperado["base_multiclase"] = base_multiclase
if json.loads(Path("estado/experimento_senales.json").read_text()) != esperado:
    raise SystemExit("El checkpoint no coincide con la variante, sampling o base multiclase solicitados")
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
  local nombre="$1" referencia="$2" etiqueta="$3"
  python3 "$REPO/exp_senales.py" comparar "$referencia" "$WORK/exp_$nombre" \
    --salida "$RESUMEN/$etiqueta.csv"
  gcloud storage cp "$RESUMEN/$etiqueta.csv" "$RESUMEN/${etiqueta}_cierre_2019.csv" "$REMOTO/resultados/"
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

correr n1_semillas n1_semillas 0.20
comparar n1_semillas "$CONTROL" n1_semillas_vs_control_020

correr n1_6m_lags n1_6m_lags 0.20
comparar n1_6m_lags "$WORK/exp_n1_semillas" n1_6m_lags_vs_n1_semillas

correr m3_sampling_040 control 0.40
comparar m3_sampling_040 "$CONTROL" m3_sampling_040_vs_control_020

BASE_MULTICLASE="$(python3 - "$RESUMEN/n1_6m_lags_vs_n1_semillas.csv" "$RESUMEN/base_multiclase.json" <<'PY'
import csv
from decimal import Decimal
import json
from pathlib import Path
import sys

resultados, salida = map(Path, sys.argv[1:])
with resultados.open(newline="", encoding="utf-8") as f:
    filas = list(csv.DictReader(f))
if sorted(int(f["mes"]) for f in filas) != list(range(202001, 202007)):
    raise SystemExit("Se necesitan seis meses de comparación antes de elegir la base multiclase")
delta = sum(Decimal(r["delta_M"]) for r in filas)
ganadora = "n1_6m_lags" if delta > 0 else "n1_semillas"
salida.write_text(json.dumps({"base": ganadora, "delta_lags_vs_semillas_M": float(delta),
                              "criterio": "ganancia acumulada enero-junio al cupo de n1_semillas"},
                             indent=2) + "\n", encoding="utf-8")
print(ganadora)
PY
)"
echo "Base seleccionada para n1_multiclase: $BASE_MULTICLASE"
gcloud storage cp "$RESUMEN/base_multiclase.json" "$REMOTO/resultados/base_multiclase.json"
NOMBRE_MULTI="n1_multiclase_${BASE_MULTICLASE}"
correr "$NOMBRE_MULTI" n1_multiclase 0.20 "$BASE_MULTICLASE"
comparar "$NOMBRE_MULTI" "$WORK/exp_$BASE_MULTICLASE" "n1_multiclase_vs_$BASE_MULTICLASE"

if [[ "$PROBAR_NULOS_ACTIVAS" == 1 ]]; then
  correr m3_nulos_activas nulos_activas 0.20
  comparar m3_nulos_activas "$CONTROL" nulos_activas_vs_control_020
fi

if [[ "$PROBAR_JUNIO_FFILL" == 1 ]]; then
  correr m3_junio_ffill junio_ffill 0.20
  comparar m3_junio_ffill "$CONTROL" junio_ffill_vs_control_020
fi

if [[ "$PROBAR_FFILL_ROTAS" == 1 ]]; then
  correr m3_ffill_rotas_100 ffill_rotas_100 0.20
  comparar m3_ffill_rotas_100 "$CONTROL" ffill_rotas_100_vs_control_020
fi

if [[ "$PROBAR_FFILL_ESTADO" == 1 ]]; then
  correr m3_ffill_solo_estado ffill_solo_estado 0.20
  comparar m3_ffill_solo_estado "$CONTROL" ffill_solo_estado_vs_control_020
fi

if [[ "$PROBAR_SIN_STACK" == 1 ]]; then
  correr m3_sin_stack m3_sin_stack 0.20
  comparar m3_sin_stack "$CONTROL" m3_sin_stack_vs_control_020
fi

echo "Resultados en $RESUMEN y $REMOTO/resultados/"
