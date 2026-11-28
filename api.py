"""
================================================================================
API.PY — Servidor FastAPI en GCP para conectar la Landing Page (Vercel o local)
================================================================================
Que hace:
  Envuelve `main.py` con una API HTTP limpia y CORS habilitado para Vercel:
    - GET  /                   -> sirve la landing page (`web/index.html`)
    - GET  /health             -> chequeo de vida, bundle cargado, hilos y estado
    - GET  /estado             -> historial acumulado, config actual, jobs recientes
    - GET  /config             -> devuelve parametros editables en vivo
    - POST /config             -> guarda ajustes rapidos en `estado/overrides.json`
    - POST /procesar           -> sube `<yyyymm>.csv` a `input/`, lanza `cmd_procesar`
                                  en background capturando logs y tracebacks en vivo
    - GET  /jobs/{job_id}      -> estado en tiempo real (progreso, logs, errores)
    - GET  /descargar/{mes}    -> descarga `output/churn_<mes>.csv`
    - GET  /descargar_reporte  -> descarga `output/reporte_acumulado.csv`

Como correrlo en GCP:
  uvicorn api:app --host 0.0.0.0 --port 8000
  (o directamente con `./start_server_gcp.sh`, que tambien levanta el tunel HTTPS)
================================================================================
"""
import gzip
import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

import config as cfg
import main as pipeline_main
from src import datos
from src.monitoreo import FR_GRID

app = FastAPI(title="Pipeline Productivo Churn · API GCP", version="2.0")

# CORS abierto para que la landing desplegada en Vercel pueda conectarse directo a GCP
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Almacen en memoria de jobs (permite ver logs y errores en tiempo real)
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
JOB_ACTIVO_LOCK = threading.Lock()


def _verificar_token(x_api_key: str | None):
    if cfg.API_TOKEN and x_api_key != cfg.API_TOKEN:
        raise HTTPException(status_code=401, detail="Token invalido (X-API-Key).")


def _leer_json(path: Path, defecto):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else defecto


def _extraer_mes(filename: str, mes_form: int | None) -> int:
    if mes_form is not None and 201901 <= mes_form <= 209912:
        return int(mes_form)
    m = re.search(r"(20\d{4})", filename or "")
    if m:
        return int(m.group(1))
    raise HTTPException(status_code=400, detail="No se pudo detectar el mes AAAAMM en el nombre del archivo (ej. 202007.csv).")


# ------------------------------------------------------------------------------
# Rutas de lectura / estado
# ------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    idx = cfg.WEB_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h1>API activa</h1><p>Falta web/index.html</p>")
    return HTMLResponse(idx.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    bundle_ok = (cfg.ESTADO_DIR / "bundle.json").exists()
    with JOBS_LOCK:
        corriendo = [j["id"] for j in JOBS.values() if j["estado"] == "running"]
    return dict(
        ok=True,
        bundle_cargado=bundle_ok,
        hilos=cfg.NUM_HILOS,
        meses_historia=datos.meses_en_historia(),
        jobs_corriendo=corriendo,
        requiere_token=bool(cfg.API_TOKEN),
    )


@app.get("/estado")
def estado(x_api_key: str | None = Header(default=None)):
    _verificar_token(x_api_key)
    cfg.aplicar_overrides()
    bundle = _leer_json(cfg.ESTADO_DIR / "bundle.json", None)
    historial = _leer_json(cfg.ESTADO_DIR / "historial.json", [])
    procesados = _leer_json(cfg.ESTADO_DIR / "procesados.json", [])
    excluidos = sorted(set(_leer_json(cfg.ESTADO_DIR / "meses_rotos.json", [])) | set(cfg.MESES_EXCLUIDOS_MANUAL))
    with JOBS_LOCK:
        jobs_recientes = sorted(JOBS.values(), key=lambda x: x["inicio_ts"], reverse=True)[:10]
    return dict(
        bundle_listo=bundle is not None,
        train_inicial=bundle.get("train_inicial") if bundle else None,
        config=cfg.obtener_config_editable(),
        procesados=procesados,
        excluidos=excluidos,
        fr_grid=[float(x) for x in FR_GRID],
        historial=historial,
        jobs=jobs_recientes,
    )


@app.get("/config")
def get_config(x_api_key: str | None = Header(default=None)):
    _verificar_token(x_api_key)
    return cfg.obtener_config_editable()


class ConfigUpdate(BaseModel):
    MODELO_OFICIAL: str | None = None
    N_SEMILLAS: int | None = None
    MAX_ROTAS_PARA_TRAIN: int | None = None
    MESES_EXCLUIDOS_MANUAL: list[int] | None = None
    FRAC_CORTE_DEFAULT: float | None = None
    EJECUTAR_MODELOS_EN_PARALELO: bool | None = None
    PESOS_ENSEMBLE: dict[str, float] | None = None


@app.post("/config")
def post_config(body: ConfigUpdate, x_api_key: str | None = Header(default=None)):
    _verificar_token(x_api_key)
    cambios = {k: v for k, v in body.model_dump().items() if v is not None}
    return cfg.guardar_overrides(cambios)


# ------------------------------------------------------------------------------
# Ejecucion mensual en background con logs y errores en tiempo real
# ------------------------------------------------------------------------------
def _ejecutar_job(job_id: str, mes: int, forzar: bool, solo_score: bool = False):
    with JOBS_LOCK:
        job = JOBS[job_id]

    def on_progress(msg: str, pct: int | None):
        ts = time.strftime("%H:%M:%S")
        with JOBS_LOCK:
            job["logs"].append(f"[{ts}] {msg}")
            if pct is not None:
                job["progreso_pct"] = int(pct)
            job["paso_actual"] = msg
            job["duracion_s"] = round(time.time() - job["inicio_ts"], 1)

    try:
        with JOB_ACTIVO_LOCK:
            res = pipeline_main.cmd_procesar(mes, forzar=forzar, solo_score=solo_score, on_progress=on_progress)
        with JOBS_LOCK:
            job["duracion_s"] = round(time.time() - job["inicio_ts"], 1)
            job["progreso_pct"] = 100
            if res is None:
                job["estado"] = "skipped"
                job["paso_actual"] = f"Mes {mes} ya habia sido procesado (activa 'Forzar' para reprocesar)."
            else:
                job["estado"] = "ok"
                job["resultado"] = res
                job["paso_actual"] = f"Mes {mes} completado en {job['duracion_s']}s"
    except Exception as exc:
        tb = traceback.format_exc()
        ts = time.strftime("%H:%M:%S")
        with JOBS_LOCK:
            job["duracion_s"] = round(time.time() - job["inicio_ts"], 1)
            job["estado"] = "error"
            job["error_tipo"] = type(exc).__name__
            job["error_mensaje"] = str(exc)
            job["traceback"] = tb
            job["paso_actual"] = f"ERROR ({type(exc).__name__}): {exc}"
            job["logs"].append(f"[{ts}] [ERROR] {type(exc).__name__}: {exc}")
            for line in tb.strip().splitlines()[-12:]:
                job["logs"].append(f"    {line}")


def _lanzar_job(mes_num: int, dest: Path, tam_mb: float, forzar: bool, solo_score: bool, nota: str) -> dict:
    job_id = f"{mes_num}_{uuid.uuid4().hex[:6]}"
    job = dict(
        id=job_id,
        mes=mes_num,
        archivo=dest.name,
        tam_mb=tam_mb,
        forzar=forzar,
        solo_score=solo_score,
        estado="running",
        progreso_pct=2,
        paso_actual=f"{nota}. Iniciando pipeline...",
        inicio_ts=time.time(),
        duracion_s=0.0,
        logs=[f"[{time.strftime('%H:%M:%S')}] {nota}"],
        error_tipo=None,
        error_mensaje=None,
        traceback=None,
        resultado=None,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
    t = threading.Thread(target=_ejecutar_job, args=(job_id, mes_num, forzar, solo_score), daemon=True)
    t.start()
    return dict(job_id=job_id, mes=mes_num, tam_mb=tam_mb)


@app.post("/procesar")
async def procesar(
    archivo: UploadFile = File(...),
    mes: int | None = Form(default=None),
    forzar: bool = Form(default=False),
    solo_score: bool = Form(default=False),
    x_api_key: str | None = Header(default=None),
):
    _verificar_token(x_api_key)
    fname = archivo.filename or ""
    mes_num = _extraer_mes(fname, mes)

    # Acepta tanto .csv como .csv.gz (el navegador comprime automaticamente >2MB para subir 5x mas rapido)
    cfg.INPUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = cfg.INPUT_DIR / f"{mes_num}.csv"
    if fname.lower().endswith(".gz"):
        tmp_gz = cfg.INPUT_DIR / f"{mes_num}.csv.gz.tmp"
        with open(tmp_gz, "wb") as f:
            shutil.copyfileobj(archivo.file, f)
        tam_gz = round(tmp_gz.stat().st_size / (1024 * 1024), 2)
        with gzip.open(tmp_gz, "rb") as f_in, open(dest, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        tmp_gz.unlink(missing_ok=True)
        tam_mb = round(dest.stat().st_size / (1024 * 1024), 2)
        nota = f"Subido {dest.name} ({tam_gz} MB gzip -> {tam_mb} MB CSV) a input/"
    else:
        with open(dest, "wb") as f:
            shutil.copyfileobj(archivo.file, f)
        tam_mb = round(dest.stat().st_size / (1024 * 1024), 2)
        nota = f"Subido {dest.name} ({tam_mb} MB) a input/"

    return _lanzar_job(mes_num, dest, tam_mb, forzar, solo_score, nota)


@app.post("/reprocesar/{mes}")
def reprocesar_existente(
    mes: int,
    forzar: bool = True,
    solo_score: bool = False,
    x_api_key: str | None = Header(default=None),
):
    """Re-ejecuta un mes cuyo archivo input/<mes>.csv YA esta en GCP (sin volver a subir 80 MB)."""
    _verificar_token(x_api_key)
    dest = cfg.INPUT_DIR / f"{int(mes)}.csv"
    if not dest.exists():
        raise HTTPException(status_code=404, detail=f"No existe {dest.name} en input/ de GCP.")
    tam_mb = round(dest.stat().st_size / (1024 * 1024), 2)
    return _lanzar_job(int(mes), dest, tam_mb, forzar, solo_score, f"Reutilizando {dest.name} ya existente en input/ ({tam_mb} MB)")


@app.get("/jobs/{job_id}")
def get_job(job_id: str, x_api_key: str | None = Header(default=None)):
    _verificar_token(x_api_key)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job no encontrado.")
        copia = dict(job)
        if copia["estado"] == "running":
            copia["duracion_s"] = round(time.time() - copia["inicio_ts"], 1)
    return copia


# ------------------------------------------------------------------------------
# Descargas de CSVs generados
# ------------------------------------------------------------------------------
@app.get("/descargar/{mes}")
def descargar_churn(mes: int, x_api_key: str | None = Header(default=None)):
    _verificar_token(x_api_key)
    p = cfg.OUTPUT_DIR / f"churn_{int(mes)}.csv"
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"No existe {p.name}")
    return FileResponse(p, media_type="text/csv", filename=p.name)


@app.get("/descargar_reporte")
def descargar_reporte(x_api_key: str | None = Header(default=None)):
    _verificar_token(x_api_key)
    p = cfg.OUTPUT_DIR / "reporte_acumulado.csv"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Todavia no se genero reporte_acumulado.csv")
    return FileResponse(p, media_type="text/csv", filename=p.name)
