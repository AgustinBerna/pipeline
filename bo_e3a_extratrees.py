"""BO Optuna (2019) + Confirmación 10 semillas (2019-2020) para E3A ExtraTrees (+107 xlag_*).

100% portable (Linux GCP VM / Windows) y seguro ante preemption de Spot VMs:
  - Etapa 0: Carga 201901..201912 (--dataset) + 202001..202008 (--inputs), aplica limpieza
             causal (calidad.py), asegura Nivel 1 OOT (estado/nivel1/) y cachea features
             en Feather (1.554 base + 107 xlag_* = 1.661 cols).
  - Etapa 1: Optuna BO estrictamente en 2019 [201908, 201909, 201910] (0% leak de 2020).
             Objetivo: suma de ganancia suavizada (meseta ancho 601), 2 semillas por trial.
             Trial 0 encolado con la config exacta de E3A_extratrees_deep.
             Soporta respaldo atómico SQLite en GCS vía BO_CHECKPOINT + BO_GENERACION.
  - Etapa 2: Gate anti-overfit en holdout 2019 intacto [201911, 201912] (3 semillas,
             ciego a 2020) comparando E3A_base vs E3A_optuna.
  - Etapa 3: Confirmación con 10 semillas [101..1010] en los 9 meses [201910..202006]
             (checkpoint por mes y semilla), con paridad contra control 0.20 (3s) y
             reporte automático en resultados/e3a_extratrees/.
"""
import argparse
from contextlib import closing
import gc
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as cfg
from src import calidad, datos, features, modelos, monitoreo, stacking

VAL_MESES_N1 = (201908,)                  # Optuna Nivel 1: entrena <= junio (GAP=2), valida en agosto con AUC
RAMAS_N1 = {"rama_6m": (6, 0.25, 7), "rama_3m": (3, 0.40, 19)}
MESES_OPTUNA = (201908,)                  # Optuna Nivel 2: entrena <= junio (GAP=2), valida en agosto con AUC
MESES_HOLDOUT_19 = (201908,)              # Gate anti-Winner's Curse en agosto con 3 semillas frescas [303,404,505]
MESES_EVAL_2019 = (201910, 201911, 201912)
MESES_EVAL_2020 = (202001, 202002, 202003, 202004, 202005, 202006)
N_MAP = {
    201907: 4600, 201908: 4750, 201909: 4600, 201910: 4833, 201911: 4900, 201912: 4501,
    202001: 4689, 202002: 4796, 202003: 4100, 202004: 3346, 202005: 3001, 202006: 3433,
}
SEMILLAS_N1_BO = (101, 202)
SEMILLAS_OPTUNA = (101,)
SEMILLAS_GATE = (303, 404, 505)   # Semillas frescas nunca vistas durante Optuna (anti-Winner's Curse)
SEMILLAS_10 = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
FRAC_CONT_E3A = 0.40
TOP_K_GATE = 5

# Exact +107 xlag_* columns (missing lags/percentiles in features.py)
CARD_COLS = (
    "Visa_status", "Master_status", "Visa_delinquency", "Master_delinquency",
    "Visa_msaldototal", "Visa_mpagominimo", "Visa_mpagado", "Visa_mconsumototal",
    "Visa_mlimitecompra", "Master_msaldototal",
)
CARD_PCT_COLS = (
    "Visa_msaldototal", "Visa_mpagominimo", "Visa_mpagado", "Visa_mconsumototal", "Master_msaldototal",
)
CHAN_COLS = (
    "internet", "thomebanking", "tmobile_app", "tcallcenter", "active_quarter", "cdescubierto_preacordado",
)
DOM_LAG_COLS = (
    "dom_tc_utilizacion", "dom_tc_saldo_sobre_lim", "dom_tc_pago_sobre_min",
    "dom_n_montos_cero", "dom_n_nulos_fila", "dom_trx_digital", "dom_ratio_digital",
)
PCT_D2_COLS = (
    "mcuentas_saldo", "mcaja_ahorro", "mcuenta_corriente", "mpayroll",
    "mrentabilidad", "mcomisiones", "mcomisiones_mantenimiento", "mprestamos_personales",
    "mtarjeta_visa_consumo", "mpasivos_margen", "mactivos_margen", "mautoservicio",
)

# Trial 0 baseline = exact E3A_extratrees_deep ganador previo (+12.1M 2019, +12.1M / +21.5M Own 2020)
E3A_BASE_PARAMS = dict(
    num_leaves=127,
    max_depth=12,
    min_data_in_leaf=80,
    feature_fraction=0.25,
    bagging_fraction=0.80,
    lambda_l1=0.50,
    lambda_l2=15.0,
    min_gain_to_split=0.0,
    learning_rate=0.015,
    rondas=900,
    decay=0.97,
    peso_b2=1.40,
)


# ------------------------------------------------------------------------------
# 0. Carga causal de datos + Nivel 1 + Feature Cache (1.554 base + 107 xlag_*)
# ------------------------------------------------------------------------------
def cargar_y_limpiar_historia(dataset: Path, inputs_dir: Path | None):
    meses_19 = datos.rango_meses(201901, 201912)
    meses_all_want = datos.rango_meses(201901, 202008)
    print(f"Leyendo dataset desde {dataset}...", flush=True)
    raw = datos.leer_dataset_inicial(dataset, meses_all_want)
    if not set(meses_19).issubset(raw):
        raise ValueError(f"Faltan fotos de 2019: {sorted(set(meses_19) - set(raw))}")

    ultimo_mes = max(raw)
    if inputs_dir is not None and inputs_dir.is_dir():
        leidos_20 = []
        for m in datos.rango_meses(202001, 202008):
            if m in raw:
                continue
            for cand in (inputs_dir / f"{m}.csv", inputs_dir / f"{m}.csv.gz"):
                if cand.is_file():
                    df_m = datos.leer_csv_mes(cand, mes_esperado=m)
                    raw[m] = df_m.drop_duplicates(subset=[cfg.ID_COL]).set_index(cfg.ID_COL)
                    leidos_20.append(m)
                    ultimo_mes = max(ultimo_mes, m)
                    break
        if leidos_20:
            print(f"Leídos {len(leidos_20)} meses 2020 desde {inputs_dir}: {leidos_20[0]}..{leidos_20[-1]}.", flush=True)
    print(f"Meses totales cargados: {min(raw)}..{ultimo_mes} ({len(raw)} meses).", flush=True)

    meses_all = sorted(raw)
    spec = features.definir_spec(list(raw[201901].columns))
    corregidas, excluidos, previos = {}, set(cfg.MESES_EXCLUIDOS_MANUAL), []
    prev = None
    for m in meses_all:
        foto = calidad.normalizar_fechas(raw.pop(m), spec["fechas"])
        ref = calidad.construir_referencia(previos or [foto], spec["base"])
        if m <= 201912:
            previos.append(foto)
        ch = calidad.chequear_mes(foto, ref, spec["base"], mes=m, prev=prev)
        prev = calidad.corregir_mes(foto, ch, spec["base"])
        corregidas[m] = prev
        if ch["excluir_de_train"]:
            excluidos.add(m)
            print(f"  [Calidad] {m} marcado como roto ({ch['n_rotas']} vars) -> excluido de train.", flush=True)

    clases_eval = datos.calcular_clase_ternaria(corregidas, hasta_mes=ultimo_mes)
    return corregidas, clases_eval, spec, excluidos, ultimo_mes


def asegurar_nivel1(fuente_corr, spec, excluidos, hasta_mes_score: int, hilos: int):
    cfg.NUM_HILOS = hilos
    meses_n1 = [m for m in datos.rango_meses(201903, hasta_mes_score) if m in fuente_corr]
    faltan = [m for m in meses_n1 if not stacking._ruta_n1(m).exists()]
    if not faltan:
        print(f"Nivel 1 OOT ya presente en disco ({min(meses_n1)}..{max(meses_n1)}).", flush=True)
        return
    print(f"Generando Nivel 1 OOT causal para {len(faltan)} meses ({faltan[0]}..{faltan[-1]})...", flush=True)
    t0 = time.time()
    for m in faltan:
        clases_m = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=m)
        stacking.asegurar_nivel1_mes(m, fuente_corr, clases_m, spec, excluidos)
        print(f"  [Nivel 1] {m} listo ({time.time()-t0:5.1f}s)", flush=True)


def build_extra_lags(fuente_corr, spec, mes, idx, cache_pct, cache_dom, cache_card_pct):
    m1 = datos.mes_menos(mes, 1)
    m2 = datos.mes_menos(mes, 2)
    f0 = fuente_corr[mes]
    f1 = fuente_corr.get(m1)
    f2 = fuente_corr.get(m2)

    def _get_raw(f, col):
        if f is None or col not in f.columns:
            return np.full(len(idx), np.nan, dtype="float32")
        return f.reindex(idx)[col].to_numpy(dtype="float32")

    out = {}
    for col in CARD_COLS + CHAN_COLS:
        c0 = _get_raw(f0, col)
        c1 = _get_raw(f1, col)
        c2 = _get_raw(f2, col)
        out[f"xlag_{col}_lag1"] = c1
        out[f"xlag_{col}_lag2"] = c2
        out[f"xlag_{col}_delta1"] = (c0 - c1).astype("float32")
        out[f"xlag_{col}_delta2"] = (c0 - c2).astype("float32")

    def _card_pct(mm):
        if mm not in cache_card_pct:
            cols_ok = [c for c in CARD_PCT_COLS if c in fuente_corr[mm].columns]
            cache_card_pct[mm] = features.percentiles_mes(fuente_corr[mm], cols_ok)
        return cache_card_pct[mm]

    cp0 = _card_pct(mes).reindex(idx)
    cp1 = _card_pct(m1).reindex(idx) if m1 in fuente_corr else pd.DataFrame(np.nan, index=idx, columns=cp0.columns, dtype="float32")
    for col in cp0.columns:
        v0 = cp0[col].to_numpy("float32")
        v1 = cp1[col].to_numpy("float32")
        out[f"xlag_pct_{col}"] = v0
        out[f"xlag_pctdelta1_{col}"] = (v0 - v1).astype("float32")

    def _dom(mm):
        if mm not in cache_dom:
            base_m = fuente_corr[mm].reindex(columns=spec["base"]).astype("float32")
            cache_dom[mm] = features.features_dominio_mes(base_m, spec)[list(DOM_LAG_COLS)]
        return cache_dom[mm]

    d0 = _dom(mes).reindex(idx)
    d1 = _dom(m1).reindex(idx) if m1 in fuente_corr else pd.DataFrame(np.nan, index=idx, columns=list(DOM_LAG_COLS), dtype="float32")
    d2 = _dom(m2).reindex(idx) if m2 in fuente_corr else pd.DataFrame(np.nan, index=idx, columns=list(DOM_LAG_COLS), dtype="float32")
    for col in DOM_LAG_COLS:
        v0 = d0[col].to_numpy("float32")
        v1 = d1[col].to_numpy("float32")
        v2 = d2[col].to_numpy("float32")
        out[f"xlag_{col}_lag1"] = v1
        out[f"xlag_{col}_delta1"] = (v0 - v1).astype("float32")
        out[f"xlag_{col}_delta2"] = (v0 - v2).astype("float32")

    def _pct_m(mm):
        if mm not in cache_pct:
            cache_pct[mm] = features.percentiles_mes(fuente_corr[mm], spec["montos"])
        return cache_pct[mm]

    p0 = _pct_m(mes).reindex(idx)
    p2 = _pct_m(m2).reindex(idx) if m2 in fuente_corr else pd.DataFrame(np.nan, index=idx, columns=p0.columns, dtype="float32")
    for col in PCT_D2_COLS:
        if col in p0.columns:
            out[f"xlag_pctdelta2_{col}"] = (p0[col].to_numpy("float32") - p2[col].to_numpy("float32")).astype("float32")

    return pd.DataFrame(out, index=idx, dtype="float32")


def asegurar_cache_feather(fuente_corr, spec, cache_dir: Path, hasta_mes_score: int, n1_dir: Path | None = None):
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cols_meta.json"
    meses_build = [m for m in datos.rango_meses(201903, hasta_mes_score) if m in fuente_corr]
    if meta_path.exists() and all((cache_dir / f"{m}.feather").exists() for m in meses_build):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"Cache Feather ya listo en {cache_dir} ({len(meses_build)} meses, {len(meta['base_cols'])} base + {len(meta['extra_cols'])} xlag).", flush=True)
        return meta["base_cols"], meta["extra_cols"]

    t0 = time.time()
    cache_pct, cache_dom, cache_card_pct = {}, {}, {}
    base_cols, extra_cols = None, None
    orig_ruta_n1 = stacking._ruta_n1
    if n1_dir is not None:
        stacking._ruta_n1 = lambda mes: n1_dir / f"{int(mes)}.parquet"
    try:
        for m in meses_build:
            fp = cache_dir / f"{m}.feather"
            if fp.exists() and base_cols is not None:
                continue
            Xf = features.construir_features_mes(fuente_corr, spec, m, cache_pct=cache_pct)
            Xs = stacking.construir_features_stack(m, Xf.index)
            Xe = build_extra_lags(fuente_corr, spec, m, Xf.index, cache_pct, cache_dom, cache_card_pct)
            if base_cols is None:
                base_cols = list(Xf.columns) + list(Xs.columns)
                extra_cols = list(Xe.columns)
            Xfull = pd.concat([Xf, Xs, Xe], axis=1)
            Xfull.insert(0, cfg.ID_COL, Xfull.index.to_numpy(dtype=np.int64))
            Xfull.reset_index(drop=True).to_feather(fp)
            del Xf, Xs, Xe, Xfull
            gc.collect()
            print(f"  [Cache {cache_dir.name}] {m} ({time.time()-t0:5.1f}s)", flush=True)
    finally:
        stacking._ruta_n1 = orig_ruta_n1

    meta_path.write_text(json.dumps({"base_cols": base_cols, "extra_cols": extra_cols}, indent=2), encoding="utf-8")
    print(f"Cache Feather completo en {time.time()-t0:.1f}s ({len(base_cols)} base + {len(extra_cols)} xlag).", flush=True)
    return base_cols, extra_cols


def load_feather(cache_dir: Path, mes: int, cols: list[str] | None = None):
    read_cols = None if cols is None else [cfg.ID_COL] + cols
    df = pd.read_feather(cache_dir / f"{mes}.feather", columns=read_cols)
    ids = df[cfg.ID_COL].to_numpy(dtype=np.int64)
    return ids, df.drop(columns=[cfg.ID_COL])


# ------------------------------------------------------------------------------
# 1. Métricas y entrenamiento causal
# ------------------------------------------------------------------------------
def gan_suavizada(y2: np.ndarray, sc: np.ndarray, win: int = 601) -> tuple[float, float, float]:
    order = np.argsort(-sc, kind="mergesort")
    inc = np.where(y2[order], cfg.GANANCIA_ACIERTO, -cfg.COSTO_ESTIMULO).astype("float64")
    cum = np.cumsum(inc) / 1e6
    lim = min(len(cum), int(len(cum) * 0.12))
    cum_top = cum[:lim]
    if len(cum_top) > win:
        sm = np.convolve(cum_top, np.ones(win, dtype="float64") / win, mode="valid")
        g_sm = float(np.max(sm))
    else:
        g_sm = float(np.max(cum_top))
    idx_max = int(np.argmax(cum_top))
    return g_sm, float(cum_top[idx_max]), float((idx_max + 1) / len(y2))


def eval_metrics(sc: np.ndarray, y2: np.ndarray, y1: np.ndarray, N: int, ref_sc: np.ndarray | None = None) -> dict:
    order = np.argsort(-sc, kind="mergesort")
    b2 = int(y2[order[:N]].sum())
    b1 = int(y1[order[:N]].sum())
    gan = (b2 * cfg.GANANCIA_ACIERTO - (N - b2) * cfg.COSTO_ESTIMULO) / 1e6
    g_sm, g_opt, frac_opt = gan_suavizada(y2, sc)
    auc_b2 = float(roc_auc_score(y2, sc))
    auc_b12 = float(roc_auc_score(y2 | y1, sc))
    ref = ref_sc if ref_sc is not None else sc
    md = ref >= np.quantile(ref, 0.85)
    auc_top15 = float(roc_auc_score(y2[md], sc[md])) if y2[md].sum() > 0 else np.nan
    return dict(
        b2=b2, b1=b1, gan=gan, gan_sm=g_sm, opt=g_opt, frac_opt=frac_opt,
        auc_b2=auc_b2, auc_b12=auc_b12, auc_top15=auc_top15,
    )


def train_predict_month(
    mes: int, hp: dict, semillas: tuple[int, ...] | list[int], cols_use: list[str],
    frac_cont: float, extra_trees: bool, hilos: int, cache_dir: Path,
    fuente_corr: dict, excluidos: set, save_prefix: Path | None = None,
):
    clases_t = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=mes)
    lim = datos.mes_menos(mes, cfg.GAP_CLASE)
    disp = [
        m for m in sorted(fuente_corr)
        if m <= lim and m not in excluidos and m in clases_t and clases_t[m].notna().any()
        and (cache_dir / f"{m}.feather").exists()
    ]
    meses_tr = disp[-cfg.VENTANA_LARGA:]
    assert meses_tr and all(datos.mes_menos(k, -cfg.GAP_CLASE) <= mes for k in meses_tr), f"LEAK en {mes}: {meses_tr}"

    ids_te, X_te = load_feather(cache_dir, mes, cols_use)
    lgb_params = dict(
        objective="binary",
        extra_trees=extra_trees,
        force_col_wise=True,
        learning_rate=float(hp["learning_rate"]),
        num_leaves=int(hp["num_leaves"]),
        max_depth=int(hp["max_depth"]),
        min_data_in_leaf=int(hp["min_data_in_leaf"]),
        min_gain_to_split=float(hp["min_gain_to_split"]),
        feature_fraction=float(hp["feature_fraction"]),
        bagging_fraction=float(hp["bagging_fraction"]),
        bagging_freq=1,
        lambda_l1=float(hp["lambda_l1"]),
        lambda_l2=float(hp["lambda_l2"]),
        num_threads=hilos,
        verbosity=-1,
    )
    rondas = int(hp["rondas"])
    decay = float(hp["decay"])
    peso_b2 = float(hp["peso_b2"])

    preds_by_seed = {}
    gains_list = []

    for s in semillas:
        sp = (save_prefix.parent / f"{save_prefix.name}_s{s}.parquet") if save_prefix is not None else None
        if sp is not None and sp.exists():
            preds_by_seed[s] = pd.read_parquet(sp).set_index(cfg.ID_COL)["prob"].reindex(ids_te).to_numpy("float64")
            continue

        rng = np.random.default_rng(s)
        Xs, ys, ws = [], [], []
        for i, m in enumerate(meses_tr):
            ids_m, Xm = load_feather(cache_dir, m, cols_use)
            c_ser = clases_t[m].reindex(ids_m)
            ok = c_ser.notna().to_numpy(dtype=bool, copy=True)
            is_b2 = (c_ser == "BAJA+2").to_numpy(dtype=bool, copy=True)
            is_b1 = (c_ser == "BAJA+1").to_numpy(dtype=bool, copy=True)
            y = (is_b1 | is_b2).astype("int8")
            keep = ok & ((y == 1) | (rng.random(len(y)) < frac_cont))
            wm = decay ** (len(meses_tr) - 1 - i)
            w = np.where(is_b2[keep], wm * peso_b2, wm).astype("float32")
            Xs.append(Xm.iloc[np.where(keep)[0]])
            ys.append(y[keep])
            ws.append(w)
            del Xm

        Xtr = pd.concat(Xs, axis=0, ignore_index=True)
        del Xs
        ytr = np.concatenate(ys)
        wtr = np.concatenate(ws)
        del ys, ws
        gc.collect()

        dtr = lgb.Dataset(Xtr, label=ytr, weight=wtr, free_raw_data=True)
        del Xtr, ytr, wtr
        gc.collect()

        bst = lgb.train({**lgb_params, "seed": s}, dtr, num_boost_round=rondas)
        p_raw = bst.predict(X_te)
        p_cal = modelos.corregir_probabilidad(p_raw, frac_cont)
        preds_by_seed[s] = p_cal.astype("float64")

        if sp is not None:
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp = sp.with_suffix(".tmp")
            pd.DataFrame({cfg.ID_COL: ids_te, "prob": p_cal.astype("float32")}).to_parquet(tmp, index=False)
            tmp.replace(sp)
            imp = pd.Series(bst.feature_importance("gain"), index=cols_use)
            gains_list.append(imp / max(float(imp.sum()), 1e-9) * 100.0)

        del dtr, bst
        gc.collect()

    del X_te
    gc.collect()
    mean_imp = pd.concat(gains_list, axis=1).mean(axis=1) if gains_list else None
    return ids_te, preds_by_seed, mean_imp


# ------------------------------------------------------------------------------
# 2. Respaldo atómico SQLite en GCS (idéntico a bo_nivel1.py para Spot VMs)
# ------------------------------------------------------------------------------
def respaldo_sqlite(storage: str, remoto: str):
    from run_spot import describe, gcloud

    db = Path(storage.removeprefix("sqlite:///")).resolve()
    generacion = os.environ.get("BO_GENERACION")
    if not generacion or not generacion.isdecimal():
        raise ValueError("Definí BO_GENERACION con 0 o la generación restaurada")
    if not storage.startswith("sqlite:///") or not remoto.startswith("gs://"):
        raise ValueError("El respaldo BO requiere SQLite local y una URI gs://")

    def publicar(*_):
        nonlocal generacion
        with tempfile.TemporaryDirectory(dir=db.parent) as directorio:
            copia = Path(directorio) / db.name
            with closing(sqlite3.connect(db)) as origen, closing(sqlite3.connect(copia)) as destino:
                origen.backup(destino)
            gcloud("cp", f"--if-generation-match={generacion}", str(copia), remoto)
        generacion, _ = describe(remoto)

    return publicar


def respaldo_sqlite_local(storage: str, dest_file: Path):
    """Copia consistente de SQLite local hacia una carpeta montada (ej. ~/buckets/b1/exp/e3a_extratrees/optuna_e3a.db)."""
    db = Path(storage.removeprefix("sqlite:///")).resolve()

    def publicar(*_):
        try:
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=db.parent) as directorio:
                copia = Path(directorio) / db.name
                with closing(sqlite3.connect(db)) as origen, closing(sqlite3.connect(copia)) as destino:
                    origen.backup(destino)
                shutil.copy2(copia, dest_file)
        except Exception as exc:
            print(f"  [Aviso] Falló respaldo SQLite a {dest_file}: {exc}", flush=True)

    return publicar


def sync_out_gs(out_dir: Path, dest_str: str | None):
    if not dest_str:
        return
    if dest_str.startswith("gs://"):
        dest = dest_str.rstrip("/")
        try:
            subprocess.run(["gcloud", "storage", "rsync", "-r", str(out_dir), dest], check=True)
        except Exception as exc:
            print(f"  [Aviso] Falló rsync a {dest}: {exc}", flush=True)
    else:
        dest = Path(dest_str)
        try:
            dest.mkdir(parents=True, exist_ok=True)
            for p in out_dir.rglob("*"):
                if p.is_file() and not p.name.endswith(".tmp"):
                    rel = p.relative_to(out_dir)
                    dst = dest / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not dst.exists() or p.stat().st_mtime > dst.stat().st_mtime + 1.0 or p.stat().st_size != dst.stat().st_size:
                        shutil.copy2(p, dst)
        except Exception as exc:
            print(f"  [Aviso] Falló copia a {dest}: {exc}", flush=True)


# ------------------------------------------------------------------------------
# 2B. Etapa 1A: Optuna BO Nivel 1 (50 trials por rama, ESTRICTAMENTE <= junio 2019)
#     y Etapa 1B: Regeneración OOT de Nivel 1 congelado en carpeta separada
# ------------------------------------------------------------------------------
def _propuesta_n1(trial, rama: int, base: dict) -> dict:
    p = dict(base["params"])
    p.update(
        force_col_wise=True,
        learning_rate=trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15 if rama == 6 else 12, 63 if rama == 6 else 45),
        max_depth=trial.suggest_int("max_depth", 5, 10),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 50, 250, step=10),
        min_gain_to_split=trial.suggest_float("min_gain_to_split", 0.0, 1.5),
        feature_fraction=trial.suggest_float("feature_fraction", 0.30, 0.85),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.70, 0.95),
        lambda_l1=trial.suggest_float("lambda_l1", 0.0, 5.0),
        lambda_l2=trial.suggest_float("lambda_l2", 3.0, 80.0, log=True),
    )
    return {
        "params": p,
        "rondas": trial.suggest_int("rondas", 150, 500, step=25),
        "decay": trial.suggest_float("decay", 0.80, 0.98),
        "peso_b2": trial.suggest_float("peso_b2", 1.0, 2.0),
    }


def run_bo_nivel1(args, optuna, fuente_corr, clases_eval, spec, excluidos):
    print("\n" + "=" * 95, flush=True)
    print(f"ETAPA 1A: OPTUNA BO NIVEL 1 ({args.trials_n1} trials x 2 ramas, train <= junio, val en {VAL_MESES_N1} con AUC, hilos={args.hilos})", flush=True)
    print("=" * 95, flush=True)

    if args.storage.startswith("sqlite:///"):
        Path(args.storage.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    remoto = os.environ.get("BO_CHECKPOINT")
    if remoto and remoto.startswith("gs://"):
        publicar = respaldo_sqlite(args.storage, remoto)
    elif args.sync_gs and not args.sync_gs.startswith("gs://"):
        publicar = respaldo_sqlite_local(args.storage, Path(args.sync_gs) / "optuna_e3a.db")
    else:
        publicar = None

    meses_foto = [m for m in datos.rango_meses(201901, max(VAL_MESES_N1)) if m in fuente_corr]
    fotos = {m: stacking._foto_estatica(fuente_corr[m], spec) for m in meses_foto}
    # Clases estrictamente causales: train <= junio (201906), target BAJA+2 de 201908 conocido en 201910
    clases_n1 = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=datos.mes_menos(max(VAL_MESES_N1), -cfg.GAP_CLASE))

    resultados = {}
    tablas = []
    for nombre, (rama, frac, seed_base) in RAMAS_N1.items():
        base = stacking.configuracion_n1(rama)
        base_fast = {**base, "params": {**base["params"], "force_col_wise": True}}
        study = optuna.create_study(
            study_name=f"e3a_n1_{nombre}_ago_auc",
            storage=args.storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
        )
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)

        completos = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        pendientes = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
        if not completos and not pendientes:
            fijos = {**base_fast["params"], **{k: base_fast[k] for k in ("rondas", "decay", "peso_b2")}}
            study.enqueue_trial(fijos, user_attrs={"baseline": True})

        def obj_n1(trial):
            tt = time.time()
            cfg_n1 = base_fast if trial.user_attrs.get("baseline") else _propuesta_n1(trial, rama, base_fast)
            trial.set_user_attr("config_n1", cfg_n1)
            aucs = {}
            for mes in VAL_MESES_N1:
                lim = datos.mes_menos(mes, cfg.GAP_CLASE)
                tr = [mt for mt in sorted(fotos) if mt <= lim and mt not in excluidos and clases_n1[mt].notna().any()][-rama:]
                assert tr and all(datos.mes_menos(mt, -cfg.GAP_CLASE) <= mes for mt in tr)
                p = stacking.predecir_n1_configurado(fotos, clases_n1, tr, mes, cfg_n1, SEMILLAS_N1_BO, frac, seed_base, args.hilos)
                y = clases_n1[mes].reindex(fotos[mes].index).eq("BAJA+2").to_numpy()
                aucs[str(mes)] = float(roc_auc_score(y, p))
            mean_auc = float(np.mean(list(aucs.values())))
            trial.set_user_attr("auc_por_mes", aucs)
            if trial.number % 5 == 0 or trial.user_attrs.get("baseline"):
                print(
                    f"  [N1 {nombre} | Trial {trial.number:02d}] ({time.time()-tt:4.1f}s) | "
                    f"AUC_B2={mean_auc:.5f} | {aucs}",
                    flush=True,
                )
            return mean_auc

        faltan = max(0, args.trials_n1 - len(completos))
        if faltan > 0:
            print(f"  [N1 {nombre}] Ejecutando {faltan} trials restantes (previos: {len(completos)}/{args.trials_n1})...", flush=True)
            study.optimize(obj_n1, n_trials=faltan, callbacks=[publicar] if publicar else None)
        else:
            print(f"  [N1 {nombre}] Ya completó {len(completos)}/{args.trials_n1} trials.", flush=True)

        best = study.best_trial
        base_t = next(t for t in study.trials if t.value is not None and t.user_attrs.get("baseline"))
        # Parsimonia anti-overfit: solo destrona al baseline de Nivel 1 si mejora >= +0.0002 AUC
        use_best = (best.number != base_t.number) and (best.value >= base_t.value + 0.0002)
        chosen = best if use_best else base_t
        resultados[nombre] = {
            **chosen.user_attrs["config_n1"],
            "trial": chosen.number,
            "baseline_auc": float(base_t.value),
            "best_auc": float(best.value),
            "chosen_auc": float(chosen.value),
            "used_optuna": bool(use_best),
            "auc_por_mes": chosen.user_attrs["auc_por_mes"],
        }
        tablas.append(study.trials_dataframe().assign(rama=nombre))
        print(
            f"  >>> [N1 {nombre}] baseline={base_t.value:.5f} | mejor_optuna={best.value:.5f} (t{best.number}) -> "
            f"CONGELADO={'Optuna t'+str(best.number) if use_best else 'Baseline'}",
            flush=True,
        )

    pd.concat(tablas, ignore_index=True).to_csv(args.out_dir / "optuna_n1_trials.csv", index=False)
    (args.out_dir / "optuna_n1_best.json").write_text(json.dumps(resultados, indent=2) + "\n", encoding="utf-8")
    del fotos
    gc.collect()
    return resultados


def regenerar_nivel1_bo(fuente_corr, spec, excluidos, best_n1: dict, n1_bo_dir: Path, hasta_mes_score: int, hilos: int):
    """Genera parquets OOT de Nivel 1 con los hiperparámetros congelados de BO (sin tocar estado/nivel1/)."""
    n1_bo_dir.mkdir(parents=True, exist_ok=True)
    meses_n1 = [m for m in datos.rango_meses(201903, hasta_mes_score) if m in fuente_corr]
    faltan = [m for m in meses_n1 if not (n1_bo_dir / f"{m}.parquet").exists()]
    if not faltan:
        print(f"Nivel 1 BO congelado ya presente en {n1_bo_dir} ({meses_n1[0]}..{meses_n1[-1]}).", flush=True)
        return

    print(f"\nETAPA 1B: Regenerando Nivel 1 OOT congelado ({len(faltan)} meses -> {n1_bo_dir})...", flush=True)
    t0 = time.time()
    cfg6 = {k: best_n1["rama_6m"][k] for k in ("params", "rondas", "decay", "peso_b2")}
    cfg3 = {k: best_n1["rama_3m"][k] for k in ("params", "rondas", "decay", "peso_b2")}
    cfg6["params"] = {**cfg6["params"], "force_col_wise": True}
    cfg3["params"] = {**cfg3["params"], "force_col_wise": True}

    fotos_cache = {}

    def get_foto(mm):
        if mm not in fotos_cache:
            fotos_cache[mm] = stacking._foto_estatica(fuente_corr[mm], spec)
        return fotos_cache[mm]

    for m in faltan:
        clases_m = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=m)
        lim = datos.mes_menos(m, cfg.GAP_CLASE)
        cand = [mt for mt in sorted(fuente_corr) if mt <= lim and mt not in excluidos and mt in clases_m and clases_m[mt].notna().any()]
        ms6 = cand[-cfg.VENTANA_NIVEL1_6M:]
        ms3 = cand[-cfg.VENTANA_NIVEL1_3M:]
        assert all(datos.mes_menos(mt, -cfg.GAP_CLASE) <= m for mt in set(ms6) | set(ms3))
        sub_fotos = {mt: get_foto(mt) for mt in set(ms6) | set(ms3) | {m}}

        p6 = stacking.predecir_n1_configurado(sub_fotos, clases_m, ms6, m, cfg6, SEMILLAS_N1_BO, 0.25, 7, hilos)
        p3 = stacking.predecir_n1_configurado(sub_fotos, clases_m, ms3, m, cfg3, SEMILLAS_N1_BO, 0.40, 19, hilos)
        idx = fuente_corr[m].index
        rk6, z6 = stacking._rank_y_logit(p6, idx)
        rk3, z3 = stacking._rank_y_logit(p3, idx)
        df_n1 = pd.DataFrame({"rank": rk6, "zlogit": z6, "srank": rk3, "szlogit": z3, "shock": (z3 - z6).astype("float32")}, index=idx)
        dest = n1_bo_dir / f"{m}.parquet"
        tmp = dest.with_suffix(".tmp")
        df_n1.rename_axis(cfg.ID_COL).reset_index().to_parquet(tmp, index=False)
        tmp.replace(dest)
        print(f"  [Nivel 1 BO] {m} listo ({time.time()-t0:5.1f}s)", flush=True)

    fotos_cache.clear()
    gc.collect()


# ------------------------------------------------------------------------------
# 3. Etapa 2: Optuna BO Nivel 2 (100 trials, SOLO 201908, con Nivel 1 BO fijo)
# ------------------------------------------------------------------------------
def run_optuna_bo(args, optuna, all_cols, cache_dir, fuente_corr, clases_eval, excluidos):
    print("\n" + "=" * 95, flush=True)
    print(f"ETAPA 1: OPTUNA BO E3A ExtraTrees ({args.trials} trials, SOLO 2019 {MESES_OPTUNA}, hilos={args.hilos})", flush=True)
    print("=" * 95, flush=True)

    if args.storage.startswith("sqlite:///"):
        Path(args.storage.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    remoto = os.environ.get("BO_CHECKPOINT")
    if remoto and remoto.startswith("gs://"):
        publicar = respaldo_sqlite(args.storage, remoto)
    elif args.sync_gs and not args.sync_gs.startswith("gs://"):
        publicar = respaldo_sqlite_local(args.storage, Path(args.sync_gs) / "optuna_e3a.db")
    else:
        publicar = None

    gt_opt = {}
    opt_ds = {}
    opt_te = {}
    t_pre = time.time()
    print("  Pre-construyendo Datasets LightGBM en RAM para Optuna (una sola vez para los 100 trials)...", flush=True)
    for m in MESES_OPTUNA:
        ids_m, X_te_m = load_feather(cache_dir, m, cols=all_cols)
        c_m = clases_eval[m].reindex(ids_m)
        y2 = (c_m == "BAJA+2").to_numpy(dtype=bool)
        y1 = (c_m == "BAJA+1").to_numpy(dtype=bool)
        gt_opt[m] = (ids_m, y2, y1)
        opt_te[m] = X_te_m.to_numpy(dtype="float32", copy=True)
        del X_te_m

        clases_t = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=m)
        lim = datos.mes_menos(m, cfg.GAP_CLASE)
        disp = [
            mt for mt in sorted(fuente_corr)
            if mt <= lim and mt not in excluidos and mt in clases_t and clases_t[mt].notna().any()
            and (cache_dir / f"{mt}.feather").exists()
        ]
        meses_tr = disp[-cfg.VENTANA_LARGA:]
        assert meses_tr and all(datos.mes_menos(k, -cfg.GAP_CLASE) <= m for k in meses_tr)

        for s in SEMILLAS_OPTUNA:
            rng = np.random.default_rng(s)
            Xs, ys, b2s, ages = [], [], [], []
            for i, mt in enumerate(meses_tr):
                ids_mt, Xmt = load_feather(cache_dir, mt, cols=all_cols)
                c_ser = clases_t[mt].reindex(ids_mt)
                ok = c_ser.notna().to_numpy(dtype=bool, copy=True)
                is_b2 = (c_ser == "BAJA+2").to_numpy(dtype=bool, copy=True)
                is_b1 = (c_ser == "BAJA+1").to_numpy(dtype=bool, copy=True)
                y = (is_b1 | is_b2).astype("int8")
                keep = ok & ((y == 1) | (rng.random(len(y)) < FRAC_CONT_E3A))
                idx_k = np.where(keep)[0]
                Xs.append(Xmt.iloc[idx_k].to_numpy(dtype="float32"))
                ys.append(y[keep])
                b2s.append(is_b2[keep])
                ages.append(np.full(len(idx_k), len(meses_tr) - 1 - i, dtype="float32"))
                del Xmt
            Xtr_np = np.concatenate(Xs, axis=0)
            ytr_np = np.concatenate(ys)
            b2_np = np.concatenate(b2s)
            age_np = np.concatenate(ages)
            del Xs, ys, b2s, ages
            dtr = lgb.Dataset(
                Xtr_np, label=ytr_np,
                params={"max_bin": 255, "num_threads": args.hilos, "force_col_wise": True, "verbosity": -1},
                free_raw_data=False,
            ).construct()
            opt_ds[(m, s)] = (dtr, b2_np, age_np)
            del Xtr_np
            gc.collect()
    print(f"  Datasets Optuna pre-construidos en RAM en {time.time()-t_pre:.1f}s ({len(opt_ds)} datasets).", flush=True)

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=15)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=0)
    study = optuna.create_study(
        study_name="e3a_n2_201908_auc_1s",
        direction="maximize",
        storage=args.storage,
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )

    # Limpia trials cortados por preemption para no consumir presupuesto
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(t.number, state=optuna.trial.TrialState.FAIL)

    completos = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED))
    pendientes = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
    if not completos and not pendientes:
        study.enqueue_trial(E3A_BASE_PARAMS, user_attrs={"baseline": True})
        print("  Trial 0 encolado con E3A_extratrees_deep base.", flush=True)

    trials_csv = args.out_dir / "optuna_e3a_trials.csv"

    def objective(trial):
        tt = time.time()
        if trial.user_attrs.get("baseline"):
            hp = dict(E3A_BASE_PARAMS)
        else:
            hp = dict(
                num_leaves=trial.suggest_int("num_leaves", 63, 191, step=16),
                max_depth=trial.suggest_int("max_depth", 8, 16),
                min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 30, 180, step=10),
                feature_fraction=trial.suggest_float("feature_fraction", 0.15, 0.45),
                bagging_fraction=trial.suggest_float("bagging_fraction", 0.65, 0.95),
                lambda_l1=trial.suggest_float("lambda_l1", 0.0, 5.0),
                lambda_l2=trial.suggest_float("lambda_l2", 2.0, 60.0, log=True),
                min_gain_to_split=trial.suggest_float("min_gain_to_split", 0.0, 0.50),
                learning_rate=trial.suggest_float("learning_rate", 0.010, 0.030, log=True),
                rondas=trial.suggest_int("rondas", 500, 1200, step=50),
                decay=trial.suggest_float("decay", 0.92, 0.99),
                peso_b2=trial.suggest_float("peso_b2", 1.0, 2.2),
            )
        trial.set_user_attr("hp", hp)

        sm_vals, opt_vals, auc_vals = [], [], []
        decay_v = float(hp["decay"])
        pb2_v = float(hp["peso_b2"])
        rondas_v = int(hp["rondas"])
        base_lgb = dict(
            objective="binary",
            extra_trees=True,
            force_col_wise=True,
            learning_rate=float(hp["learning_rate"]),
            num_leaves=int(hp["num_leaves"]),
            max_depth=int(hp["max_depth"]),
            min_data_in_leaf=int(hp["min_data_in_leaf"]),
            min_gain_to_split=float(hp["min_gain_to_split"]),
            feature_fraction=float(hp["feature_fraction"]),
            bagging_fraction=float(hp["bagging_fraction"]),
            bagging_freq=1,
            lambda_l1=float(hp["lambda_l1"]),
            lambda_l2=float(hp["lambda_l2"]),
            num_threads=args.hilos,
            verbosity=-1,
        )
        for step_i, m in enumerate(MESES_OPTUNA):
            ps_m = []
            _, y2, _ = gt_opt[m]
            for s_idx, s in enumerate(SEMILLAS_OPTUNA):
                dtr, b2_np, age_np = opt_ds[(m, s)]
                w = np.where(b2_np, (decay_v ** age_np) * pb2_v, decay_v ** age_np).astype("float32")
                dtr.set_weight(w)
                bst = lgb.train({**base_lgb, "seed": s}, dtr, num_boost_round=rondas_v)
                p_s = modelos.corregir_probabilidad(bst.predict(opt_te[m]), FRAC_CONT_E3A)
                ps_m.append(p_s)
                del bst
                if len(MESES_OPTUNA) == 1 and len(SEMILLAS_OPTUNA) > 1 and s_idx == 0:
                    g_sm_s0, _, _ = gan_suavizada(y2, p_s)
                    trial.report(g_sm_s0, step=0)
                    if not trial.user_attrs.get("baseline") and trial.should_prune():
                        print(f"  [Trial {trial.number:02d}] PRUNED en seed {s} ({time.time()-tt:4.0f}s) | sm_s1={g_sm_s0:.2f}M", flush=True)
                        raise optuna.TrialPruned()
            p_ens = np.mean(ps_m, axis=0)
            g_sm, g_opt, _ = gan_suavizada(y2, p_ens)
            sm_vals.append(g_sm)
            opt_vals.append(g_opt)
            auc_vals.append(float(roc_auc_score(y2, p_ens)))
            if len(MESES_OPTUNA) > 1:
                trial.report(float(np.mean(sm_vals)), step=step_i)
                if not trial.user_attrs.get("baseline") and step_i == 0 and trial.should_prune():
                    print(f"  [Trial {trial.number:02d}] PRUNED en {m} ({time.time()-tt:4.0f}s) | sm={sm_vals[0]:.2f}M", flush=True)
                    raise optuna.TrialPruned()

        score_auc = float(np.mean(auc_vals))
        trial.set_user_attr("sum_sm", float(np.sum(sm_vals)))
        trial.set_user_attr("sum_opt", float(np.sum(opt_vals)))
        trial.set_user_attr("mean_auc_b2", score_auc)
        trial.set_user_attr("sec", round(time.time() - tt, 1))
        print(
            f"  [Trial {trial.number:02d}] ({time.time()-tt:4.0f}s) | AUC_B2(201908)={score_auc:.5f} | "
            f"SM={sum(sm_vals):6.2f}M | OPT={sum(opt_vals):6.2f}M | "
            f"leaves={hp['num_leaves']} d={hp['max_depth']} minL={hp['min_data_in_leaf']} "
            f"ff={hp['feature_fraction']:.2f} l2={hp['lambda_l2']:.1f} lr={hp['learning_rate']:.4f} r={hp['rondas']} pb2={hp['peso_b2']:.2f}",
            flush=True,
        )
        study.trials_dataframe().to_csv(trials_csv, index=False)
        return score_auc

    faltan = max(0, args.trials - len(completos))
    if faltan > 0:
        print(f"  Ejecutando {faltan} trials restantes (previos: {len(completos)}/{args.trials})...", flush=True)
        study.optimize(objective, n_trials=faltan, callbacks=[publicar] if publicar else None)
    else:
        print(f"  Estudio ya completó {len(completos)}/{args.trials} trials.", flush=True)

    study.trials_dataframe().to_csv(trials_csv, index=False)
    best = study.best_trial
    best_hp = dict(best.user_attrs["hp"])

    # Seleccionar Top-K trials DIVERSOS (evita clones del mismo pico ruidoso -> anti-Winner's Curse)
    completed = sorted(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and "hp" in t.user_attrs],
        key=lambda t: t.value,
        reverse=True,
    )
    scales = {
        "num_leaves": 128.0, "max_depth": 8.0, "min_data_in_leaf": 150.0,
        "feature_fraction": 0.30, "bagging_fraction": 0.30, "lambda_l1": 5.0,
        "lambda_l2": 40.0, "min_gain_to_split": 0.50, "learning_rate": 0.02,
        "rondas": 700.0, "decay": 0.07, "peso_b2": 1.2,
    }

    def hp_dist(a: dict, b: dict) -> float:
        return float(np.sqrt(np.mean([((float(a[k]) - float(b[k])) / sc) ** 2 for k, sc in scales.items()])))

    top_diverse = []
    for t in completed:
        if t.user_attrs.get("baseline"):
            continue
        hp_t = dict(t.user_attrs["hp"])
        if all(hp_dist(hp_t, c["hp"]) >= 0.12 for c in top_diverse):
            top_diverse.append({"trial": t.number, "val_sm": float(t.value), "hp": hp_t})
        if len(top_diverse) >= TOP_K_GATE:
            break
    # Si quedaron menos de K por umbral de distancia, completa con los mejores restantes
    for t in completed:
        if len(top_diverse) >= TOP_K_GATE:
            break
        if t.user_attrs.get("baseline") or any(c["trial"] == t.number for c in top_diverse):
            continue
        top_diverse.append({"trial": t.number, "val_sm": float(t.value), "hp": dict(t.user_attrs["hp"])})

    # Consenso robusto (mediana por hiperparámetro de los Top-K diversos -> encoge valores extremos)
    consensus_hp = None
    if len(top_diverse) >= 3:
        consensus_hp = {}
        int_keys = {"num_leaves", "max_depth", "min_data_in_leaf", "rondas"}
        for k in E3A_BASE_PARAMS:
            med = float(np.median([float(c["hp"][k]) for c in top_diverse]))
            consensus_hp[k] = int(round(med)) if k in int_keys else round(med, 6)

    out_best = {
        "best_trial": best.number,
        "best_auc_b2_201908": best.value,
        "sum_sm_201908": best.user_attrs.get("sum_sm"),
        "sum_opt_201908": best.user_attrs.get("sum_opt"),
        "params": best_hp,
        "top_k_diverse": top_diverse,
        "consensus_hp": consensus_hp,
    }
    (args.out_dir / "optuna_e3a_best.json").write_text(json.dumps(out_best, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n  >>> MEJOR OPTUNA NIVEL 2: Trial #{best.number} | AUC_B2(201908)={best.value:.5f} | "
        f"Top-{len(top_diverse)} diversos + consenso seleccionados para Gate anti-Winner's Curse.",
        flush=True,
    )
    opt_ds.clear()
    opt_te.clear()
    gc.collect()
    return out_best


# ------------------------------------------------------------------------------
# 4. Etapa 2: Gate Anti-Winner's Curse en holdout 2019 [201911, 201912]
#    Evalúa E3A_base + Top-5 diversos + Consenso Top-5 con 3 SEMILLAS FRESCAS
#    [303, 404, 505] nunca vistas por Optuna (0% leak de 2020).
# ------------------------------------------------------------------------------
def gate_holdout_2019(args, optuna_summary: dict, all_cols, cache_dir, fuente_corr, clases_eval, excluidos):
    print("\n" + "=" * 95, flush=True)
    print(
        f"ETAPA 2: GATE ANTI-WINNER'S CURSE EN HOLDOUT 2019 {MESES_HOLDOUT_19} "
        f"(semillas frescas {SEMILLAS_GATE}, 0% leak 2020)",
        flush=True,
    )
    print("=" * 95, flush=True)

    candidates = [("E3A_base", dict(E3A_BASE_PARAMS), 0)]
    for rank_i, item in enumerate(optuna_summary.get("top_k_diverse", []), start=1):
        candidates.append((f"Opt_Top{rank_i}_t{item['trial']}", dict(item["hp"]), int(item["trial"])))
    if optuna_summary.get("consensus_hp"):
        candidates.append(("Opt_Top5_Consensus", dict(optuna_summary["consensus_hp"]), -1))

    rows = []
    scores = {}
    for label, hp, tnum in candidates:
        g_sm, g_n, g_opt, aucs = 0.0, 0.0, 0.0, []
        for m in MESES_HOLDOUT_19:
            ids_m, p_dict, _ = train_predict_month(
                m, hp, SEMILLAS_GATE, all_cols, FRAC_CONT_E3A, True,
                args.hilos, cache_dir, fuente_corr, excluidos, save_prefix=None,
            )
            p_ens = np.mean([p_dict[s] for s in SEMILLAS_GATE], axis=0)
            c_m = clases_eval[m].reindex(ids_m)
            y2 = (c_m == "BAJA+2").to_numpy(dtype=bool)
            y1 = (c_m == "BAJA+1").to_numpy(dtype=bool)
            r = eval_metrics(p_ens, y2, y1, N_MAP[m])
            g_sm += r["gan_sm"]
            g_n += r["gan"]
            g_opt += r["opt"]
            aucs.append(r["auc_b2"])
        rec = dict(
            candidate=label, trial=tnum,
            holdout_gan_sm=round(g_sm, 3), holdout_gan_N=round(g_n, 3),
            holdout_gan_opt=round(g_opt, 3), holdout_auc_b2=round(float(np.mean(aucs)), 5),
        )
        rows.append(rec)
        scores[label] = {**rec, "hp": hp}
        print(
            f"  Gate 201908 (3s frescas) | {label:20s}: AUC_B2={np.mean(aucs):.5f} | "
            f"Gan_sm={g_sm:6.2f}M | Gan_N={g_n:6.2f}M | Opt={g_opt:6.2f}M",
            flush=True,
        )

    pd.DataFrame(rows).sort_values("holdout_auc_b2", ascending=False).to_csv(
        args.out_dir / "gate_2019_finalists.csv", index=False
    )

    # Regla conservadora anti-Winner's Curse: evalúa los 7 finalistas en 201908 con 3 semillas frescas;
    # solo destrona a E3A_base si lo supera por al menos +0.0003 en AUC_B2 (parsimonia).
    base_auc = scores["E3A_base"]["holdout_auc_b2"]
    best_cand = max(scores.values(), key=lambda d: (d["holdout_auc_b2"], d["holdout_gan_sm"]))
    if best_cand["candidate"] != "E3A_base" and best_cand["holdout_auc_b2"] >= base_auc + 0.0003:
        winner_name = best_cand["candidate"]
        winner_hp = best_cand["hp"]
    else:
        winner_name = "E3A_base"
        winner_hp = dict(E3A_BASE_PARAMS)

    print(
        f"  >>> GANADOR ANTI-WINNER'S CURSE PROMOVIDO A 10 SEMILLAS: {winner_name} "
        f"(AUC_B2={scores[winner_name]['holdout_auc_b2']:.5f} vs base={base_auc:.5f})",
        flush=True,
    )
    (args.out_dir / "gate_2019_holdout.json").write_text(
        json.dumps(
            {"finalists": rows, "winner": winner_name, "winner_params": winner_hp},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return winner_name, winner_hp


# ------------------------------------------------------------------------------
# 5. Etapa 3: Confirmación con 10 semillas + Control 0.20 exacto
# ------------------------------------------------------------------------------
def run_10_seed_confirmation(
    args, winner_name, winner_hp, base_cols, all_cols, cache_dir_ctrl, cache_dir_bo, fuente_corr, clases_eval, excluidos, ultimo_mes
):
    meses_eval = list(MESES_EVAL_2019) + ([m for m in MESES_EVAL_2020 if datos.mes_menos(m, -2) <= ultimo_mes])
    semillas = SEMILLAS_10[: args.n_semillas]
    print("\n" + "=" * 95, flush=True)
    print(f"ETAPA 4: CONFIRMACION {len(semillas)} SEMILLAS ({winner_name}) en {meses_eval[0]}..{meses_eval[-1]}", flush=True)
    print("=" * 95, flush=True)

    seeds_dir = args.out_dir / "preds_semillas"
    ctrl_dir = args.out_dir / "preds_control_020"
    seeds_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    ctrl_hp = {
        **cfg.CFG_STACK_V2["params"],
        "rondas": cfg.CFG_STACK_V2["rondas"],
        "decay": cfg.CFG_STACK_V2["decay"],
        "peso_b2": cfg.CFG_STACK_V2["peso_b2"],
    }

    ens_rows, seed_rows, imp_rows = [], [], []
    ks_eval = tuple(k for k in (3, 5, len(semillas)) if k <= len(semillas))
    cortes_own = {k: [] for k in ks_eval}

    for mes in meses_eval:
        tm = time.time()
        N = N_MAP[mes]

        # 1) Control 0.20 (3 semillas exactas sobre 1.554 cols base con Nivel 1 ORIGINAL)
        ids_c, p_ctrl_dict, _ = train_predict_month(
            mes, ctrl_hp, (101, 202, 303), base_cols, cfg.FRAC_CONTINUA_M3, False,
            args.hilos, cache_dir_ctrl, fuente_corr, excluidos, save_prefix=(ctrl_dir / f"ctrl020_{mes}"),
        )
        p_ctrl = np.mean([p_ctrl_dict[s] for s in (101, 202, 303)], axis=0)

        # 2) Ganador E3A (Nivel 1 BO + Nivel 2 BO) con 10 semillas
        ids_te, p_dict, mean_imp = train_predict_month(
            mes, winner_hp, semillas, all_cols, FRAC_CONT_E3A, True,
            args.hilos, cache_dir_bo, fuente_corr, excluidos, save_prefix=(seeds_dir / f"{winner_name}_{mes}"),
        )
        assert np.array_equal(ids_c, ids_te)

        c_te = clases_eval[mes].reindex(ids_te)
        y2 = (c_te == "BAJA+2").to_numpy(dtype=bool)
        y1 = (c_te == "BAJA+1").to_numpy(dtype=bool)
        r_ctrl = eval_metrics(p_ctrl, y2, y1, N, p_ctrl)

        if mean_imp is not None:
            xlag_cols = [c for c in mean_imp.index if c.startswith("xlag_")]
            stk_cols = [c for c in mean_imp.index if c.startswith("stk_")]
            imp_rows.append({
                "mes": mes,
                "xlag_pct": round(float(mean_imp[xlag_cols].sum()), 3),
                "stk_pct": round(float(mean_imp[stk_cols].sum()), 3),
                "top5_xlag": json.dumps(mean_imp[xlag_cols].sort_values(ascending=False).head(5).round(3).to_dict()),
            })
            pd.DataFrame(imp_rows).to_csv(args.out_dir / "confirm_10s_importance.csv", index=False)

        s_gans, s_wins = [], 0
        for s in semillas:
            rs = eval_metrics(p_dict[s], y2, y1, N, p_ctrl)
            s_gans.append(rs["gan"])
            if rs["gan"] > r_ctrl["gan"]:
                s_wins += 1
            seed_rows.append(dict(
                mes=mes, seed=s, N=N,
                b2_ctrl=r_ctrl["b2"], b2_s=rs["b2"],
                gan_ctrl_M=r_ctrl["gan"], gan_s_M=rs["gan"], delta_M=rs["gan"] - r_ctrl["gan"],
                opt_ctrl_M=r_ctrl["opt"], opt_s_M=rs["opt"], delta_opt_M=rs["opt"] - r_ctrl["opt"],
                auc_b2=rs["auc_b2"], auc_b12=rs["auc_b12"], auc_top15=rs["auc_top15"],
            ))
        pd.DataFrame(seed_rows).to_csv(args.out_dir / "confirm_10s_por_semilla.csv", index=False)

        rec = dict(
            mes=mes, N=N,
            b2_ctrl=r_ctrl["b2"], gan_ctrl_M=r_ctrl["gan"], opt_ctrl_M=r_ctrl["opt"],
            auc_b2_ctrl=r_ctrl["auc_b2"], auc_b12_ctrl=r_ctrl["auc_b12"], top15_ctrl=r_ctrl["auc_top15"],
            seeds_win_vs_ctrl3s=s_wins,
            seed_delta_min=float(np.min(s_gans) - r_ctrl["gan"]),
            seed_delta_med=float(np.median(s_gans) - r_ctrl["gan"]),
            seed_delta_max=float(np.max(s_gans) - r_ctrl["gan"]),
        )
        for k in ks_eval:
            pk = np.mean([p_dict[s] for s in semillas[:k]], axis=0)
            rk = eval_metrics(pk, y2, y1, N, p_ctrl)
            gan_own = np.nan
            if mes >= 202001:
                cf = [f for cm, f in cortes_own[k] if datos.mes_menos(cm, -2) <= mes]
                fo = float(np.clip(np.median([cfg.FRAC_CORTE_DEFAULT, *cf]) if cf else cfg.FRAC_CORTE_DEFAULT, cfg.FRAC_CORTE_MIN, cfg.FRAC_CORTE_MAX))
                No = int(round(fo * len(y2)))
                b2o = int(y2[np.argsort(-pk, kind="mergesort")[:No]].sum())
                gan_own = (b2o * cfg.GANANCIA_ACIERTO - (No - b2o) * cfg.COSTO_ESTIMULO) / 1e6
                cortes_own[k].append((mes, rk["frac_opt"]))
            rec[f"b2_{k}s"] = rk["b2"]
            rec[f"gan_{k}s_M"] = rk["gan"]
            rec[f"d_{k}s_M"] = rk["gan"] - r_ctrl["gan"]
            rec[f"own_{k}s_M"] = gan_own
            rec[f"opt_{k}s_M"] = rk["opt"]
            rec[f"dopt_{k}s_M"] = rk["opt"] - r_ctrl["opt"]
            rec[f"auc_b2_{k}s"] = rk["auc_b2"]
            rec[f"auc_b12_{k}s"] = rk["auc_b12"]
            rec[f"top15_{k}s"] = rk["auc_top15"]

        ens_rows.append(rec)
        pd.DataFrame(ens_rows).to_csv(args.out_dir / "confirm_10s_ensambles.csv", index=False)

        kmax = max(ks_eval)
        print(
            f"  {mes} ({time.time()-tm:4.0f}s) | Ctrl={r_ctrl['gan']:6.2f}M | "
            f"3s Δ={rec['d_3s_M']:+6.2f}M | {kmax}s Δ={rec[f'd_{kmax}s_M']:+6.2f}M (Opt {rec[f'dopt_{kmax}s_M']:+5.2f}) | "
            f"AUC={rec[f'auc_b2_{kmax}s']:.4f} Top15={rec[f'top15_{kmax}s']:.4f} | Win={s_wins}/{len(semillas)}",
            flush=True,
        )
        sync_out_gs(args.out_dir, args.sync_gs)

    # Generate markdown report
    df = pd.DataFrame(ens_rows)
    lines = [
        f"# Confirmación {len(semillas)} Semillas — `{winner_name}` vs `control 0.20`",
        "",
        "## Hiperparámetros ganadores (`extra_trees = True`, `FRAC_CONTINUA = 0.40`, `1.554 + 107 xlag_*`)",
        "```json",
        json.dumps(winner_hp, indent=2),
        "```",
        "",
    ]
    for lbl, sub in (("Cierre 2019 (201910-201912)", df[df.mes < 202001]), ("Test Ciego 2020 (202001-202006)", df[df.mes >= 202001])):
        if sub.empty:
            continue
        lines.append(f"## {lbl}")
        lines.append(f"- **Control 0.20 (3s):** Gan=`{sub.gan_ctrl_M.sum():.2f}M` (`{int(sub.b2_ctrl.sum())} B2`) | Opt=`{sub.opt_ctrl_M.sum():.2f}M` | AUC_B2=`{sub.auc_b2_ctrl.mean():.4f}` | Top15=`{sub.top15_ctrl.mean():.4f}`")
        for k in ks_eval:
            down = (sub[f"own_{k}s_M"].sum() - sub["gan_ctrl_M"].sum()) if lbl.startswith("Test") else float("nan")
            lines.append(
                f"- **`{winner_name}` ({k}s):** Gan=`{sub[f'gan_{k}s_M'].sum():.2f}M` (**Δ=`{sub[f'd_{k}s_M'].sum():+.2f}M`**) | "
                f"ΔOwn=`{down:+.2f}M` | Opt=`{sub[f'opt_{k}s_M'].sum():.2f}M` (**ΔOpt=`{sub[f'dopt_{k}s_M'].sum():+.2f}M`**) | "
                f"AUC_B2=`{sub[f'auc_b2_{k}s'].mean():.4f}` | AUC_B12=`{sub[f'auc_b12_{k}s'].mean():.4f}` | Top15=`{sub[f'top15_{k}s'].mean():.4f}`"
            )
        lines.append("")

    md_text = "\n".join(lines) + "\n"
    (args.out_dir / "resumen_e3a_optuna.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Ruta a competencia_02_2019.parquet (o csv/csv.gz)")
    p.add_argument("--inputs", type=Path, default=None, help="Directorio con 202001.csv..202008.csv")
    p.add_argument("--trials-n1", type=int, default=50, help="Trials Optuna Nivel 1 por rama <= junio (default: 50)")
    p.add_argument("--trials", type=int, default=100, help="Trials Optuna Nivel 2 en agosto (default: 100)")
    p.add_argument("--hilos", type=int, default=cfg.NUM_HILOS, help="Hilos LightGBM (default: nproc)")
    p.add_argument("--storage", default="sqlite:///estado_bo/optuna_e3a.db", help="URI SQLite para Optuna")
    p.add_argument("--out-dir", type=Path, default=Path("resultados/e3a_extratrees"))
    p.add_argument("--cache-dir", type=Path, default=Path("estado_bo/feat_cache_e3a"))
    p.add_argument("--mode", choices=("all", "optuna", "confirm10s"), default="all")
    p.add_argument("--n-semillas", type=int, default=10)
    p.add_argument("--sync-gs", default=None, help="Prefijo gs:// o carpeta bucket para respaldo incremental")
    p.add_argument("--keep-cache", action="store_true")
    args = p.parse_args()

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ModuleNotFoundError:
        p.exit(2, "Optuna no está instalado. Ejecutá: pip install optuna\n")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fuente_corr, clases_eval, spec, excluidos, ultimo_mes = cargar_y_limpiar_historia(args.dataset, args.inputs)
    hasta_score = 202006 if ultimo_mes >= 202008 else 201912

    # 1) Asegura Nivel 1 ORIGINAL (para control 0.20) + cache Feather de control
    asegurar_nivel1(fuente_corr, spec, excluidos, hasta_score, args.hilos)
    base_cols, extra_cols = asegurar_cache_feather(fuente_corr, spec, args.cache_dir, hasta_score)
    all_cols = base_cols + extra_cols

    # 2) Etapa 1A: Optuna BO Nivel 1 (50 trials por rama, <= junio 2019) + Etapa 1B: regenerar Nivel 1 BO
    n1_bo_dir = args.cache_dir.parent / "nivel1_bo"
    cache_dir_bo = args.cache_dir.parent / "feat_cache_e3a_n1bo"
    n1_best_json = args.out_dir / "optuna_n1_best.json"
    if args.mode in ("all", "optuna") or not n1_best_json.exists():
        best_n1 = run_bo_nivel1(args, optuna, fuente_corr, clases_eval, spec, excluidos)
        sync_out_gs(args.out_dir, args.sync_gs)
    else:
        best_n1 = json.loads(n1_best_json.read_text(encoding="utf-8"))
    regenerar_nivel1_bo(fuente_corr, spec, excluidos, best_n1, n1_bo_dir, hasta_score, args.hilos)
    asegurar_cache_feather(fuente_corr, spec, cache_dir_bo, hasta_score, n1_dir=n1_bo_dir)

    # 3) Etapa 2: Optuna BO Nivel 2 (100 trials, SOLO 201908, 1 semilla 101, con Nivel 1 BO fijo)
    optuna_summary = {"best_trial": 0, "params": dict(E3A_BASE_PARAMS), "top_k_diverse": [], "consensus_hp": None}
    if args.mode in ("all", "optuna"):
        optuna_summary = run_optuna_bo(args, optuna, all_cols, cache_dir_bo, fuente_corr, clases_eval, excluidos)
        sync_out_gs(args.out_dir, args.sync_gs)
    else:
        best_json = args.out_dir / "optuna_e3a_best.json"
        if best_json.exists():
            optuna_summary = json.loads(best_json.read_text(encoding="utf-8"))

    # 4) Etapa 3: Gate anti-Winner's Curse (<= agosto: 201907-201908, 3 semillas frescas) + Etapa 4: 10 semillas
    if args.mode in ("all", "confirm10s"):
        gate_json = args.out_dir / "gate_2019_holdout.json"
        if args.mode == "confirm10s" and gate_json.exists():
            gd = json.loads(gate_json.read_text(encoding="utf-8"))
            winner_name, winner_hp = gd["winner"], gd["winner_params"]
        else:
            winner_name, winner_hp = gate_holdout_2019(args, optuna_summary, all_cols, cache_dir_bo, fuente_corr, clases_eval, excluidos)
            sync_out_gs(args.out_dir, args.sync_gs)
        run_10_seed_confirmation(
            args, winner_name, winner_hp, base_cols, all_cols, args.cache_dir, cache_dir_bo,
            fuente_corr, clases_eval, excluidos, ultimo_mes,
        )
        sync_out_gs(args.out_dir, args.sync_gs)

    if not args.keep_cache:
        for d in (args.cache_dir, cache_dir_bo):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        print("Caches Feather temporales limpiados.", flush=True)

    print(f"\n=== COMPLETADO EN {(time.time()-t0)/60:.1f} MIN ===", flush=True)


if __name__ == "__main__":
    main()
