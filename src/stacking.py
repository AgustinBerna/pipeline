"""
================================================================================
MODULO: stacking.py — Stacking temporal v2 (Nivel 1 OOT + trayectorias 4m)
================================================================================
Que hace:
  1) Entrena dos modelos livianos de Nivel 1 por cada mes t (estrictamente con
     meses <= t - 2 y excluyendo meses rotos):
       - Nivel 1A (ventana 6m): foto estatica del mes t (crudas + dominio + percentiles).
       - Nivel 1B (ventana 3m): misma foto, ventana corta y mas datos para captar shocks.
  2) Guarda las 5 senales OOT de cada mes en `estado/nivel1/<yyyymm>.parquet`:
       `rank`, `zlogit`, `srank`, `szlogit`, `shock = szlogit - zlogit`.
     Asi en produccion NUNCA se recalculan meses pasados (tarda segundos por mes).
  3) `construir_features_stack(mes, idx)`: arma las 39 features causales `stk_*`
     mirando solo `mes`, `mes-1`, `mes-2` y `mes-3`.

Si queres cambiar algo:
  - Las ventanas (6m y 3m) y parametros de Nivel 1 se ajustan en `config.py`.
================================================================================
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

import config as cfg
from src.datos import mes_menos
from src.features import construir_features_mes, features_dominio_mes, percentiles_mes, pendiente_4m, div_segura


def _ruta_n1(mes: int) -> Path:
    return cfg.ESTADO_DIR / "nivel1" / f"{int(mes)}.parquet"


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype("float32")


def _foto_estatica(df_mes: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Foto del mes t sin lags: crudas + dominio del mes + percentiles intracorte."""
    base = df_mes.reindex(columns=spec["base"]).astype("float32")
    dom = features_dominio_mes(base, spec)
    pct = percentiles_mes(base, spec["montos"]).add_prefix("pct_")
    return pd.concat([base, dom, pct], axis=1).astype("float32")


def _fit_predict_n1(tr_dict: dict, X_pred: pd.DataFrame, meses_tr: list[int], rondas: int, decay: float):
    params = {**cfg.PARAMS_NIVEL1, "num_threads": cfg.NUM_HILOS}
    preds = []
    for s in cfg.SEMILLAS_NIVEL1:
        Xs, ys, ws = [], [], []
        for i, mt in enumerate(meses_tr):
            Xm, ym = tr_dict[mt]
            Xs.append(Xm)
            ys.append(ym)
            ws.append(np.full(len(ym), decay ** (len(meses_tr) - 1 - i), dtype="float32"))
        dtr = lgb.Dataset(pd.concat(Xs), label=np.concatenate(ys), weight=np.concatenate(ws))
        bst = lgb.train({**params, "seed": s}, dtr, num_boost_round=rondas)
        preds.append(bst.predict(X_pred))
    p = np.mean(preds, axis=0)
    lg = _logit(p)
    zlg = ((lg - np.mean(lg)) / max(float(np.std(lg)), 1e-6)).astype("float32")
    rk = pd.Series(p, index=X_pred.index).rank(pct=True).astype("float32").to_numpy()
    return rk, zlg


# El experimento de target puede cambiar la etiqueta sin cambiar el muestreo.
POSITIVOS_NIVEL1 = ("BAJA+1", "BAJA+2")


USAR_STACKING = True
MUESTREO_POR_SEMILLA_N1 = False
SEMILLAS_N1 = None
FRAC_N1_6M = None
FRAC_N1_3M = None
CFG_N1_6M = None
CFG_N1_3M = None
USAR_LAGS_EN_6M = False
MULTICLASE_N1_6M = False


def configuracion_n1(rama):
    if rama not in (6, 3):
        raise ValueError(f"Rama de Nivel 1 inválida: {rama}")
    alterna = CFG_N1_6M if rama == 6 else CFG_N1_3M
    rondas = cfg.RONDAS_NIVEL1 if rama == 6 else max(120, int(cfg.RONDAS_NIVEL1 * 0.85))
    return alterna or {
        "params": dict(cfg.PARAMS_NIVEL1), "rondas": rondas,
        "decay": 0.88 if rama == 6 else 0.90, "peso_b2": 1.0,
    }


def predecir_n1_configurado(fotos, clases, meses, mes, configuracion, semillas, frac,
                          seed_base, hilos, muestreo_por_semilla=True, multiclase=False):
    """Predice la foto completa con un ensamble de modelos entrenados fuera de tiempo."""
    assert meses and all(mes_menos(m, -cfg.GAP_CLASE) <= int(mes) for m in meses), (
        f"LEAK detectado en Nivel 1 para {mes}: {meses}"
    )
    params = {**configuracion["params"], "num_threads": hilos}
    if multiclase:
        params.update(objective="multiclass", num_class=3, metric="multi_logloss")
    rondas = int(configuracion["rondas"])
    decay = float(configuracion["decay"])
    peso_b2 = float(configuracion["peso_b2"])
    entrenamiento = []
    for i, m in enumerate(meses):
        X = fotos[m]
        clase = clases[m].reindex(X.index)
        b2 = clase.eq("BAJA+2").to_numpy()
        bajas = clase.isin(["BAJA+1", "BAJA+2"]).to_numpy()
        if multiclase:
            # El orden es parte del contrato de las columnas de predict().
            y = clase.map({"CONTINUA": 0, "BAJA+1": 1, "BAJA+2": 2}).fillna(-1).to_numpy(dtype="int8")
            ok = y >= 0
        else:
            y = clase.isin(POSITIVOS_NIVEL1).to_numpy(dtype="int8")
            ok = clase.notna().to_numpy()
        entrenamiento.append((X, ok, bajas, b2, y, decay ** (len(meses) - 1 - i)))
    preds = []
    for semilla in semillas:
        offset = 1000 * semilla if muestreo_por_semilla else 0
        rng = np.random.default_rng(seed_base + offset + mes % 100)
        xs, ys, ws = [], [], []
        for X, ok, bajas, b2, y, w in entrenamiento:
            keep = ok & (bajas | (rng.random(len(X)) < frac))
            xs.append(X.iloc[keep])
            ys.append(y[keep])
            ws.append(np.where(b2[keep], w * peso_b2, w).astype("float32"))
        dtrain = lgb.Dataset(pd.concat(xs), label=np.concatenate(ys), weight=np.concatenate(ws))
        booster = lgb.train({**params, "seed": semilla}, dtrain, num_boost_round=rondas)
        preds.append(booster.predict(fotos[mes], num_threads=hilos))
    return np.mean(preds, axis=0)


def _rank_y_logit(p, idx):
    logits = _logit(p)
    z = ((logits - logits.mean()) / max(float(logits.std()), 1e-6)).astype("float32")
    return pd.Series(p, index=idx).rank(pct=True).to_numpy(dtype="float32"), z


def _scores_configurados(mes, fuente_corr, clases, spec, ms6, ms3):
    corta = {m: _foto_estatica(fuente_corr[m], spec) for m in [*ms3, mes]}
    if USAR_LAGS_EN_6M:
        cache_pct = {}
        larga = {m: construir_features_mes(fuente_corr, spec, m, cache_pct=cache_pct)
                 for m in [*ms6, mes]}
    else:
        larga = {m: corta[m] if m in corta else _foto_estatica(fuente_corr[m], spec)
                 for m in [*ms6, mes]}
    semillas = cfg.SEMILLAS_NIVEL1 if SEMILLAS_N1 is None else SEMILLAS_N1
    frac6 = max(cfg.FRAC_CONTINUA_TRAIN, 0.15) if FRAC_N1_6M is None else FRAC_N1_6M
    frac3 = cfg.FRAC_CONTINUA_CORTO if FRAC_N1_3M is None else FRAC_N1_3M
    p6 = predecir_n1_configurado(
        larga, clases, ms6, mes, configuracion_n1(6), semillas, frac6, 7,
        cfg.NUM_HILOS, MUESTREO_POR_SEMILLA_N1, multiclase=MULTICLASE_N1_6M,
    )
    contraste = None
    if MULTICLASE_N1_6M:
        p1, p2 = p6[:, 1], p6[:, 2]
        contraste = (np.log(np.clip(p2, 1e-6, 1)) - np.log(np.clip(p1, 1e-6, 1))).astype("float32")
        p6 = p1 + p2
    p3 = predecir_n1_configurado(corta, clases, ms3, mes, configuracion_n1(3),
                                semillas, frac3, 19, cfg.NUM_HILOS, MUESTREO_POR_SEMILLA_N1)
    idx = fuente_corr[mes].index
    rk6, z6 = _rank_y_logit(p6, idx)
    rk3, z3 = _rank_y_logit(p3, idx)
    scores = pd.DataFrame({"rank": rk6, "zlogit": z6, "srank": rk3, "szlogit": z3,
                           "shock": (z3 - z6).astype("float32")}, index=idx)
    if contraste is not None:
        scores["log_ratio_b2_b1"] = contraste
    return scores


def asegurar_nivel1_mes(
    mes: int,
    fuente_corr: dict[int, pd.DataFrame],
    clases: dict[int, pd.Series],
    spec: dict,
    meses_excluidos: set[int],
    forzar: bool = False,
) -> pd.DataFrame | None:
    """Garantiza que exista `estado/nivel1/<mes>.parquet` generado estrictamente
    out-of-time (usando SOLO meses <= mes - GAP). Si ya existe, lo lee de disco."""
    if not USAR_STACKING:
        return None
    dest = _ruta_n1(mes)
    if dest.exists() and not forzar:
        return pd.read_parquet(dest).set_index(cfg.ID_COL)

    limite = mes_menos(mes, cfg.GAP_CLASE)
    candidatos = [
        m for m in sorted(fuente_corr)
        if m <= limite and m not in meses_excluidos and m in clases and clases[m].notna().any()
    ]
    if not candidatos:
        return None  # Primeros 2 meses de historia (201901, 201902) no tienen meses <= m-2

    ms6 = candidatos[-cfg.VENTANA_NIVEL1_6M:]
    ms3 = candidatos[-cfg.VENTANA_NIVEL1_3M:]
    necesarios = sorted(set(ms6) | set(ms3))
    # Candado anti-leak: ningun mes de train de Nivel 1 puede tener clase posterior a `mes`
    assert all(mes_menos(mt, -cfg.GAP_CLASE) <= int(mes) for mt in necesarios), f"LEAK detectado en Nivel 1 para {mes}: {necesarios}"

    opciones = (SEMILLAS_N1, FRAC_N1_6M, FRAC_N1_3M, CFG_N1_6M, CFG_N1_3M)
    if MUESTREO_POR_SEMILLA_N1 or USAR_LAGS_EN_6M or MULTICLASE_N1_6M or any(x is not None for x in opciones):
        df_n1 = _scores_configurados(mes, fuente_corr, clases, spec, ms6, ms3)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporal = dest.with_suffix(".tmp")
        df_n1.rename_axis(cfg.ID_COL).reset_index().to_parquet(temporal, index=False)
        temporal.replace(dest)
        return df_n1

    rng6 = np.random.default_rng(7 + mes % 100)
    rng3 = np.random.default_rng(19 + mes % 100)
    tr6, tr3 = {}, {}

    for mt in necesarios:
        X_est = _foto_estatica(fuente_corr[mt], spec)
        c_ser = clases[mt].reindex(X_est.index)
        ok = c_ser.notna().to_numpy()
        y = c_ser.isin(POSITIVOS_NIVEL1).to_numpy(dtype="int8")
        conservar_bajas = c_ser.isin(["BAJA+1", "BAJA+2"]).to_numpy()
        if mt in ms6:
            k6 = ok & (conservar_bajas | (rng6.random(len(y)) < max(cfg.FRAC_CONTINUA_TRAIN, 0.15)))
            tr6[mt] = (X_est.iloc[k6], y[k6])
        if mt in ms3:
            k3 = ok & (conservar_bajas | (rng3.random(len(y)) < cfg.FRAC_CONTINUA_CORTO))
            tr3[mt] = (X_est.iloc[k3], y[k3])

    X_pred = _foto_estatica(fuente_corr[mes], spec)
    rk6, z6 = _fit_predict_n1(tr6, X_pred, ms6, cfg.RONDAS_NIVEL1, decay=0.88)
    rk3, z3 = _fit_predict_n1(tr3, X_pred, ms3, max(120, int(cfg.RONDAS_NIVEL1 * 0.85)), decay=0.90)

    df_n1 = pd.DataFrame(
        {
            "rank": rk6,
            "zlogit": z6,
            "srank": rk3,
            "szlogit": z3,
            "shock": (z3 - z6).astype("float32"),
        },
        index=X_pred.index,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    df_n1.reset_index().rename(columns={"index": cfg.ID_COL}).to_parquet(dest, index=False)
    return df_n1


def cargar_nivel1(meses: list[int]) -> dict[int, pd.DataFrame]:
    """Carga los scores Nivel 1 ya guardados en disco para los meses pedidos."""
    out = {}
    for m in sorted(set(int(x) for x in meses)):
        p = _ruta_n1(m)
        if p.exists():
            out[m] = pd.read_parquet(p).set_index(cfg.ID_COL)
    return out


def construir_features_stack(mes: int, idx: pd.Index) -> pd.DataFrame:
    """Arma las 39 features causales de trayectoria de riesgo (mes..mes-3)."""
    if not USAR_STACKING:
        return pd.DataFrame(index=idx)
    scores = cargar_nivel1([mes, mes_menos(mes, 1), mes_menos(mes, 2), mes_menos(mes, 3)])

    def get_col(m, col):
        if m not in scores:
            return np.full(len(idx), np.nan, dtype="float32")
        return scores[m].reindex(idx)[col].to_numpy("float32")

    out = {}
    for col in ("rank", "zlogit"):
        c0 = get_col(mes, col)
        c1 = get_col(mes_menos(mes, 1), col)
        c2 = get_col(mes_menos(mes, 2), col)
        c3 = get_col(mes_menos(mes, 3), col)
        mat = np.stack([c0, c1, c2, c3])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            avg3 = np.nanmean(mat[:3], axis=0).astype("float32")
            avg4 = np.nanmean(mat, axis=0).astype("float32")
            max4 = np.nanmax(mat, axis=0).astype("float32")
            min4 = np.nanmin(mat, axis=0).astype("float32")
        r4 = (max4 - min4).astype("float32")
        d1 = (c0 - c1).astype("float32")
        d1p = (c1 - c2).astype("float32")

        out[f"stk_{col}"] = c0
        out[f"stk_{col}_lag1"] = c1
        out[f"stk_{col}_lag2"] = c2
        out[f"stk_{col}_lag3"] = c3
        out[f"stk_{col}_delta1"] = d1
        out[f"stk_{col}_delta2"] = (c0 - c2).astype("float32")
        out[f"stk_{col}_delta3"] = (c0 - c3).astype("float32")
        out[f"stk_{col}_acel"] = (d1 - d1p).astype("float32")
        out[f"stk_{col}_avg3"] = avg3
        out[f"stk_{col}_avg4"] = avg4
        out[f"stk_{col}_diff_avg4"] = (c0 - avg4).astype("float32")
        out[f"stk_{col}_max4"] = max4
        out[f"stk_{col}_min4"] = min4
        out[f"stk_{col}_rango4"] = r4
        out[f"stk_{col}_pos_rango4"] = div_segura(c0 - min4, r4)
        out[f"stk_{col}_slope4"] = pendiente_4m(c0, c1, c2, c3)

    sr0, sz0 = get_col(mes, "srank"), get_col(mes, "szlogit")
    sz1, sz2, sz3 = get_col(mes_menos(mes, 1), "szlogit"), get_col(mes_menos(mes, 2), "szlogit"), get_col(mes_menos(mes, 3), "szlogit")
    sh0, sh1 = get_col(mes, "shock"), get_col(mes_menos(mes, 1), "shock")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sz_max4 = np.nanmax(np.stack([sz0, sz1, sz2, sz3]), axis=0).astype("float32")
    out["stk_short_rank"] = sr0
    out["stk_short_zlogit"] = sz0
    out["stk_short_zlogit_delta1"] = (sz0 - sz1).astype("float32")
    out["stk_short_zlogit_max4"] = sz_max4
    out["stk_shock"] = sh0
    out["stk_shock_lag1"] = sh1
    out["stk_shock_delta1"] = (sh0 - sh1).astype("float32")

    if MULTICLASE_N1_6M:
        out["stk_log_ratio_b2_b1"] = get_col(mes, "log_ratio_b2_b1")
    return pd.DataFrame(out, index=idx, dtype="float32")
