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
from src import modelos
from src.operacion import escribir_atomico, verificar_presupuesto
from src.features import features_dominio_mes, percentiles_mes, pendiente_4m, div_segura


def _ruta_n1(mes: int, carpeta=None) -> Path:
    return (carpeta or cfg.ESTADO_DIR / "nivel1") / f"{int(mes)}.parquet"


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
    preds, boosters = [], []
    for s in cfg.SEMILLAS_NIVEL1:
        verificar_presupuesto()
        Xs, ys, ws = [], [], []
        for i, mt in enumerate(meses_tr):
            Xm, ym = tr_dict[mt]
            Xs.append(Xm)
            ys.append(ym)
            ws.append(np.full(len(ym), decay ** (len(meses_tr) - 1 - i), dtype="float32"))
        dtr = lgb.Dataset(pd.concat(Xs), label=np.concatenate(ys), weight=np.concatenate(ws))
        bst = lgb.train({**params, "seed": s}, dtr, num_boost_round=rondas, callbacks=[verificar_presupuesto])
        boosters.append(bst)
        preds.append(bst.predict(X_pred, num_threads=cfg.NUM_HILOS))
    p = np.mean(preds, axis=0)
    lg = _logit(p)
    zlg = ((lg - np.mean(lg)) / max(float(np.std(lg)), 1e-6)).astype("float32")
    rk = pd.Series(p, index=X_pred.index).rank(pct=True).astype("float32").to_numpy()
    return rk, zlg, modelos.ModeloLGB("n1", boosters, list(X_pred.columns), 1.0, max(meses_tr), meses_tr)


def asegurar_nivel1_mes(
    mes: int,
    fuente_corr: dict[int, pd.DataFrame],
    clases: dict[int, pd.Series],
    spec: dict,
    meses_excluidos: set[int],
    forzar: bool = False,
    df_pred: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Garantiza que exista `estado/nivel1/<mes>.parquet` generado estrictamente
    out-of-time (usando SOLO meses <= mes - GAP). Si ya existe, lo lee de disco."""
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

    rng6 = np.random.default_rng(7 + mes % 100)
    rng3 = np.random.default_rng(19 + mes % 100)
    tr6, tr3 = {}, {}

    for mt in necesarios:
        X_est = _foto_estatica(fuente_corr[mt], spec)
        c_ser = clases[mt].reindex(X_est.index)
        ok = c_ser.notna().to_numpy()
        y = c_ser.isin(["BAJA+1", "BAJA+2"]).to_numpy().astype("int8")
        if mt in ms6:
            k6 = ok & ((y == 1) | (rng6.random(len(y)) < max(cfg.FRAC_CONTINUA_TRAIN, 0.15)))
            tr6[mt] = (X_est.iloc[k6], y[k6])
        if mt in ms3:
            k3 = ok & ((y == 1) | (rng3.random(len(y)) < cfg.FRAC_CONTINUA_CORTO))
            tr3[mt] = (X_est.iloc[k3], y[k3])

    X_pred = _foto_estatica(df_pred if df_pred is not None else fuente_corr[mes], spec)
    recuperacion = None
    carpeta = cfg.ESTADO_DIR / "nivel1_modelos"
    try:
        rk6, z6, mod6 = _fit_predict_n1(tr6, X_pred, ms6, cfg.RONDAS_NIVEL1, decay=0.88)
        rk3, z3, mod3 = _fit_predict_n1(tr3, X_pred, ms3, max(1, int(cfg.RONDAS_NIVEL1 * 0.85)), decay=0.90)
    except (TimeoutError, ValueError, lgb.basic.LightGBMError, MemoryError) as e:
        # Ambos modelos se recuperan juntos; nunca mezclar una rama nueva con otra fallida.
        if mes <= cfg.TRAIN_INICIAL_HASTA:
            raise
        mod6 = modelos.cargar_modelo("n1_largo", carpeta)
        mod3 = modelos.cargar_modelo("n1_corto", carpeta)
        if max(mod6.train_hasta, mod3.train_hasta) > limite:
            raise ValueError("El auxiliar de respaldo mira meses futuros.") from e
        rk6, z6 = transformar_senales(mod6.predecir(X_pred))
        rk3, z3 = transformar_senales(mod3.predecir(X_pred))
        recuperacion = f"Nivel 1: se usó el último par válido. {type(e).__name__}: {e}"
    else:
        mod6.nombre, mod3.nombre = "n1_largo", "n1_corto"
        modelos.guardar_modelo(mod6, carpeta)
        modelos.guardar_modelo(mod3, carpeta)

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
    escribir_atomico(dest, lambda p: df_n1.reset_index().rename(columns={"index": cfg.ID_COL}).to_parquet(p, index=False))
    df_n1.attrs["recuperacion"] = recuperacion
    df_n1.attrs["train_hasta"] = max(mod6.train_hasta, mod3.train_hasta)
    return df_n1


def cargar_nivel1(meses: list[int], carpeta=None) -> dict[int, pd.DataFrame]:
    """Carga los scores Nivel 1 ya guardados en disco para los meses pedidos."""
    out = {}
    for m in sorted(set(int(x) for x in meses)):
        p = _ruta_n1(m, carpeta)
        if p.exists():
            out[m] = pd.read_parquet(p).set_index(cfg.ID_COL)
    return out


def construir_features_stack(mes: int, idx: pd.Index, carpeta=None) -> pd.DataFrame:
    """Arma las 39 features causales de trayectoria de riesgo (mes..mes-3)."""
    scores = cargar_nivel1([mes, mes_menos(mes, 1), mes_menos(mes, 2), mes_menos(mes, 3)], carpeta)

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

    return pd.DataFrame(out, index=idx, dtype="float32")


def transformar_senales(p):
    lg = _logit(p)
    z = ((lg - np.mean(lg)) / max(float(np.std(lg)), 1e-6)).astype("float32")
    return pd.Series(p).rank(pct=True).to_numpy("float32"), z


def puntuar_congelado(mes, fuente_corr, spec, df_pred=None):
    """Auxiliares fijos al corte inicial. Historia independiente desde producción."""
    carpeta = cfg.ESTADO_DIR / "congelado"
    X = _foto_estatica(df_pred if df_pred is not None else fuente_corr[mes], spec)
    largo = modelos.cargar_modelo("n1_largo", carpeta)
    corto = modelos.cargar_modelo("n1_corto", carpeta)
    limite = mes_menos(cfg.TRAIN_INICIAL_HASTA, cfg.GAP_CLASE)
    if max(largo.train_hasta, corto.train_hasta) > limite:
        raise ValueError("El comparador congelado no respeta el corte de 2019.")
    rk, z = transformar_senales(largo.predecir(X))
    srk, sz = transformar_senales(corto.predecir(X))
    senales = pd.DataFrame(dict(rank=rk, zlogit=z, srank=srk, szlogit=sz, shock=sz-z), index=X.index)
    dest = _ruta_n1(mes, cfg.ESTADO_DIR / "nivel1_congelado")
    escribir_atomico(dest, lambda p: senales.reset_index().to_parquet(p, index=False))
    return construir_features_stack(mes, X.index, cfg.ESTADO_DIR / "nivel1_congelado")
