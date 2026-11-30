"""
================================================================================
MODULO: features.py — Feature engineering 100% causal y tolerante a esquema
================================================================================
Que hace:
  Arma todas las variables de un mes `mes` mirando UNICAMENTE `mes`, `mes-1`,
  `mes-2` y `mes-3` (cero leak del futuro):
    1) Base (crudas corregidas, fechas normalizadas).
    2) Historia 3 meses (lags 1-2, deltas 1-2, ratios, avg3, max3, min3).
    3) Percentiles intracorte del mes (-100..100 con cero fijo) + lag1 y delta1.
    4) Dominio bancario del mes (tarjetas Visa+Master combinadas, digital vs
       sucursal, actividad de cartera, ratios cliente).
    5) Curadas 4 meses sobre TOP_VARS_CURADAS_4M (lag3, max4, min4, rango4,
       pos_rango4, pendiente lineal slope4 tolerante a NaN, ratio_avg4, zscore4,
       desvio_tend4).

Seguridad en clase:
  - Si un archivo mensual llega con columnas faltantes o nuevas, `alinear_columnas`
    garantiza que cada modelo reciba EXACTAMENTE las columnas que espera (creando
    NaN si faltara alguna e ignorando extras).

Si queres agregar una feature nueva:
  - Del mes actual -> agregala en `features_dominio_mes()`.
  - Historica de 4 meses -> agrega el nombre de la variable en `TOP_VARS_CURADAS_4M`
    en `config.py`.
================================================================================
"""
import warnings
import numpy as np
import pandas as pd
import config as cfg
from src.datos import mes_menos
from src.calidad import ATR_COLUMNAS_FFILL, columnas_fecha


def definir_spec(columnas: list[str]) -> dict:
    """Define el catalogo de columnas base, magnitudes, montos y fechas a partir de 2019."""
    base = [c for c in columnas if c not in (cfg.ID_COL, cfg.MES_COL, cfg.CLASE_COL)]
    excluir_mag = {"cliente_edad", "cliente_antiguedad", "cliente_vip", "cdescubierto_preacordado"}
    mag = [c for c in base if c and c[0] in "mc" and not c.startswith(("Visa_", "Master_")) and c not in excluir_mag]
    montos = [c for c in mag if c.startswith("m")]
    fechas = columnas_fecha(base)
    return dict(base=base, mag=mag, montos=montos, fechas=fechas)


def div_segura(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Division vectorizada que devuelve NaN si el denominador es 0 o NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((b == 0) | np.isnan(b), np.nan, a / b).astype("float32")


def _suma_nan(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    presentes = [c for c in cols if c in df.columns]
    if not presentes:
        return np.full(len(df), np.nan, dtype="float32")
    arr = df[presentes].to_numpy("float32")
    todo_nan = np.all(np.isnan(arr), axis=1)
    s = np.nansum(arr, axis=1).astype("float32")
    s[todo_nan] = np.nan
    return s


def pendiente_4m(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> np.ndarray:
    """Pendiente lineal exacta en ventana de 4 meses (t-3, t-2, t-1, t), tolerante a NaN."""
    y = np.stack([c3, c2, c1, c0], axis=0).astype("float64")
    x = np.array([0.0, 1.0, 2.0, 3.0], dtype="float64")[:, None]
    m = ~np.isnan(y)
    cnt = m.sum(axis=0)
    y0 = np.where(m, y, 0.0)
    sx = (m * x).sum(axis=0)
    sy = y0.sum(axis=0)
    sxx = (m * (x * x)).sum(axis=0)
    sxy = (y0 * x).sum(axis=0)
    denom = cnt * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        sl = np.where((cnt >= 2) & (denom > 1e-12), (cnt * sxy - sx * sy) / denom, np.nan)
    return sl.astype("float32")


def percentiles_mes(df_mes: pd.DataFrame, cols_montos: list[str]) -> pd.DataFrame:
    """Percentil intracorte (-100..100 con cero fijo) de los montos dentro del propio mes."""
    presentes = [c for c in cols_montos if c in df_mes.columns]
    d = df_mes[presentes]
    pos = d.where(d > 0).rank(pct=True).fillna(0)
    neg = (-d).where(d < 0).rank(pct=True).fillna(0)
    return (100.0 * (pos - neg)).where(d.notna()).astype("float32")


USAR_NULOS_ACTIVAS = False


def _nulos_activas(df_mes, base, df_anterior=None, incluir_delta=False):
    """Compara faltantes por cliente usando solo variables con datos en cada foto."""
    actuales = df_mes[[c for c in base if c in df_mes.columns]].isna()
    activas = actuales.columns[~actuales.all(axis=0)]
    salida = {"dom_frac_nulos_activas": actuales[activas].mean(axis=1)}
    if incluir_delta:
        delta = pd.Series(np.nan, index=df_mes.index, dtype="float32")
        if df_anterior is not None and len(activas):
            compartidas = [c for c in activas if c in df_anterior.columns]
            previos = df_anterior[compartidas].isna()
            comunes = previos.columns[~previos.all(axis=0)]
            if len(comunes):
                # El reindexado de fracciones conserva NaN para clientes nuevos.
                fraccion_previa = previos[comunes].mean(axis=1).reindex(df_mes.index)
                delta = actuales[comunes].mean(axis=1) - fraccion_previa
        salida["dom_delta_frac_nulos_activas"] = delta
    return salida


def features_dominio_mes(df_mes: pd.DataFrame, spec: dict, *,
                         df_anterior: pd.DataFrame | None = None,
                         incluir_delta: bool = False) -> pd.DataFrame:
    """Features de negocio de t y, cuando se pide, cambio de faltantes contra t-1."""
    idx = df_mes.index
    out = {}

    # 1) Tarjetas Visa + Master combinadas
    lim = _suma_nan(df_mes, ["Visa_mlimitecompra", "Master_mlimitecompra"])
    cons = _suma_nan(df_mes, ["mtarjeta_visa_consumo", "mtarjeta_master_consumo"])
    cons_res = _suma_nan(df_mes, ["Visa_mconsumototal", "Master_mconsumototal"])
    saldo_tc = _suma_nan(df_mes, ["Visa_msaldototal", "Master_msaldototal"])
    pagos_tc = _suma_nan(df_mes, ["Visa_mpagospesos", "Master_mpagospesos"])
    pagomin_tc = _suma_nan(df_mes, ["Visa_mpagominimo", "Master_mpagominimo"])
    ccons_tc = _suma_nan(df_mes, ["ctarjeta_visa_transacciones", "ctarjeta_master_transacciones"])

    mora_cols = [c for c in ("Visa_delinquency", "Master_delinquency") if c in df_mes.columns]
    if mora_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mora_tc = np.nanmax(df_mes[mora_cols].to_numpy("float32"), axis=1).astype("float32")
    else:
        mora_tc = np.full(len(df_mes), np.nan, dtype="float32")

    out["dom_tc_limite_total"] = lim
    out["dom_tc_consumo_total"] = cons
    out["dom_tc_consumo_resumen"] = cons_res
    out["dom_tc_saldo_total"] = saldo_tc
    out["dom_tc_pagos_total"] = pagos_tc
    out["dom_tc_pagomin_total"] = pagomin_tc
    out["dom_tc_cconsumos_total"] = ccons_tc
    out["dom_tc_utilizacion"] = div_segura(cons, lim)
    out["dom_tc_saldo_sobre_lim"] = div_segura(saldo_tc, lim)
    out["dom_tc_pago_sobre_saldo"] = div_segura(pagos_tc, np.abs(saldo_tc))
    out["dom_tc_pago_sobre_min"] = div_segura(pagos_tc, np.abs(pagomin_tc))
    out["dom_tc_mora_max"] = mora_tc

    # 2) Actividad digital vs sucursal / ATM
    trx_dig = _suma_nan(df_mes, ["chomebanking_transacciones", "cmobile_app_trx"])
    trx_fis = _suma_nan(df_mes, ["ccajas_transacciones", "catm_trx", "catm_trx_other"])
    out["dom_trx_digital"] = trx_dig
    out["dom_trx_fisica"] = trx_fis
    out["dom_ratio_digital"] = div_segura(trx_dig, trx_dig + trx_fis)

    # 3) Salud / actividad general de cartera
    montos = [c for c in spec["montos"] if c in df_mes.columns]
    if montos:
        M = df_mes[montos].to_numpy("float32")
        out["dom_n_montos_cero"] = (M == 0).sum(axis=1).astype("float32")
        out["dom_n_montos_pos"] = (M > 0).sum(axis=1).astype("float32")
        out["dom_n_montos_neg"] = (M < 0).sum(axis=1).astype("float32")
    base = [c for c in spec["base"] if c in df_mes.columns]
    if USAR_NULOS_ACTIVAS:
        out.update(_nulos_activas(df_mes, base, df_anterior, incluir_delta))
    elif base:
        out["dom_n_nulos_fila"] = df_mes[base].isna().sum(axis=1).astype("float32").to_numpy()

    # 4) Ratios clave de cliente
    def _col(c):
        return df_mes[c].to_numpy("float32") if c in df_mes.columns else np.full(len(df_mes), np.nan, dtype="float32")

    out["dom_payroll_sobre_saldo"] = div_segura(_col("mpayroll"), np.abs(_col("mcuentas_saldo")) + 1.0)
    out["dom_rent_sobre_comis"] = div_segura(_col("mrentabilidad"), np.abs(_col("mcomisiones")) + 1.0)
    out["dom_ca_sobre_saldo"] = div_segura(_col("mcaja_ahorro"), np.abs(_col("mcuentas_saldo")) + 1.0)
    out["dom_trx_por_prod"] = div_segura(_col("ctrx_quarter"), _col("cproductos"))

    return pd.DataFrame(out, index=idx, dtype="float32")


def features_curadas_4m(fuente: dict[int, pd.DataFrame], spec: dict, mes: int) -> pd.DataFrame:
    """Features historicas curadas de 4 meses (mes..mes-3) sobre TOP_VARS_CURADAS_4M."""
    cur = fuente[mes]
    idx = cur.index
    cols = [c for c in cfg.TOP_VARS_CURADAS_4M if c in cur.columns]
    if not cols:
        cols = [c for c in spec["mag"] if c in cur.columns][:12]

    def _arr(k):
        f = fuente.get(mes_menos(mes, k))
        if f is None:
            return np.full((len(idx), len(cols)), np.nan, dtype="float32")
        return f.reindex(idx).reindex(columns=cols).to_numpy("float32")

    a0, a1, a2, a3 = cur[cols].to_numpy("float32"), _arr(1), _arr(2), _arr(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st = np.stack([a0, a1, a2, a3], axis=0)
        avg4 = np.nanmean(st, axis=0).astype("float32")
        std4 = np.nanstd(st, axis=0).astype("float32")
        max4 = np.nanmax(st, axis=0).astype("float32")
        min4 = np.nanmin(st, axis=0).astype("float32")

    out = {}
    for i, col in enumerate(cols):
        c0, c1, c2, c3 = a0[:, i], a1[:, i], a2[:, i], a3[:, i]
        r4 = (max4[:, i] - min4[:, i]).astype("float32")
        sl4 = pendiente_4m(c0, c1, c2, c3)
        out[f"cur_{col}_lag3"] = c3
        out[f"cur_{col}_max4"] = max4[:, i]
        out[f"cur_{col}_min4"] = min4[:, i]
        out[f"cur_{col}_rango4"] = r4
        out[f"cur_{col}_pos_rango4"] = div_segura(c0 - min4[:, i], r4)
        out[f"cur_{col}_slope4"] = sl4
        out[f"cur_{col}_ratio_avg4"] = div_segura(c0, avg4[:, i])
        out[f"cur_{col}_zscore4"] = div_segura(c0 - avg4[:, i], std4[:, i])
        out[f"cur_{col}_desvio_tend4"] = (c0 - (avg4[:, i] + 1.5 * sl4)).astype("float32")

    return pd.DataFrame(out, index=idx, dtype="float32")



def _sin_niveles_rellenados(foto, columnas):
    """En una foto observada, una columna servida desde el pasado sigue faltante."""
    faltantes = {c: np.float32(np.nan) for c in columnas if c in foto.columns}
    return foto.assign(**faltantes) if faltantes else foto


def construir_features_mes(fuente: dict[int, pd.DataFrame], spec: dict, mes: int, cache_pct: dict | None = None) -> pd.DataFrame:
    """Construye la matriz completa de features (sin stacking) para un mes `mes`."""
    cur = fuente[mes]
    idx = cur.index
    mag = spec["mag"]

    # 1) Base
    X_base = cur.reindex(columns=spec["base"]).astype("float32")

    # 2) Historia 3 meses (estrategia B/C). Las variaciones usan observaciones,
    # no niveles que se sirvieron desde una foto anterior.
    meses_hist = [mes_menos(mes, k) for k in range(4)]
    observada = {
        m: _sin_niveles_rellenados(fuente[m], fuente[m].attrs.get(ATR_COLUMNAS_FFILL, ()))
        for m in meses_hist if m in fuente
    }
    f1, f2 = (observada.get(m) for m in meses_hist[1:3])
    cols_rellenadas = cur.attrs.get(ATR_COLUMNAS_FFILL, ())
    c0 = _sin_niveles_rellenados(X_base[mag], cols_rellenadas).to_numpy("float32")
    l1 = np.full_like(c0, np.nan) if f1 is None else f1.reindex(idx).reindex(columns=mag).to_numpy("float32")
    l2 = np.full_like(c0, np.nan) if f2 is None else f2.reindex(idx).reindex(columns=mag).to_numpy("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.stack([c0, l1, l2], axis=0)
        avg3 = np.nanmean(v, axis=0).astype("float32")
        max3 = np.nanmax(v, axis=0).astype("float32")
        min3 = np.nanmin(v, axis=0).astype("float32")

    h3 = {}
    for i, col in enumerate(mag):
        h3[f"{col}_lag1"] = l1[:, i]
        h3[f"{col}_lag2"] = l2[:, i]
        h3[f"{col}_delta1"] = c0[:, i] - l1[:, i]
        h3[f"{col}_delta2"] = c0[:, i] - l2[:, i]
        h3[f"{col}_ratiolag1"] = div_segura(c0[:, i], l1[:, i])
        h3[f"{col}_avg3"] = avg3[:, i]
        h3[f"{col}_ratioavg3"] = div_segura(c0[:, i], avg3[:, i])
        h3[f"{col}_max3"] = max3[:, i]
        h3[f"{col}_min3"] = min3[:, i]
        h3[f"{col}_ratiomax3"] = div_segura(c0[:, i], max3[:, i])
    X_h3 = pd.DataFrame(h3, index=idx, dtype="float32")

    # 3) Percentiles intracorte del mes (inmune a inflacion)
    def _pct(m_):
        if cache_pct is not None and m_ in cache_pct:
            return cache_pct[m_]
        p_ = percentiles_mes(fuente[m_], spec["montos"])
        if cache_pct is not None:
            cache_pct[m_] = p_
        return p_

    p0 = _pct(mes)
    m1 = mes_menos(mes, 1)
    if m1 in fuente:
        p1 = _sin_niveles_rellenados(_pct(m1).reindex(idx), fuente[m1].attrs.get(ATR_COLUMNAS_FFILL, ()))
    else:
        p1 = pd.DataFrame(np.nan, index=idx, columns=p0.columns, dtype="float32")
    p0_observado = _sin_niveles_rellenados(p0, cols_rellenadas)
    X_pct = pd.concat([p0.add_prefix("pct_"), (p0_observado - p1.values).add_prefix("pctdelta1_"),
                       p1.add_prefix("pctlag1_")], axis=1).astype("float32")

    # 4) Dominio bancario + 5) Curadas 4 meses
    X_dom = features_dominio_mes(X_base, spec, df_anterior=f1, incluir_delta=True)
    X_cur = features_curadas_4m(observada, spec, mes)
    if cols_rellenadas:
        X_cur = _sin_niveles_rellenados(X_cur, (f"cur_{c}_slope4" for c in cols_rellenadas))

    return pd.concat([X_base, X_h3, X_pct, X_dom, X_cur], axis=1)


def alinear_columnas(X: pd.DataFrame, cols_esperadas: list[str]) -> pd.DataFrame:
    """Garantiza que X tenga EXACTAMENTE las columnas esperadas por un modelo (en orden).
    Si falta alguna columna (ej. archivo incompleto), la crea en NaN sin romper."""
    return X.reindex(columns=cols_esperadas).astype("float32")
