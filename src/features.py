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
from src.calidad import columnas_fecha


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


def features_dominio_mes(df_mes: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Features de negocio del propio mes t (sin lags). Si falta alguna columna, produce NaN sin fallar."""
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
    if base:
        out["dom_n_nulos_fila"] = df_mes[base].isna().sum(axis=1).astype("float32").to_numpy()

    # 4) Ratios clave de cliente
    def _col(c):
        return df_mes[c].to_numpy("float32") if c in df_mes.columns else np.full(len(df_mes), np.nan, dtype="float32")

    out["dom_payroll_sobre_saldo"] = div_segura(_col("mpayroll"), np.abs(_col("mcuentas_saldo")) + 1.0)
    out["dom_rent_sobre_comis"] = div_segura(_col("mrentabilidad"), np.abs(_col("mcomisiones")) + 1.0)
    out["dom_ca_sobre_saldo"] = div_segura(_col("mcaja_ahorro"), np.abs(_col("mcuentas_saldo")) + 1.0)
    out["dom_trx_por_prod"] = div_segura(_col("ctrx_quarter"), _col("cproductos"))

    return pd.DataFrame(out, index=idx, dtype="float32")


def features_curadas_4m(
    fuente: dict[int, pd.DataFrame],
    spec: dict,
    mes: int,
    cols_ffill: set[str] | frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Features historicas curadas de 4 meses (mes..mes-3) sobre TOP_VARS_CURADAS_4M.
    Si una variable esta en `cols_ffill` (contingencia solo-estado), usa los valores
    reales observados (`fuente[mes]` en NaN) para min4/max4/rango4 y deja en NaN las
    variaciones/posiciones dependientes del valor actual rellenado."""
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

    nan_col = np.full(len(idx), np.nan, dtype="float32")
    out = {}
    for i, col in enumerate(cols):
        c0, c1, c2, c3 = a0[:, i], a1[:, i], a2[:, i], a3[:, i]
        r4 = (max4[:, i] - min4[:, i]).astype("float32")
        out[f"cur_{col}_lag3"] = c3
        out[f"cur_{col}_max4"] = max4[:, i]
        out[f"cur_{col}_min4"] = min4[:, i]
        out[f"cur_{col}_rango4"] = r4
        if col in cols_ffill:
            out[f"cur_{col}_pos_rango4"] = nan_col.copy()
            out[f"cur_{col}_slope4"] = nan_col.copy()
            out[f"cur_{col}_ratio_avg4"] = nan_col.copy()
            out[f"cur_{col}_zscore4"] = nan_col.copy()
            out[f"cur_{col}_desvio_tend4"] = nan_col.copy()
        else:
            sl4 = pendiente_4m(c0, c1, c2, c3)
            out[f"cur_{col}_pos_rango4"] = div_segura(c0 - min4[:, i], r4)
            out[f"cur_{col}_slope4"] = sl4
            out[f"cur_{col}_ratio_avg4"] = div_segura(c0, avg4[:, i])
            out[f"cur_{col}_zscore4"] = div_segura(c0 - avg4[:, i], std4[:, i])
            out[f"cur_{col}_desvio_tend4"] = (c0 - (avg4[:, i] + 1.5 * sl4)).astype("float32")

    return pd.DataFrame(out, index=idx, dtype="float32")


def construir_features_mes(
    fuente: dict[int, pd.DataFrame],
    spec: dict,
    mes: int,
    cache_pct: dict | None = None,
    df_estado: pd.DataFrame | None = None,
    cols_ffill: set[str] | frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Construye la matriz completa de features (sin stacking) para un mes `mes`.
    Si se pasan `df_estado` y `cols_ffill` (contingencia forward fill solo de estado para
    meses con >= FFILL_SOLO_ESTADO_MIN_ROTAS):
      - Recupera NIVELES (base, dominio del mes y percentiles `pct_*`) desde `df_estado`.
      - Conserva lags/agregados sobre valores observados (`fuente`) y deja en NaN todas las
        variaciones afectadas (`delta1/2`, `ratiolag1`, `ratioavg3`, `ratiomax3`, `pctdelta1_*`,
        y tendencias/posiciones curadas 4m) para no fabricar cambios falsos."""
    cur_real = fuente[mes]
    cur_est = df_estado if df_estado is not None else cur_real
    ff_set = frozenset(cols_ffill) if cols_ffill else frozenset()
    idx = cur_real.index
    mag = spec["mag"]

    # 1) Base (niveles: usa df_estado si hay contingencia solo-estado)
    X_base = cur_est.reindex(columns=spec["base"]).astype("float32")

    # 2) Historia 3 meses (usa valores reales observados; variaciones de cols_ffill quedan NaN)
    f1, f2 = fuente.get(mes_menos(mes, 1)), fuente.get(mes_menos(mes, 2))
    c0_real = cur_real.reindex(columns=mag).to_numpy("float32")
    l1 = np.full_like(c0_real, np.nan) if f1 is None else f1.reindex(idx).reindex(columns=mag).to_numpy("float32")
    l2 = np.full_like(c0_real, np.nan) if f2 is None else f2.reindex(idx).reindex(columns=mag).to_numpy("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.stack([c0_real, l1, l2], axis=0)
        avg3 = np.nanmean(v, axis=0).astype("float32")
        max3 = np.nanmax(v, axis=0).astype("float32")
        min3 = np.nanmin(v, axis=0).astype("float32")

    nan_col = np.full(len(idx), np.nan, dtype="float32")
    h3 = {}
    for i, col in enumerate(mag):
        h3[f"{col}_lag1"] = l1[:, i]
        h3[f"{col}_lag2"] = l2[:, i]
        h3[f"{col}_avg3"] = avg3[:, i]
        h3[f"{col}_max3"] = max3[:, i]
        h3[f"{col}_min3"] = min3[:, i]
        if col in ff_set:
            h3[f"{col}_delta1"] = nan_col.copy()
            h3[f"{col}_delta2"] = nan_col.copy()
            h3[f"{col}_ratiolag1"] = nan_col.copy()
            h3[f"{col}_ratioavg3"] = nan_col.copy()
            h3[f"{col}_ratiomax3"] = nan_col.copy()
        else:
            h3[f"{col}_delta1"] = c0_real[:, i] - l1[:, i]
            h3[f"{col}_delta2"] = c0_real[:, i] - l2[:, i]
            h3[f"{col}_ratiolag1"] = div_segura(c0_real[:, i], l1[:, i])
            h3[f"{col}_ratioavg3"] = div_segura(c0_real[:, i], avg3[:, i])
            h3[f"{col}_ratiomax3"] = div_segura(c0_real[:, i], max3[:, i])
    # Mantener orden exacto de columnas del esquema original
    h3_ord = {}
    for col in mag:
        for suf in ("lag1", "lag2", "delta1", "delta2", "ratiolag1", "avg3", "ratioavg3", "max3", "min3", "ratiomax3"):
            h3_ord[f"{col}_{suf}"] = h3[f"{col}_{suf}"]
    X_h3 = pd.DataFrame(h3_ord, index=idx, dtype="float32")

    # 3) Percentiles intracorte del mes (niveles pct_* desde df_estado; pctdelta1_* en NaN si col in ff_set)
    def _pct(m_):
        if cache_pct is not None and m_ in cache_pct:
            return cache_pct[m_]
        p_ = percentiles_mes(fuente[m_], spec["montos"])
        if cache_pct is not None:
            cache_pct[m_] = p_
        return p_

    p0 = percentiles_mes(cur_est, spec["montos"]) if df_estado is not None else _pct(mes)
    m1 = mes_menos(mes, 1)
    if m1 in fuente:
        p1 = _pct(m1).reindex(idx)
    else:
        p1 = pd.DataFrame(np.nan, index=idx, columns=p0.columns, dtype="float32")
    pdelta1 = (p0 - p1.values)
    if ff_set:
        for col in pdelta1.columns:
            if col in ff_set:
                pdelta1[col] = np.nan
    X_pct = pd.concat([p0.add_prefix("pct_"), pdelta1.add_prefix("pctdelta1_"), p1.add_prefix("pctlag1_")], axis=1).astype("float32")

    # 4) Dominio bancario (sobre niveles X_base) + 5) Curadas 4 meses
    X_dom = features_dominio_mes(X_base, spec)
    X_cur = features_curadas_4m(fuente, spec, mes, cols_ffill=ff_set)

    return pd.concat([X_base, X_h3, X_pct, X_dom, X_cur], axis=1)


def alinear_columnas(X: pd.DataFrame, cols_esperadas: list[str]) -> pd.DataFrame:
    """Garantiza que X tenga EXACTAMENTE las columnas esperadas por un modelo (en orden).
    Si falta alguna columna (ej. archivo incompleto), la crea en NaN sin romper."""
    return X.reindex(columns=cols_esperadas).astype("float32")


# ------------------------------------------------------------------------------
# Defensa quirurgica ante drift para Modelo 2 (100% causal: solo mira X)
# ------------------------------------------------------------------------------
def _psi_10bins(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 200 or len(cur) < 200:
        return 0.0
    qs = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, 11)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    p = np.histogram(ref, bins=qs)[0].astype("float64")
    q = np.histogram(cur, bins=qs)[0].astype("float64")
    p = np.clip(p / max(p.sum(), 1.0), 1e-4, 1.0)
    q = np.clip(q / max(q.sum(), 1.0), 1e-4, 1.0)
    return float(np.sum((q - p) * np.log(q / p)))


def _origen_variable_fe(col: str, originales: set[str]):
    """Identifica la variable cruda de origen de una columna generada en features.py."""
    if col in originales:
        return col
    if col.startswith(("stk_", "dom_", "dpct_")):
        return None
    for prefijo in ("cur_", "pctdelta1_", "pctlag1_", "pct_"):
        if col.startswith(prefijo):
            col = col[len(prefijo):]
            break
    if col in originales:
        return col
    sufijos = (
        "_pos_rango4", "_ratio_avg4", "_desvio_tend4", "_ratiolag1",
        "_ratioavg3", "_ratiomax3", "_delta1", "_delta2", "_delta3",
        "_lag1", "_lag2", "_lag3", "_avg3", "_avg4", "_max3",
        "_max4", "_min3", "_min4", "_rango4", "_slope4", "_zscore4",
    )
    for sufijo in sufijos:
        if col.endswith(sufijo) and col[:-len(sufijo)] in originales:
            return col[:-len(sufijo)]
    return None


def detectar_vars_drift_m2(
    fuente_corr: dict[int, pd.DataFrame],
    meses_tr: list[int],
    mes_te: int,
    base_vars: list[str],
    umbral_psi: float = 0.50,
) -> list[tuple[str, float]]:
    """Detecta variables con quiebre de distribucion en mes_te vs ventana de train (cero target)."""
    if not meses_tr or mes_te not in fuente_corr:
        return []
    df_te = fuente_corr[mes_te]
    muestras = [
        fuente_corr[m].sample(min(4000, len(fuente_corr[m])), random_state=int(m))
        for m in meses_tr[-6:] if m in fuente_corr
    ]
    if not muestras:
        return []
    df_ref = pd.concat(muestras, axis=0)
    drifted = []
    for v in base_vars:
        if v not in df_te.columns or v not in df_ref.columns:
            continue
        psi = _psi_10bins(
            pd.to_numeric(df_ref[v], errors="coerce").to_numpy("float64"),
            pd.to_numeric(df_te[v], errors="coerce").to_numpy("float64"),
        )
        if psi > umbral_psi:
            drifted.append((v, round(psi, 3)))
    drifted.sort(key=lambda x: -x[1])
    return drifted


def construir_bloque_pct_drift(
    fuente_corr: dict[int, pd.DataFrame],
    vars_drift: list[str],
    mes: int,
    idx: pd.Index,
    cache_pct_extra: dict | None = None,
) -> pd.DataFrame:
    """Construye trayectoria completa en percentiles intracorte (-100..100, cero fijo)
    para las variables con drift: dpct, lag1..3, delta1..3, avg3 y slope4 (100% causal)."""
    if not vars_drift:
        return pd.DataFrame(index=idx, dtype="float32")
    vars_ok = [v for v in vars_drift if v in fuente_corr[mes].columns]
    if not vars_ok:
        return pd.DataFrame(index=idx, dtype="float32")

    def _pct_vars(m_):
        clave = (int(m_), tuple(vars_ok))
        if cache_pct_extra is not None and clave in cache_pct_extra:
            return cache_pct_extra[clave]
        if m_ not in fuente_corr:
            return None
        p_ = percentiles_mes(fuente_corr[m_], vars_ok)
        if cache_pct_extra is not None:
            cache_pct_extra[clave] = p_
        return p_

    def _arr(k: int) -> np.ndarray:
        pk = _pct_vars(mes_menos(mes, k))
        if pk is None:
            return np.full((len(idx), len(vars_ok)), np.nan, dtype="float32")
        return pk.reindex(idx).reindex(columns=vars_ok).to_numpy("float32")

    p0, p1, p2, p3 = _arr(0), _arr(1), _arr(2), _arr(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        avg3 = np.nanmean(np.stack([p0, p1, p2], axis=0), axis=0).astype("float32")

    out = {}
    for i, v in enumerate(vars_ok):
        c0, c1, c2, c3 = p0[:, i], p1[:, i], p2[:, i], p3[:, i]
        out[f"dpct_{v}"] = c0
        out[f"dpct_{v}_lag1"] = c1
        out[f"dpct_{v}_lag2"] = c2
        out[f"dpct_{v}_lag3"] = c3
        out[f"dpct_{v}_delta1"] = (c0 - c1).astype("float32")
        out[f"dpct_{v}_delta2"] = (c0 - c2).astype("float32")
        out[f"dpct_{v}_delta3"] = (c0 - c3).astype("float32")
        out[f"dpct_{v}_avg3"] = avg3[:, i]
        out[f"dpct_{v}_slope4"] = pendiente_4m(c0, c1, c2, c3)
    return pd.DataFrame(out, index=idx, dtype="float32")


def preparar_matriz_m2(
    X_fe: pd.DataFrame,
    fuente_corr: dict[int, pd.DataFrame],
    mes: int,
    drifted_vars: list[str],
    orig_set: set[str],
    cache_pct_extra: dict | None = None,
) -> pd.DataFrame:
    """Para el Modelo 2: saca crudas/derivadas de escala de `drifted_vars` (conserva `pct_*`)
    y agrega su trayectoria completa en percentiles `dpct_*` (lag1..3, delta1..3, avg3, slope4)."""
    if not drifted_vars:
        return X_fe
    dset = set(drifted_vars)
    kept = []
    for c in X_fe.columns:
        if c.startswith(("pct_", "pctlag1_", "pctdelta1_", "dpct_")):
            kept.append(c)
            continue
        base = _origen_variable_fe(c, orig_set)
        if base is not None and base in dset:
            continue
        kept.append(c)
    bloque = construir_bloque_pct_drift(fuente_corr, drifted_vars, mes, X_fe.index, cache_pct_extra)
    if bloque.empty:
        return X_fe[kept]
    return pd.concat([X_fe[kept], bloque], axis=1).astype("float32")
