"""
================================================================================
MODULO: marketing.py — Clustering TreeSHAP bancario + mapa UMAP/t-SNE + fichas
================================================================================
Agrupa a los clientes estimulados del mes (`enviar == 1`) según sus aportes
positivos TreeSHAP de M3 (`pred_contrib=True`) sobre todas las variables
bancarias (excluyendo las 39 meta-features `stk_*` de trayectoria de score para
que los clusters reflejen el *motivo bancario* del riesgo: saldo, productos,
transacciones, app, préstamos, sueldo, comisiones, etc.).

En paralelo reconstruye la serie histórica oficial del score M3 por individuo
para distinguir casos **Agudos** (salto brusco reciente), **Crecientes** y
**Crónicos** (riesgo sostenido en meses previos), y proyecta el espacio
TreeSHAP a 2D con UMAP (si `umap-learn` está instalado) o t-SNE coseno como
respaldo sin dependencias adicionales.
================================================================================
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

import config as cfg
from src import calidad, datos, features, modelos, stacking
from src.operacion import json_atomico

VERSION_ANALISIS = 4

# Catálogo legible de variables bancarias y features de dominio
NOMBRES_VARS: dict[str, str] = {
    "mcuentas_saldo": "Saldo total en cuentas",
    "mcaja_ahorro": "Saldo en caja de ahorro",
    "ccaja_ahorro": "Cantidad de cajas de ahorro",
    "mcaja_ahorro_dolares": "Saldo en caja de ahorro en dólares",
    "mcaja_ahorro_adicional": "Saldo en caja de ahorro adicional",
    "mcuenta_corriente": "Saldo en cuenta corriente",
    "ccuenta_corriente": "Cantidad de cuentas corrientes",
    "mcuenta_corriente_adicional": "Saldo en cuenta corriente adicional",
    "cproductos": "Cantidad de productos",
    "tcuentas": "Tipo de cuentas",
    "active_quarter": "Actividad en el trimestre",
    "cliente_antiguedad": "Antigüedad como cliente",
    "cliente_edad": "Edad del cliente",
    "cliente_vip": "Segmento VIP",
    "internet": "Habilitación banca online",
    "mrentabilidad": "Rentabilidad mensual",
    "mrentabilidad_annual": "Rentabilidad anual",
    "mcomisiones": "Comisiones totales",
    "mcomisiones_mantenimiento": "Comisiones de mantenimiento",
    "ccomisiones_mantenimiento": "Cant. comisiones de mantenimiento",
    "mcomisiones_otras": "Otras comisiones",
    "ccomisiones_otras": "Cant. otras comisiones",
    "mactivos_margen": "Margen de productos activos",
    "mpasivos_margen": "Margen de productos pasivos",
    "ctrx_quarter": "Transacciones del trimestre",
    "cmobile_app_trx": "Operaciones en la app móvil",
    "tmobile_app": "Uso de app móvil",
    "chomebanking_transacciones": "Operaciones en homebanking",
    "thomebanking": "Uso de homebanking",
    "ccajas_transacciones": "Operaciones en sucursal",
    "catm_trx": "Operaciones en cajero propio",
    "catm_trx_other": "Operaciones en otros cajeros",
    "matm": "Monto en cajero propio",
    "matm_other": "Monto en otros cajeros",
    "mtransferencias_emitidas": "Transferencias emitidas",
    "ctransferencias_emitidas": "Cant. transferencias emitidas",
    "mtransferencias_recibidas": "Transferencias recibidas",
    "ctransferencias_recibidas": "Cant. transferencias recibidas",
    "mcuenta_debitos_automaticos": "Débitos automáticos en cuenta",
    "ccuenta_debitos_automaticos": "Cant. débitos en cuenta",
    "mttarjeta_visa_debitos_automaticos": "Débitos automáticos con Visa",
    "ctarjeta_visa_debitos_automaticos": "Cant. débitos con Visa",
    "mttarjeta_master_debitos_automaticos": "Débitos automáticos con Master",
    "ctarjeta_master_debitos_automaticos": "Cant. débitos con Master",
    "mpayroll": "Acreditación de sueldo",
    "cpayroll_trx": "Cant. acreditaciones de sueldo",
    "mpayroll2": "Segunda acreditación de sueldo",
    "cpayroll2_trx": "Cant. segunda acreditación",
    "mprestamos_personales": "Préstamos personales",
    "cprestamos_personales": "Cant. préstamos personales",
    "mprestamos_prendarios": "Préstamos prendarios",
    "cprestamos_prendarios": "Cant. préstamos prendarios",
    "mprestamos_hipotecarios": "Préstamos hipotecarios",
    "cprestamos_hipotecarios": "Cant. préstamos hipotecarios",
    "mplazo_fijo_pesos": "Plazo fijo en pesos",
    "mplazo_fijo_dolares": "Plazo fijo en dólares",
    "cplazo_fijo": "Cantidad de plazos fijos",
    "minversion1_pesos": "Inversiones en pesos",
    "minversion1_dolares": "Inversiones en dólares",
    "minversion2": "Otras inversiones",
    "mautoservicio": "Consumos con tarjeta de débito",
    "ctarjeta_debito_transacciones": "Transacciones con débito",
    "ctarjeta_debito": "Tarjetas de débito",
    "mtarjeta_visa_consumo": "Consumos con Visa",
    "ctarjeta_visa_transacciones": "Transacciones con Visa",
    "ctarjeta_visa": "Tarjetas Visa",
    "mtarjeta_visa_descuentos": "Descuentos con Visa",
    "ctarjeta_visa_descuentos": "Cant. descuentos con Visa",
    "mtarjeta_master_consumo": "Consumos con Master",
    "ctarjeta_master_transacciones": "Transacciones con Master",
    "ctarjeta_master": "Tarjetas Master",
    "mtarjeta_master_descuentos": "Descuentos con Master",
    "Visa_msaldototal": "Saldo total tarjeta Visa",
    "Visa_msaldopesos": "Saldo en pesos tarjeta Visa",
    "Visa_msaldodolares": "Saldo en dólares tarjeta Visa",
    "Visa_mlimitecompra": "Límite de compra Visa",
    "Visa_mconsumototal": "Consumo resumen Visa",
    "Visa_mpagospesos": "Pagos en pesos Visa",
    "Visa_mpagominimo": "Pago mínimo Visa",
    "Visa_delinquency": "Mora tarjeta Visa",
    "Visa_status": "Estado tarjeta Visa",
    "Visa_fultimo_cierre": "Último cierre tarjeta Visa",
    "Visa_Finiciomora": "Inicio de mora Visa",
    "Visa_Fvencimiento": "Vencimiento tarjeta Visa",
    "Visa_fechaalta": "Fecha de alta Visa",
    "Master_msaldototal": "Saldo total tarjeta Master",
    "Master_msaldopesos": "Saldo en pesos tarjeta Master",
    "Master_mlimitecompra": "Límite de compra Master",
    "Master_mconsumototal": "Consumo resumen Master",
    "Master_delinquency": "Mora tarjeta Master",
    "Master_status": "Estado tarjeta Master",
    "Master_fultimo_cierre": "Último cierre tarjeta Master",
    "Master_Finiciomora": "Inicio de mora Master",
    "mpagodeservicios": "Pago de servicios",
    "cpagodeservicios": "Cant. pago de servicios",
    "mpagomiscuentas": "PagoMisCuentas",
    "cpagomiscuentas": "Cant. PagoMisCuentas",
    "mextraccion_autoservicio": "Extracciones en autoservicio",
    "cextraccion_autoservicio": "Cant. extracciones",
    "mcheques_depositados": "Cheques depositados",
    "mcheques_emitidos": "Cheques emitidos",
    "cdescubierto_preacordado": "Descubierto preacordado",
    # Features de dominio (features_dominio_mes)
    "dom_tc_limite_total": "Límite total de tarjetas",
    "dom_tc_consumo_total": "Consumo total en tarjetas",
    "dom_tc_consumo_resumen": "Consumo resumen de tarjetas",
    "dom_tc_saldo_total": "Saldo total en tarjetas",
    "dom_tc_pagos_total": "Pagos totales de tarjetas",
    "dom_tc_pagomin_total": "Pago mínimo total de tarjetas",
    "dom_tc_cconsumos_total": "Transacciones totales en tarjetas",
    "dom_tc_utilizacion": "Utilización del límite de tarjetas",
    "dom_tc_saldo_sobre_lim": "Saldo sobre límite de tarjetas",
    "dom_tc_pago_sobre_saldo": "Ratio pago / saldo de tarjetas",
    "dom_tc_pago_sobre_min": "Ratio pago / mínimo de tarjetas",
    "dom_tc_mora_max": "Mora máxima en tarjetas",
    "dom_trx_digital": "Actividad digital (app + homebanking)",
    "dom_trx_fisica": "Actividad física (sucursal + ATM)",
    "dom_ratio_digital": "Proporción de uso digital",
    "dom_n_montos_cero": "Productos/montos en cero",
    "dom_n_montos_pos": "Productos/montos activos (> 0)",
    "dom_n_montos_neg": "Cuentas en descubierto (< 0)",
    "dom_n_nulos_fila": "Datos faltantes del cliente",
    "dom_payroll_sobre_saldo": "Relación sueldo / saldo",
    "dom_rent_sobre_comis": "Relación rentabilidad / comisiones",
    "dom_ca_sobre_saldo": "Peso de caja de ahorro en el saldo",
    "dom_trx_por_prod": "Transacciones por producto",
}

# Títulos cortos pensados para tarjetas de clusters de marketing
TITULOS_CLUSTER: dict[str, str] = {
    "mcaja_ahorro": "Bajo saldo en caja de ahorro",
    "mcuentas_saldo": "Bajo saldo total en cuentas",
    "mcuenta_corriente": "Saldo en cuenta corriente",
    "mcaja_ahorro_dolares": "Caja de ahorro en dólares",
    "ccaja_ahorro": "Cajas de ahorro",
    "mpasivos_margen": "Caída de ahorro y margen pasivo",
    "mactivos_margen": "Menor margen de activos",
    "cproductos": "Reducción de productos",
    "ctrx_quarter": "Caída de transacciones",
    "cmobile_app_trx": "Menor uso de app móvil",
    "chomebanking_transacciones": "Menor uso de homebanking",
    "mprestamos_personales": "Préstamos personales",
    "cprestamos_personales": "Préstamos personales",
    "mpayroll": "Acreditación de sueldo",
    "cpayroll_trx": "Acreditación de sueldo",
    "mcomisiones_mantenimiento": "Comisiones de mantenimiento",
    "mcomisiones": "Comisiones y costos",
    "mcomisiones_otras": "Comisiones y costos",
    "mrentabilidad_annual": "Caída de rentabilidad anual",
    "mrentabilidad": "Caída de rentabilidad",
    "mttarjeta_visa_debitos_automaticos": "Débitos automáticos Visa",
    "mtarjeta_visa_consumo": "Consumos con tarjeta Visa",
    "ctarjeta_visa_transacciones": "Uso de tarjeta Visa",
    "Visa_msaldopesos": "Saldo tarjeta Visa",
    "Visa_msaldototal": "Saldo tarjeta Visa",
    "mtransferencias_recibidas": "Menor ingreso por transferencias",
    "mtransferencias_emitidas": "Movimiento de transferencias",
    "dom_n_montos_cero": "Inactividad general de productos",
    "dom_n_montos_pos": "Baja cantidad de productos activos",
    "dom_trx_digital": "Desconexión de canales digitales",
    "dom_trx_por_prod": "Baja actividad por producto",
}

DINAMICA_LABELS = ["Crónico", "Creciente", "Agudo", "Sin historia"]


def _nombre_var(var: str) -> str:
    return NOMBRES_VARS.get(var, var.replace("_", " "))


def _tipo_var(var: str) -> str:
    """'m' = monto ($), 'c' = conteo, 'r' = ratio/otro."""
    if var.startswith("m") or "_m" in var or var in {
        "dom_tc_limite_total", "dom_tc_consumo_total", "dom_tc_consumo_resumen",
        "dom_tc_saldo_total", "dom_tc_pagos_total", "dom_tc_pagomin_total",
    }:
        return "m"
    if var.startswith("c") or var in {
        "dom_tc_cconsumos_total", "dom_trx_digital", "dom_trx_fisica",
        "dom_n_montos_cero", "dom_n_montos_pos", "dom_n_montos_neg", "dom_n_nulos_fila",
    }:
        return "c"
    return "r"


def _num_val(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _round_opt(x, dec: int = 2) -> float | None:
    v = _num_val(x)
    if v is None:
        return None
    return round(v, dec)


def _limitar_hilos():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=min(4, max(1, cfg.NUM_HILOS)))
    except Exception:
        from contextlib import nullcontext
        return nullcontext()


def _proyectar_2d(Z: np.ndarray) -> tuple[np.ndarray, str, float | None]:
    """Proyecta el espacio TreeSHAP (ya normalizado) a 2D con UMAP o t-SNE coseno."""
    n = len(Z)
    if n < 8:
        xy = np.zeros((n, 2), dtype=np.float32)
        if n >= 2:
            xy[:, 0] = np.linspace(-0.8, 0.8, n)
        return xy, "PCA", None

    if n < 25:
        xy = PCA(n_components=2, random_state=101).fit_transform(Z)
        return _escalar_xy(xy), "PCA", None

    metodo = "t-SNE"
    try:
        from umap import UMAP  # type: ignore
        n_neighbors = min(80, max(10, n - 2))
        umap_kwargs = dict(
            n_neighbors=n_neighbors,
            min_dist=0.35,
            n_components=2,
            metric="cosine",
            random_state=101,
            n_jobs=1,
        )
        try:
            xy = UMAP(**umap_kwargs, compatibility_layout=True).fit_transform(Z)
        except TypeError:
            xy = UMAP(**umap_kwargs).fit_transform(Z)
        metodo = "UMAP"
    except Exception:
        perplexity = float(min(200, max(5, (n - 1) // 4)))
        tsne_kwargs = dict(
            n_components=2,
            perplexity=perplexity,
            early_exaggeration=4.0,
            metric="cosine",
            init="pca",
            learning_rate="auto",
            random_state=101,
        )
        with _limitar_hilos():
            try:
                xy = TSNE(**tsne_kwargs, max_iter=800).fit_transform(Z)
            except TypeError:
                xy = TSNE(**tsne_kwargs, n_iter=800).fit_transform(Z)
        metodo = "t-SNE"

    xy = _escalar_xy(xy)
    tw = None
    try:
        m_sample = min(1200, n)
        k_nn = min(15, max(2, m_sample // 5))
        if m_sample >= 20:
            idx = np.random.default_rng(101).choice(n, size=m_sample, replace=False)
            tw = round(float(trustworthiness(Z[idx], xy[idx], n_neighbors=k_nn, metric="cosine")), 4)
    except Exception:
        tw = None
    return xy, metodo, tw


def _escalar_xy(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    out = np.zeros_like(xy)
    for col in (0, 1):
        v = xy[:, col]
        v = np.where(np.isfinite(v), v, 0.0)
        lo, hi = float(np.min(v)), float(np.max(v))
        if hi - lo > 1e-12:
            out[:, col] = 2.0 * (v - lo) / (hi - lo) - 1.0
        else:
            out[:, col] = 0.0
    return out.astype(np.float32)


def _elegir_clusters(Z: np.ndarray) -> tuple[np.ndarray, int, float | None, float | None]:
    """Corre K-Means sobre el espacio TreeSHAP SVD normalizado y elige k óptimo."""
    n = len(Z)
    if n < 12:
        k = max(1, min(3, n))
        labels = np.arange(n) % k
        return labels, k, None, None

    candidatos = [k for k in (5, 6) if k <= max(2, n // 5)]
    if not candidatos:
        candidatos = [max(2, min(4, n // 3))]

    resultados = []
    sample_sz = min(2000, n)
    with _limitar_hilos():
        for k in candidatos:
            km1 = KMeans(n_clusters=k, n_init=25, random_state=101).fit(Z)
            km2 = KMeans(n_clusters=k, n_init=25, random_state=202).fit(Z)
            labels = km1.labels_
            n_unique = len(np.unique(labels))
            sil = (
                float(silhouette_score(Z, labels, metric="cosine", sample_size=sample_sz, random_state=101))
                if n_unique >= 2 and n > n_unique
                else 0.0
            )
            ari = float(adjusted_rand_score(labels, km2.labels_))
            resultados.append((k, labels, sil, ari))

    # Preferir soluciones muy estables (ARI >= 0.85) y entre ellas mayor silueta coseno
    estables = [r for r in resultados if r[3] >= 0.85]
    pool = estables if estables else resultados
    mejor = max(pool, key=lambda r: (round(r[2], 3), r[3], -r[0]))
    k_opt, raw_labels, sil_opt, ari_opt = mejor

    # Reordenar IDs de clusters por tamaño descendente
    conteos = np.bincount(raw_labels, minlength=k_opt)
    orden = np.argsort(-conteos, kind="stable")
    mapa = {int(old): new for new, old in enumerate(orden)}
    labels = np.array([mapa[int(g)] for g in raw_labels], dtype=np.int32)
    return labels, int(k_opt), round(sil_opt, 3), round(ari_opt, 3)


def _nombre_cluster(top_dist: list[tuple[str, float]], top_raw: list[tuple[str, float]], usados: set[str]) -> str:
    """Construye un nombre de negocio legible y único para cada cluster."""
    principal = top_dist[0][0] if top_dist else (top_raw[0][0] if top_raw else "otros")
    base = TITULOS_CLUSTER.get(principal, _nombre_var(principal))

    # Si hay una segunda señal distintiva fuerte (o el nombre ya se usó), combinarla
    secundaria = None
    for var, diff in top_dist[1:3]:
        if var != principal and (diff > 0.015 or base in usados):
            secundaria = var
            break

    nombre = base
    if nombre in usados and secundaria:
        sec_txt = _nombre_var(secundaria).lower()
        nombre = f"{base} y {sec_txt}"
    elif secundaria and top_dist and top_dist[1][1] >= 0.45 * max(top_dist[0][1], 1e-6):
        sec_txt = _nombre_var(secundaria).lower()
        if sec_txt not in base.lower():
            nombre = f"{base} y {sec_txt}"

    if nombre in usados:
        idx = 2
        while f"{nombre} ({idx})" in usados:
            idx += 1
        nombre = f"{nombre} ({idx})"
    usados.add(nombre)
    return nombre


def _cargar_historia_scores(
    mes: int,
    ids: np.ndarray,
    output_dir: Path,
) -> tuple[list[int], list[float | None], np.ndarray, np.ndarray]:
    """Carga la serie histórica de score M3 y marca `enviar` para los contactos."""
    meses = sorted(
        int(p.stem.split("_")[1])
        for p in output_dir.glob("churn_[0-9]*.csv")
        if p.stem.split("_")[1].isdigit() and int(p.stem.split("_")[1]) <= int(mes)
    )
    if int(mes) not in meses:
        meses.append(int(mes))
        meses.sort()

    scores_cols = []
    env_cols = []
    cortes: list[float | None] = []
    idx_target = pd.Index(ids)

    for m in meses:
        ruta = output_dir / f"churn_{m}.csv"
        if not ruta.is_file():
            scores_cols.append(pd.Series(np.nan, index=idx_target, dtype="float64"))
            env_cols.append(pd.Series(np.nan, index=idx_target, dtype="float64"))
            cortes.append(None)
            continue
        df_m = pd.read_csv(ruta, usecols=[cfg.ID_COL, "probabilidad", "enviar"]).set_index(cfg.ID_COL)
        env_m = df_m.loc[df_m["enviar"] == 1, "probabilidad"]
        cortes.append(_round_opt(float(env_m.min()), 4) if not env_m.empty else None)
        scores_cols.append(df_m["probabilidad"].reindex(idx_target))
        env_cols.append(df_m["enviar"].reindex(idx_target))

    mat_scores = np.column_stack([s.to_numpy(dtype="float64") for s in scores_cols])
    mat_env = np.column_stack([e.to_numpy(dtype="float64") for e in env_cols])
    return meses, cortes, mat_scores, mat_env


def _clasificar_dinamica(
    mat_scores: np.ndarray,
    mat_env: np.ndarray,
    corte_actual: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clasifica cada contacto en Crónico (0), Creciente (1), Agudo (2), Sin historia (3)."""
    n, n_meses = mat_scores.shape
    if n_meses <= 1:
        return (
            np.full(n, 3, dtype=np.int8),
            np.zeros(n, dtype=np.int8),
            np.full(n, np.nan, dtype=np.float64),
        )

    prev_s = mat_scores[:, max(0, n_meses - 4) : n_meses - 1]
    prev_e = mat_env[:, max(0, n_meses - 4) : n_meses - 1]
    cur_s = mat_scores[:, -1]

    sin_hist = np.all(~np.isfinite(prev_s), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_prev = np.nanmedian(prev_s, axis=1)
        ult_prev = prev_s[:, -1]

    n_prev_env = np.nansum(np.where(np.isfinite(prev_e), prev_e, 0.0), axis=1).astype(np.int8)
    ratio_salto = np.where(
        np.isfinite(med_prev),
        cur_s / np.maximum(med_prev, 0.005),
        np.nan,
    )
    salto_abs = np.where(np.isfinite(ult_prev), cur_s - ult_prev, np.nan)

    # Reglas limpias y transparentes:
    # - Sin historia: no hay scores previos en los últimos 3 meses.
    # - Crónico: contactado >= 2 veces en últimos 3 meses O su mediana previa ya estaba >= 80% del corte actual.
    # - Agudo: nunca contactado en últimos 3 meses Y saltó >= 2.0x su mediana previa (o >= +0.04 en 1 mes).
    # - Creciente: el resto (riesgo en aumento moderado o 1 contacto previo).
    es_cronico = (~sin_hist) & ((n_prev_env >= 2) | (med_prev >= corte_actual * 0.80))
    es_agudo = (~sin_hist) & (~es_cronico) & (n_prev_env == 0) & (
        (ratio_salto >= 2.0) | (salto_abs >= 0.04)
    )

    code = np.where(sin_hist, 3, np.where(es_cronico, 0, np.where(es_agudo, 2, 1))).astype(np.int8)
    return code, n_prev_env, ratio_salto


def _valor_y_contexto_cartera(
    vars_relevantes: list[str],
    fuente_mes: pd.DataFrame,
    fuente_prev: pd.DataFrame | None,
    ids_env: np.ndarray,
    ids_fuera: np.ndarray,
) -> dict[str, dict]:
    """Precalcula valores observados, percentiles y medianas fuera de cupo por variable."""
    info = {}
    cols_mes = set(fuente_mes.columns)
    cols_prev = set(fuente_prev.columns) if fuente_prev is not None else set()

    for var in vars_relevantes:
        if var not in cols_mes:
            continue
        s_all = pd.to_numeric(fuente_mes[var], errors="coerce").replace([np.inf, -np.inf], np.nan)
        validos = s_all.dropna()
        if validos.empty:
            continue
        pct_all = s_all.rank(pct=True).mul(100.0)
        freq = validos.value_counts(normalize=True).mul(100.0)

        s_env = s_all.reindex(ids_env)
        p_env = pct_all.reindex(ids_env)
        s_fuera = s_all.reindex(ids_fuera).dropna()

        s_prev_env = None
        if fuente_prev is not None and var in cols_prev:
            sp = pd.to_numeric(fuente_prev[var], errors="coerce").replace([np.inf, -np.inf], np.nan)
            s_prev_env = sp.reindex(ids_env)

        info[var] = dict(
            obs_env=s_env.to_numpy(dtype="float64"),
            pct_env=p_env.to_numpy(dtype="float64"),
            prev_env=s_prev_env.to_numpy(dtype="float64") if s_prev_env is not None else None,
            mediana_fuera=_round_opt(float(s_fuera.median()), 2) if not s_fuera.empty else None,
            pct_cero_fuera=_round_opt(float(100.0 * s_fuera.eq(0).mean()), 1) if not s_fuera.empty else None,
            freq=freq,
        )
    return info


def _agrupar_shap_bancario(
    modelo: modelos.ModeloLGB,
    X_env: pd.DataFrame,
    orig_set: set[str],
    fechas_set: set[str],
) -> dict[str, np.ndarray]:
    """Calcula TreeSHAP en espacio de probabilidad calibrada y lo agrupa por variable bancaria."""
    phi_prob = modelo.shap_prob_por_columna(X_env)
    var_cols: dict[str, list[int]] = {}
    for i, col in enumerate(modelo.cols):
        if col.startswith("stk_"):
            continue
        base = modelos._origen_directo(col, orig_set)
        if base is not None:
            if base in fechas_set:
                continue
            var_cols.setdefault(base, []).append(i)
        elif col.startswith("dom_"):
            var_cols.setdefault(col, []).append(i)
    return {v: phi_prob[:, idxs].sum(axis=1) for v, idxs in var_cols.items()}


def construir_analisis_marketing(
    mes: int,
    m3: modelos.ModeloLGB,
    X_mes: pd.DataFrame,
    fuente_mes: pd.DataFrame,
    fuente_prev: pd.DataFrame | None,
    df_out: pd.DataFrame,
    spec: dict,
    output_dir: Path | None = None,
    m4: modelos.ModeloLGB | None = None,
    X_m4_mes: pd.DataFrame | None = None,
    peso_m4: float = 0.0,
) -> dict | None:
    """Construye el payload completo de Marketing basado en TreeSHAP bancario en espacio
    de probabilidad calibrada: si `m4` está presente, combina M5 = (1-w)*M3 + w*M4."""
    output_dir = output_dir or cfg.OUTPUT_DIR
    env = df_out.loc[df_out["enviar"] == 1].sort_values("rank_riesgo")
    if env.empty:
        return None

    ids_env = env[cfg.ID_COL].to_numpy()
    ids_fuera = df_out.loc[df_out["enviar"] == 0, cfg.ID_COL].to_numpy()
    ranks = env["rank_riesgo"].to_numpy(dtype=np.int32)
    probs = env["probabilidad"].to_numpy(dtype=np.float64)
    corte_actual = float(np.min(probs))

    # 1-2) TreeSHAP bancario en espacio de probabilidad calibrada (M5 = 60% M3 + 40% M4, o M3 solo)
    orig_set = set(spec.get("base", []))
    fechas_set = set(spec.get("fechas", []))
    X_env = X_mes.reindex(ids_env)
    shap_m3 = _agrupar_shap_bancario(m3, X_env, orig_set, fechas_set)

    usar_m5 = m4 is not None and X_m4_mes is not None and float(peso_m4) > 0.0
    if usar_m5:
        w4 = float(peso_m4)
        w3 = 1.0 - w4
        shap_m4 = _agrupar_shap_bancario(m4, X_m4_mes.reindex(ids_env), orig_set, fechas_set)
        todas_vars = sorted(set(shap_m3) | set(shap_m4))
        zeros = np.zeros(len(ids_env), dtype=np.float64)
        shap_comb = {
            v: w3 * shap_m3.get(v, zeros) + w4 * shap_m4.get(v, zeros)
            for v in todas_vars
        }
        modelo_explicado = f"M5 ({int(round(w3 * 100))}% M3 + {int(round(w4 * 100))}% M4)"
    else:
        shap_comb = shap_m3
        modelo_explicado = "M3 (stack_v2)"

    if not shap_comb:
        return None

    var_names = sorted(shap_comb.keys())
    M_shap = np.column_stack([shap_comb[v] for v in var_names]).astype(np.float32)
    M_pos = np.maximum(M_shap, 0.0)

    # Filtrar columnas que nunca tienen aporte positivo en el mes (en espacio de probabilidad)
    activas = M_pos.sum(axis=0) > 1e-7
    if not activas.any():
        return None
    var_names = [v for v, ok in zip(var_names, activas) if ok]
    M_pos = M_pos[:, activas]

    # 3) Normalización L2 + SVD compacto (8 dims macro) + K-Means coseno + UMAP / t-SNE suavizado
    M_norm = normalize(M_pos, norm="l2")
    n_comp = min(8, M_norm.shape[1] - 1, M_norm.shape[0] - 1)
    if n_comp >= 2:
        Z = TruncatedSVD(n_components=n_comp, random_state=101).fit_transform(M_norm)
        Z = normalize(Z, norm="l2")
    else:
        Z = M_norm

    labels, k_opt, silueta, estabilidad = _elegir_clusters(Z)
    xy, metodo_proy, trust = _proyectar_2d(Z)

    # 4) Histórico de scores M3 y clasificación Agudo / Creciente / Crónico
    meses_hist, cortes_hist, mat_scores, mat_env = _cargar_historia_scores(mes, ids_env, output_dir)
    # Asegurar que el último mes refleje exactamente los scores recién calculados
    if meses_hist and meses_hist[-1] == int(mes):
        mat_scores[:, -1] = probs
        mat_env[:, -1] = 1.0
        cortes_hist[-1] = _round_opt(corte_actual, 4)
    dinamica_code, n_prev_env, ratio_salto = _clasificar_dinamica(mat_scores, mat_env, corte_actual)

    # 5) Contexto de valores observados de cartera para las variables que aparecen en clusters / fichas
    # Determinar variables que aparecen en el top-5 de algún cliente o top-6 de algún cluster
    n_clientes = len(ids_env)
    top_idx_clientes = np.argsort(-M_pos, axis=1, kind="stable")[:, :5]
    overall_mean = M_pos.mean(axis=0)
    vars_usadas_idx = set(int(j) for row in top_idx_clientes for j in row)
    for g in range(k_opt):
        mask = labels == g
        if mask.any():
            mu = M_pos[mask].mean(axis=0)
            for j in np.argsort(-mu)[:8]:
                vars_usadas_idx.add(int(j))

    vars_usadas_idx_sorted = sorted(vars_usadas_idx)
    remap_var = {old: new for new, old in enumerate(vars_usadas_idx_sorted)}
    vars_catalogo = [var_names[j] for j in vars_usadas_idx_sorted]
    vars_meta = [[v, _nombre_var(v), _tipo_var(v)] for v in vars_catalogo]

    ctx_cartera = _valor_y_contexto_cartera(
        list(set(vars_catalogo) | {"mcuentas_saldo"}),
        fuente_mes,
        fuente_prev,
        ids_env,
        ids_fuera,
    )

    saldo_arr = (
        ctx_cartera["mcuentas_saldo"]["obs_env"]
        if "mcuentas_saldo" in ctx_cartera
        else pd.to_numeric(env["saldo_cuentas"], errors="coerce").to_numpy(dtype="float64")
    )
    saldo_fuera_med = ctx_cartera.get("mcuentas_saldo", {}).get("mediana_fuera")

    # 6) Construir perfil detallado por cluster
    clusters_out = []
    usados_nombres: set[str] = set()
    for g in range(k_opt):
        idx_g = np.flatnonzero(labels == g)
        if len(idx_g) == 0:
            continue
        sub_pos = M_pos[idx_g]
        mu = sub_pos.mean(axis=0)
        diff = mu - overall_mean

        ord_diff = np.argsort(-diff, kind="stable")
        ord_raw = np.argsort(-mu, kind="stable")
        top_dist = [(var_names[j], float(diff[j])) for j in ord_diff[:4] if mu[j] > 0.005]
        top_raw = [(var_names[j], float(mu[j])) for j in ord_raw[:6] if mu[j] > 0.002]
        nombre_g = _nombre_cluster(top_dist, top_raw, usados_nombres)

        suma_mu = float(mu.sum()) or 1.0
        senales_g = []
        # Mostrar primero las distintivas + principales del cluster (hasta 6 sin duplicar)
        elegidas = []
        for j in list(ord_diff[:3]) + list(ord_raw[:6]):
            if int(j) not in elegidas and mu[j] > 0.002:
                elegidas.append(int(j))
            if len(elegidas) >= 6:
                break

        for j in elegidas:
            v = var_names[j]
            pct_afect = float(100.0 * (sub_pos[:, j] > 0.01).mean())
            ctx = ctx_cartera.get(v)
            med_cl = med_fuera = cambio_med = pct_cero = None
            if ctx is not None:
                vals = ctx["obs_env"][idx_g]
                vals_ok = vals[np.isfinite(vals)]
                if len(vals_ok):
                    med_cl = _round_opt(float(np.median(vals_ok)), 2)
                    pct_cero = _round_opt(float(100.0 * np.mean(vals_ok == 0)), 1)
                med_fuera = ctx["mediana_fuera"]
                if ctx["prev_env"] is not None:
                    deltas = vals - ctx["prev_env"][idx_g]
                    deltas_ok = deltas[np.isfinite(deltas)]
                    if len(deltas_ok):
                        cambio_med = _round_opt(float(np.median(deltas_ok)), 2)

            senales_g.append(dict(
                var=v,
                nombre=_nombre_var(v),
                tipo=_tipo_var(v),
                pct_aporte=round(100.0 * float(mu[j]) / suma_mu, 1),
                shap_medio=round(float(mu[j]), 3),
                pct_afectados=round(pct_afect, 1),
                mediana_cluster=med_cl,
                mediana_fuera=med_fuera,
                cambio_mediano=cambio_med,
                pct_cero=pct_cero,
            ))

        saldos_g = saldo_arr[idx_g]
        saldos_ok = saldos_g[np.isfinite(saldos_g)]
        saldo_med_g = _round_opt(float(np.median(saldos_ok)), 0) if len(saldos_ok) else None
        pct_saldo_bajo = _round_opt(float(100.0 * np.mean(saldos_ok <= 0)), 1) if len(saldos_ok) else None

        din_g = dinamica_code[idx_g]
        conteo_din = [int(np.sum(din_g == code)) for code in range(4)]

        # Ejemplos representativos del cluster: 3 de mayor score + 3 más agudos
        ord_score_g = idx_g[np.argsort(-probs[idx_g])]
        agudos_g = idx_g[din_g == 2]
        ord_agudo_g = agudos_g[np.argsort(-np.nan_to_num(ratio_salto[agudos_g], nan=0.0))] if len(agudos_g) else np.array([], dtype=int)
        ejemplos_idx = []
        for idx_c in list(ord_score_g[:3]) + list(ord_agudo_g[:3]):
            if int(idx_c) not in ejemplos_idx:
                ejemplos_idx.append(int(idx_c))

        # Ubicar la etiqueta en el núcleo más denso del cluster (nunca en espacio vacío)
        pts_g = xy[idx_g]
        if len(pts_g) >= 20:
            sub_pts = pts_g[:: max(1, len(pts_g) // 250)]
            d2 = ((sub_pts[:, None, :] - sub_pts[None, :, :]) ** 2).sum(axis=2)
            k_loc = min(25, len(sub_pts) - 1)
            dens_idx = int(np.argmin(np.partition(d2, k_loc, axis=1)[:, :k_loc].mean(axis=1)))
            centro_xy = [round(float(sub_pts[dens_idx, 0]), 4), round(float(sub_pts[dens_idx, 1]), 4)]
        else:
            centro_xy = [round(float(np.median(pts_g[:, 0])), 4), round(float(np.median(pts_g[:, 1])), 4)]

        clusters_out.append(dict(
            id=int(g),
            nombre=nombre_g,
            n=int(len(idx_g)),
            pct_campana=round(100.0 * len(idx_g) / max(n_clientes, 1), 1),
            score_mediano=round(float(np.median(probs[idx_g])), 4),
            saldo_mediano=saldo_med_g,
            pct_saldo_bajo=pct_saldo_bajo,
            dinamica=dict(
                cronico=conteo_din[0],
                creciente=conteo_din[1],
                agudo=conteo_din[2],
                sin_historia=conteo_din[3],
            ),
            centroid=centro_xy,
            senales=senales_g,
            ejemplos=[int(ranks[i]) for i in ejemplos_idx[:6]],
        ))

    # 7) Empaquetar ficha compacta de cada individuo estimulado
    # Formato por cliente:
    # [id, rank, x, y, cluster, score, din_code, saldo, n_prev_env, ratio_salto, scores_hist, env_hist, motivos]
    # donde cada motivo es [var_cat_idx, share_pct, obs_val, prev_val, pct_cartera, pct_empate]
    clientes_out = []
    totales_pos = M_pos.sum(axis=1)
    for i in range(n_clientes):
        tot_i = float(totales_pos[i]) or 1.0
        motivos_i = []
        for j in top_idx_clientes[i]:
            val_shap = float(M_pos[i, j])
            if val_shap <= 1e-6:
                continue
            v = var_names[int(j)]
            ctx = ctx_cartera.get(v)
            obs_v = prev_v = pct_c = emp_c = None
            if ctx is not None:
                raw_obs = ctx["obs_env"][i]
                if np.isfinite(raw_obs):
                    obs_v = round(float(raw_obs), 2 if _tipo_var(v) == "r" else 0)
                    raw_pct = ctx["pct_env"][i]
                    pct_c = round(float(raw_pct), 1) if np.isfinite(raw_pct) else None
                    emp_val = ctx["freq"].get(raw_obs)
                    emp_c = round(float(emp_val), 1) if emp_val is not None and np.isfinite(emp_val) else None
                if ctx["prev_env"] is not None and np.isfinite(ctx["prev_env"][i]):
                    prev_v = round(float(ctx["prev_env"][i]), 2 if _tipo_var(v) == "r" else 0)
            motivos_i.append([
                remap_var[int(j)],
                round(100.0 * val_shap / tot_i, 1),
                obs_v,
                prev_v,
                pct_c,
                emp_c,
            ])

        s_hist = [_round_opt(v, 4) for v in mat_scores[i]]
        e_hist = [int(v) if np.isfinite(v) else None for v in mat_env[i]]
        clientes_out.append([
            int(ids_env[i]),
            int(ranks[i]),
            round(float(xy[i, 0]), 4),
            round(float(xy[i, 1]), 4),
            int(labels[i]),
            round(float(probs[i]), 4),
            int(dinamica_code[i]),
            _round_opt(saldo_arr[i], 0),
            int(n_prev_env[i]),
            _round_opt(ratio_salto[i], 1),
            s_hist,
            e_hist,
            motivos_i,
        ])

    resumen_din = [int(np.sum(dinamica_code == c)) for c in range(4)]
    return dict(
        version=VERSION_ANALISIS,
        mes=int(mes),
        modelo_explicado=modelo_explicado,
        n_contactos=int(n_clientes),
        n_vars_evaluadas=len(var_names),
        k_clusters=int(k_opt),
        silueta=silueta,
        estabilidad=estabilidad,
        metodo_proyeccion=metodo_proy,
        trustworthiness=trust,
        corte_actual=_round_opt(corte_actual, 4),
        saldo_cartera_mediano=saldo_fuera_med,
        dinamica_resumen=dict(
            cronico=resumen_din[0],
            creciente=resumen_din[1],
            agudo=resumen_din[2],
            sin_historia=resumen_din[3],
        ),
        meses=meses_hist,
        cortes=cortes_hist,
        vars=vars_meta,
        clusters=clusters_out,
        clientes=clientes_out,
    )


def ruta_analisis(mes: int) -> Path:
    return cfg.ESTADO_DIR / "marketing" / f"{int(mes)}.json"


def etiquetas_para_csv(analisis: dict | None, ids_todos: pd.Index | np.ndarray) -> pd.DataFrame:
    """Devuelve columnas de marketing alineadas a `ids_todos` para incluir en churn_<mes>.csv."""
    idx = pd.Index(ids_todos)
    out = pd.DataFrame(
        {
            "cluster_marketing_id": pd.Series(pd.NA, index=idx, dtype="Int64"),
            "cluster_marketing": pd.Series(None, index=idx, dtype="object"),
            "dinamica_riesgo_marketing": pd.Series(None, index=idx, dtype="object"),
            "motivo_shap_1": pd.Series(None, index=idx, dtype="object"),
            "motivo_shap_2": pd.Series(None, index=idx, dtype="object"),
        },
        index=idx,
    )
    if not analisis or not analisis.get("clientes"):
        return out

    cl_nombres = {int(c["id"]): str(c["nombre"]) for c in analisis.get("clusters", [])}
    vars_meta = analisis.get("vars", [])

    filas = []
    for c in analisis["clientes"]:
        cid, cl_id, din_code, motivos = int(c[0]), int(c[4]), int(c[6]), c[12] or []
        m1 = vars_meta[motivos[0][0]][1] if len(motivos) >= 1 and motivos[0][0] < len(vars_meta) else None
        m2 = vars_meta[motivos[1][0]][1] if len(motivos) >= 2 and motivos[1][0] < len(vars_meta) else None
        din_txt = DINAMICA_LABELS[din_code] if 0 <= din_code < len(DINAMICA_LABELS) else None
        filas.append((cid, cl_id, cl_nombres.get(cl_id), din_txt, m1, m2))

    df_map = pd.DataFrame(
        filas,
        columns=[
            cfg.ID_COL,
            "cluster_marketing_id",
            "cluster_marketing",
            "dinamica_riesgo_marketing",
            "motivo_shap_1",
            "motivo_shap_2",
        ],
    ).set_index(cfg.ID_COL)
    df_map["cluster_marketing_id"] = df_map["cluster_marketing_id"].astype("Int64")
    return df_map.reindex(idx)


def guardar_analisis_marketing(mes: int, analisis: dict) -> Path:
    dest = ruta_analisis(mes)
    dest.parent.mkdir(parents=True, exist_ok=True)
    json_atomico(dest, analisis)
    return dest


def cargar_o_generar_analisis_marketing(
    mes: int,
    bundle: dict | None = None,
    output_dir: Path | None = None,
) -> dict | None:
    """Lee el análisis guardado en estado/marketing/<mes>.json o lo reconstruye si falta."""
    mes = int(mes)
    output_dir = output_dir or cfg.OUTPUT_DIR
    dest = ruta_analisis(mes)
    if dest.is_file():
        try:
            data = json.loads(dest.read_text(encoding="utf-8"))
            if data.get("version") == VERSION_ANALISIS and data.get("mes") == mes:
                return data
        except Exception:
            pass

    csv_mes = output_dir / f"churn_{mes}.csv"
    mod_meta = cfg.ESTADO_DIR / "modelos" / "stack_v2.json"
    if not bundle or not bundle.get("spec") or not csv_mes.is_file() or not mod_meta.is_file():
        return None
    if not datos.ruta_historia(mes).is_file():
        return None

    spec = bundle["spec"]
    meses_req = [
        m for m in [datos.mes_menos(mes, k) for k in (3, 2, 1, 0)]
        if datos.ruta_historia(m).is_file()
    ]
    raw = datos.cargar_historia(meses_req)
    if mes not in raw:
        return None

    fuente_corr = {}
    ch_mes = None
    prev = None
    ref_cal = bundle.get("ref_calidad", {})
    imp_base = bundle.get("imp_base")
    for m in sorted(raw):
        df_m = calidad.normalizar_fechas(raw[m], spec.get("fechas", []))
        ch = calidad.chequear_mes(df_m, ref_cal, spec["base"], mes=m, prev=prev, imp_base=imp_base)
        df_c = calidad.corregir_mes(df_m, ch, spec["base"])
        fuente_corr[m] = df_c
        if m == mes:
            ch_mes = ch
        prev = df_c

    mes_prev = datos.mes_menos(mes, 1)
    df_estado_mes = None
    cols_ffill_mes = []
    min_ffill = int(getattr(cfg, "FFILL_SOLO_ESTADO_MIN_ROTAS", 20))
    if ch_mes and len(ch_mes["rotas"]) >= min_ffill and mes_prev in fuente_corr:
        df_estado_mes, cols_ffill_mes = calidad.aplicar_ffill_solo_estado(
            fuente_corr[mes], fuente_corr[mes_prev], ch_mes["rotas"],
        )

    X_fe = features.construir_features_mes(
        fuente_corr, spec, mes, df_estado=df_estado_mes, cols_ffill=cols_ffill_mes,
    )
    X_stk = stacking.construir_features_stack(mes, X_fe.index)
    X_mes = pd.concat([X_fe, X_stk], axis=1)
    m3 = modelos.cargar_modelo("stack_v2", cfg.ESTADO_DIR / "modelos")
    m4 = None
    X_m4 = None
    w4 = 0.0
    m4_meta = cfg.ESTADO_DIR / "modelos" / "et_drift_pruned.json"
    if getattr(cfg, "USAR_MODELO_2", False) and m4_meta.is_file():
        try:
            m4 = modelos.cargar_modelo("et_drift_pruned", cfg.ESTADO_DIR / "modelos")
            X_m4 = features.preparar_matriz_m2(X_fe, fuente_corr, mes, m4.drifted_vars, set(spec["base"]))
            w4 = float(getattr(cfg, "PESO_MODELO_2", 0.40))
        except Exception:
            m4, X_m4, w4 = None, None, 0.0
    df_out = pd.read_csv(csv_mes, low_memory=False)

    analisis = construir_analisis_marketing(
        mes=mes,
        m3=m3,
        X_mes=X_mes,
        fuente_mes=fuente_corr[mes],
        fuente_prev=fuente_corr.get(mes_prev),
        df_out=df_out,
        spec=spec,
        output_dir=output_dir,
        m4=m4,
        X_m4_mes=X_m4,
        peso_m4=w4,
    )
    if analisis is not None:
        try:
            guardar_analisis_marketing(mes, analisis)
        except Exception:
            pass
    return analisis
