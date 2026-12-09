"""
================================================================================
MODULO: calidad.py — Chequeos de calidad, normalizacion de fechas y correcciones
================================================================================
Que hace:
  1) `normalizar_fechas`: resta la moda del propio mes a las fechas de tarjeta
     (fultimo_cierre, Finiciomora, Fvencimiento, fechaalta) para volverlas
     estacionarias entre 2019 y 2020.
  2) `construir_referencia`: calcula medianas de nulos, ceros, desvio y filas
     sobre 2019 (robusto a meses rotos).
  3) `chequear_mes`: detecta columnas faltantes, columnas nuevas, meses rotos
     (todo nulo, todo ceros, salto de nulos vs mes anterior, constantes),
     duplicados y cambios bruscos de padron.
  4) `corregir_mes`:
       - Columna faltante  -> la crea con NaN (el pipeline NUNCA se cae).
       - Variable rota     -> la pasa a NaN en ese mes (sin inventar valores).
       - Columna nueva     -> se registra como 'info' y no rompe nada.
  5) `es_mes_roto_para_train`: decide automaticamente si un mes tuvo demasiadas
     variables rotas (ej. 202006 con 47) para excluirlo de futuros entrenamientos.

Si queres cambiar algo:
  - Los umbrales (Q_UMBRAL_ROTA, MAX_ROTAS_PARA_TRAIN, etc.) estan en config.py.
================================================================================
"""
import numpy as np
import pandas as pd
import config as cfg


def columnas_fecha(columnas: list[str]) -> list[str]:
    """Identifica las columnas de fecha de tarjeta segun SUFIJOS_FECHAS_TARJETA."""
    out = []
    for c in columnas:
        suf = c.split("_", 1)[-1].lower()
        if suf in cfg.SUFIJOS_FECHAS_TARJETA:
            out.append(c)
    return out


def normalizar_fechas(df: pd.DataFrame, cols_fecha: list[str]) -> pd.DataFrame:
    """Resta la moda del propio mes a cada fecha de tarjeta (corte transversal, causal)."""
    df = df.copy()
    for c in cols_fecha:
        if c in df.columns and df[c].notna().any():
            moda = df[c].mode()
            if len(moda) > 0:
                df[c] = (df[c] - float(moda.iloc[0])).astype("float32")
    return df


def construir_referencia(frames_2019: list[pd.DataFrame], cols_base: list[str]) -> dict:
    """Calcula perfil de calidad de referencia sobre 2019 usando medianas mensuales."""
    nul = pd.concat([f[cols_base].isna().mean() for f in frames_2019], axis=1).median(axis=1)
    cer = pd.concat([(f[cols_base] == 0).mean() for f in frames_2019], axis=1).median(axis=1)
    std = pd.concat([f[cols_base].std() for f in frames_2019], axis=1).median(axis=1)
    return dict(
        nulos={k: float(v) for k, v in nul.items()},
        ceros={k: float(v) for k, v in cer.items()},
        std={k: float(v) if not np.isnan(v) else 0.0 for k, v in std.items()},
        filas=float(np.median([len(f) for f in frames_2019])),
    )


def chequear_mes(
    df: pd.DataFrame,
    ref: dict,
    cols_base: list[str],
    mes: int,
    prev: pd.DataFrame | None = None,
    imp_base: dict | None = None,
) -> dict:
    """Ejecuta todos los controles de calidad de un mes (causal: solo mira mes y mes-1)."""
    faltantes = [c for c in cols_base if c not in df.columns]
    nuevas = [c for c in df.columns if c not in cols_base and c not in (cfg.ID_COL, cfg.MES_COL, cfg.CLASE_COL)]
    presentes = [c for c in cols_base if c in df.columns]

    nul = df[presentes].isna().mean()
    cer = (df[presentes] == 0).mean()
    std = df[presentes].std()
    nul_prev = prev[[c for c in presentes if c in prev.columns]].isna().mean() if prev is not None else None

    top_imp = set(sorted(imp_base, key=imp_base.get, reverse=True)[:cfg.TOP_VARS_IMPORTANTES]) if imp_base else set()

    alertas, rotas = [], []

    def agregar(nivel: str, tipo: str, var: str, detalle: str):
        imp = var in top_imp
        # Si una alerta de atencion afecta una variable top-15 del modelo, sube a critica
        if imp and nivel == "atencion":
            nivel = "critica"
        alertas.append(dict(nivel=nivel, tipo=tipo, variable=var, detalle=detalle, importante=imp))

    for c in faltantes:
        agregar("critica", "columna faltante", c, "no vino en el CSV: se crea con NaN")
        rotas.append(c)

    for c in presentes:
        rn = ref["nulos"].get(c, 0.0)
        rc = ref["ceros"].get(c, 0.0)
        rs = ref["std"].get(c, 0.0)

        if nul[c] >= cfg.Q_UMBRAL_ROTA and rn < 0.50:
            agregar("critica", "mes roto (todo nulo)", c, f"{100*nul[c]:.0f}% nulos vs {100*rn:.0f}% ref")
            rotas.append(c)
            continue
        if nul_prev is not None and c in nul_prev and (nul[c] - nul_prev[c]) > cfg.Q_SALTO_NULOS_PREV:
            agregar("critica", "salto de nulos vs mes anterior", c, f"{100*nul_prev[c]:.0f}% -> {100*nul[c]:.0f}%")
            rotas.append(c)
            continue
        if cer[c] >= cfg.Q_UMBRAL_ROTA and rc < 0.50:
            agregar("critica", "mes roto (todo ceros)", c, f"{100*cer[c]:.0f}% ceros vs {100*rc:.0f}% ref")
            rotas.append(c)
            continue
        if (std[c] == 0 or np.isnan(std[c])) and rs > 0 and nul[c] < cfg.Q_UMBRAL_ROTA:
            agregar("critica", "variable constante", c, "desvio 0 (en referencia varia)")
            rotas.append(c)
            continue

        if (nul[c] - rn) > cfg.Q_DELTA_NULOS:
            agregar("atencion", "nulos en aumento", c, f"{100*rn:.0f}% -> {100*nul[c]:.0f}%")
        elif (cer[c] - rc) > cfg.Q_DELTA_CEROS:
            agregar("atencion", "ceros en aumento", c, f"{100*rc:.0f}% -> {100*cer[c]:.0f}%")

    dup = int(df.index.duplicated().sum())
    if dup > 0:
        agregar("critica", "clientes duplicados", cfg.ID_COL, f"{dup} filas repetidas")

    if prev is not None and len(prev) > 0 and abs(len(df) / len(prev) - 1.0) > cfg.Q_DELTA_FILAS:
        agregar("atencion", "cambio de padron", "-", f"{len(prev):,} -> {len(df):,} clientes")
    elif prev is None and abs(len(df) / max(ref["filas"], 1.0) - 1.0) > 0.50:
        agregar("atencion", "cambio de padron", "-", f"{len(df):,} vs {ref['filas']:,.0f} ref")

    if nuevas:
        agregar("info", "columnas nuevas", ", ".join(nuevas[:5]), f"{len(nuevas)} columnas nuevas (se ignoran)")

    orden = {"critica": 0, "atencion": 1, "info": 2}
    alertas.sort(key=lambda a: (orden[a["nivel"]], not a["importante"]))
    rotas_unicas = sorted(set(rotas))

    total_imp = sum(max(0, (imp_base or {}).get(c, 0)) for c in cols_base)
    importancia_rota = (sum(max(0, (imp_base or {}).get(c, 0)) for c in rotas_unicas) / total_imp) if total_imp else None
    umbral = cfg.MAX_IMPORTANCIA_ROTA_PARA_TRAIN
    por_importancia = importancia_rota is not None and umbral is not None and importancia_rota > umbral
    motivos_exclusion = []
    if len(rotas_unicas) > cfg.MAX_ROTAS_PARA_TRAIN:
        motivos_exclusion.append("cantidad de variables rotas")
    if int(mes) in cfg.MESES_EXCLUIDOS_MANUAL:
        motivos_exclusion.append("exclusión manual")
    if por_importancia:
        motivos_exclusion.append("importancia acumulada de variables rotas")
    if importancia_rota is not None and importancia_rota > cfg.UMBRAL_ALERTA_IMPORTANCIA_ROTA:
        agregar("critica", "importancia afectada", "-", f"{importancia_rota:.1%} del gain directo; regla de exclusión {'activa' if umbral is not None else 'en observación'}")
    for a in alertas:
        a["accion"] = "Variable convertida a NaN" if a["variable"] in rotas_unicas else "Revisar origen de datos; sin corrección automática"
        if a['tipo'] == 'columnas nuevas':
            a['accion'] = 'Ignoradas por el esquema del modelo'
    return dict(
        importancia_rota=importancia_rota,
        motivos_exclusion=motivos_exclusion,
        regla_importancia_activa=umbral is not None,
        mes=int(mes),
        n_rotas=len(rotas_unicas),
        rotas=rotas_unicas,
        faltantes=faltantes,
        nuevas=nuevas,
        excluir_de_train=bool(motivos_exclusion),
        n_critica=sum(a["nivel"] == "critica" for a in alertas),
        n_importantes=sum(a["importante"] for a in alertas),
        alertas=alertas,
        resumen=dict(
            filas=int(len(df)),
            nulos_medio=float(nul.mean()) if len(nul) else 0.0,
            ceros_medio=float(cer.mean()) if len(cer) else 0.0,
            duplicados=dup,
        ),
    )


def corregir_mes(df: pd.DataFrame, chequeo: dict, cols_base: list[str]) -> pd.DataFrame:
    """Aplica correcciones seguras sobre una copia del mes:
      - Si faltan columnas de `cols_base`, las crea con NaN.
      - Si una variable llego rota, la pisa con NaN (LightGBM maneja NaN nativamente).
      - Rechaza clientes duplicados; no los corrige silenciosamente.
    """
    out = df.copy()
    if out.index.duplicated().any():
        raise ValueError("No se corrigen duplicados silenciosamente.")
    for c in cols_base:
        if c not in out.columns:
            out[c] = np.nan
    for v in chequeo["rotas"]:
        out[v] = np.nan
    # Garantizar float32 en todas las columnas base
    out[cols_base] = out[cols_base].astype("float32")
    return out


def aplicar_ffill_solo_estado(
    df_mes: pd.DataFrame,
    df_prev: pd.DataFrame | None,
    rotas: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Contingencia de scoring para meses con roturas numerosas (>= FFILL_SOLO_ESTADO_MIN_ROTAS):
    rellena los NIVELES de las columnas rotas del mismo cliente desde `df_prev` (mes T-1).
    No modifica `df_mes` ni la historia cruda; las variaciones afectadas quedan en NaN en features.py."""
    if df_prev is None or not rotas:
        return df_mes, []
    cols_ok = [c for c in rotas if c in df_mes.columns and c in df_prev.columns]
    if not cols_ok:
        return df_mes, []
    out = df_mes.copy()
    prev_al = df_prev.reindex(out.index)[cols_ok].astype("float32")
    for c in cols_ok:
        out[c] = out[c].fillna(prev_al[c])
    return out, cols_ok


def validar_padron(df, prev):
    """Bloquea pérdidas anómalas antes de convertir ausencias en bajas.

    Detecta también reemplazos de IDs con el mismo número de filas. Es una
    alarma heurística: no puede certificar que una extracción esté completa.
    """
    if len(df) == 0 or df.index.duplicated().any():
        raise ValueError("Foto vacía o con clientes duplicados.")
    if prev is None or len(prev) == 0:
        return dict(clientes_ausentes=None, fraccion_ausentes=None, validado=True)
    ausentes = int((~prev.index.isin(df.index)).sum())
    fraccion = ausentes / len(prev)
    if fraccion > cfg.MAX_FRACCION_CLIENTES_AUSENTES:
        raise ValueError(f"Foto posiblemente incompleta: faltan {ausentes} clientes ({fraccion:.1%}) del mes anterior; límite {cfg.MAX_FRACCION_CLIENTES_AUSENTES:.1%}. Revisar extracción antes de calcular bajas.")
    return dict(clientes_ausentes=ausentes, fraccion_ausentes=fraccion, validado=True)
