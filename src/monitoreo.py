"""
================================================================================
MODULO: monitoreo.py — Drift (PSI), alarmas, corte operativo y metricas reales
================================================================================
Que hace:
  - Construye un perfil de referencia sobre 2019 (deciles de cada variable base
    sin cliente_edad/cliente_antiguedad + distribucion del score de referencia).
  - Calcula PSI por variable, PSI ponderado por importancia, cantidad de top-15
    variables movidas (PSI > 0.25) y PSI del score.
  - Evalua alarmas sin clase (nivel 0 = ok, nivel 1 = atencion, nivel 2 = critica).
  - Calcula el punto de corte causal (R2: mediana de frac_opt de meses ya
    cerrados T+2, acotada entre FRAC_CORTE_MIN y FRAC_CORTE_MAX).
  - Cuando llega la clase real (en T+2), calcula AUC, PR-AUC, Lift@10%,
    Ganancia optima (techo) y Ganancia real del archivo entregado (`enviar=1`).
================================================================================
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import config as cfg
from src.datos import mes_menos, rango_meses

FR_GRID = np.round(np.linspace(0.0, 0.15, 61), 4)
ROC_FPR_GRID = np.array([
    0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075,
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0,
])


def calcular_curva_roc(y_baja2: np.ndarray, prob: np.ndarray) -> list[float] | None:
    y = np.asarray(y_baja2, dtype="int8")
    p = np.asarray(prob, dtype="float64")
    if len(y) == 0 or y.sum() <= 0 or y.sum() >= len(y):
        return None
    fpr, tpr, _ = roc_curve(y, p)
    interp = np.interp(ROC_FPR_GRID, fpr, tpr)
    interp[0] = 0.0
    interp[-1] = 1.0
    return [round(float(v), 4) for v in interp]


def _psi_vector(props_ref: np.ndarray, edges: np.ndarray, valores: np.ndarray) -> float:
    v = valores[~np.isnan(valores)]
    if len(v) < 50:
        return float("nan")
    props_act = np.histogram(v, edges)[0] / len(v)
    a = np.clip(props_ref, 1e-4, None)
    b = np.clip(props_act, 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def construir_perfil_drift(frames_2019: list[pd.DataFrame], cols_base: list[str], score_ref: np.ndarray, bins: int = 10) -> dict:
    """Construye el perfil liviano de referencia (solo deciles y proporciones, sin guardar datos)."""
    cols_ok = [c for c in cols_base if c not in cfg.VARS_TENDENCIA_CALENDARIO]
    ref = pd.concat([f.reindex(columns=cols_ok) for f in frames_2019], ignore_index=True)

    edges, props = {}, {}
    for c in cols_ok:
        x = ref[c].to_numpy("float64")
        x = x[~np.isnan(x)]
        if len(x) < 50:
            continue
        e = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(e) < 3:
            continue
        e[0], e[-1] = -np.inf, np.inf
        edges[c] = e.tolist()
        props[c] = (np.histogram(x, e)[0] / len(x)).tolist()

    sc = np.asarray(score_ref, dtype="float64")
    se = np.unique(np.quantile(sc, np.linspace(0, 1, bins + 1)))
    if len(se) < 2:
        se = np.array([-np.inf, np.inf])
    se[0], se[-1] = -np.inf, np.inf
    sp = (np.histogram(sc, se)[0] / len(sc)).tolist()

    return dict(edges=edges, props=props, score_edges=se.tolist(), score_props=sp)


def calcular_drift(df_mes: pd.DataFrame, score_mes: np.ndarray, perfil: dict, imp_base: dict) -> dict:
    """Mide deriva de variables y de score del mes nuevo contra el perfil de 2019."""
    psis = {}
    for c, e in perfil["edges"].items():
        if c not in df_mes.columns:
            continue
        val = _psi_vector(np.asarray(perfil["props"][c]), np.asarray(e), df_mes[c].to_numpy("float64"))
        if not np.isnan(val):
            psis[c] = val

    ps = pd.Series(psis, dtype="float64")
    # PSI ponderado por importancia de cada variable en el modelo
    comunes = [c for c in ps.index if c in imp_base and imp_base[c] > 0]
    if comunes:
        w = np.array([imp_base[c] for c in comunes], dtype="float64")
        psi_pond = float((w * ps[comunes].to_numpy()).sum() / w.sum())
    else:
        psi_pond = float("nan")

    top_imp = sorted(imp_base, key=imp_base.get, reverse=True)[:cfg.TOP_VARS_IMPORTANTES]
    top_movidas = [[v, round(float(ps[v]), 3)] for v in top_imp if v in ps.index and ps[v] > 0.25]
    psi_score = _psi_vector(np.asarray(perfil["score_props"]), np.asarray(perfil["score_edges"]), np.asarray(score_mes, dtype="float64"))

    return dict(
        psi_medio=round(float(ps.mean()), 4) if len(ps) else 0.0,
        psi_ponderado=round(psi_pond, 4) if not np.isnan(psi_pond) else None,
        psi_score=round(psi_score, 4) if not np.isnan(psi_score) else None,
        n_vars=int(len(ps)),
        n_psi25=int((ps > 0.25).sum()) if len(ps) else 0,
        n_top_movidas=len(top_movidas),
        # Permite mapas de calor completos en nuevos meses sin recalcular drift.
        psi_por_variable={k: round(float(v), 4) for k, v in ps.items()},
        top_movidas=top_movidas,
        top_psi=[[k, round(float(v), 3)] for k, v in ps.sort_values(ascending=False).head(15).items()],
    )


def evaluar_alarmas(drift: dict, chequeo: dict) -> dict:
    """Reglas transparentes de alarma sin conocer la clase."""
    motivos = []
    if drift.get("psi_score") is not None and drift["psi_score"] > cfg.ALARMA_PSI_SCORE:
        motivos.append(f"PSI score {drift['psi_score']:.2f} > {cfg.ALARMA_PSI_SCORE}")
    if drift.get("psi_ponderado") is not None and drift["psi_ponderado"] > cfg.ALARMA_PSI_PONDERADO:
        motivos.append(f"PSI ponderado {drift['psi_ponderado']:.2f} > {cfg.ALARMA_PSI_PONDERADO}")
    if drift.get("n_top_movidas", 0) >= cfg.ALARMA_TOP_MOVIDAS:
        vars_txt = ", ".join(v for v, _ in drift["top_movidas"][:3])
        motivos.append(f"{drift['n_top_movidas']} vars top-{cfg.TOP_VARS_IMPORTANTES} con PSI>0.25 ({vars_txt})")
    if chequeo.get("n_importantes", 0) > 0 and chequeo.get("n_critica", 0) > 0:
        vars_cal = [a["variable"] for a in chequeo["alertas"] if a["importante"] and a["nivel"] == "critica"]
        if vars_cal:
            motivos.append(f"Calidad critica en var importante ({', '.join(vars_cal[:3])})")
    if chequeo.get("excluir_de_train"):
        motivos.append(f"Mes con {chequeo['n_rotas']} variables rotas (se excluira de futuros entrenamientos)")

    nivel = 0 if not motivos else (1 if len(motivos) == 1 else 2)
    return dict(nivel=nivel, motivos=motivos)


def decidir_recalibracion(
    mes: int,
    drift: dict,
    alarma: dict,
    historial: list[dict],
    ultimo_train_hasta: int,
    auc_ref_2019: float | None,
    meses_excluidos: set[int],
    modo_override: str | None = None,
) -> dict:
    """Política causal para decidir si recalibrar M3 o reutilizar el vigente.

    Reglas en modo 'auto':
      1) Si el mes nuevo disponible (mes - 2) esta en `meses_excluidos` (ej. 202006 roto)
         y no hay meses sanos nuevos desde `ultimo_train_hasta`, evita reentrenar sin sentido.
      2) Si hay alarma de drift (PSI ponderado, PSI score o >=3 top-15 movidas) -> RECALIBRAR.
      3) Si cayo el AUC realizado del ultimo mes cerrado (T-2) > CAIDA_AUC_RECALIBRAR -> RECALIBRAR.
      4) Si pasaron >= MAX_MESES_SIN_RECALIBRAR meses sanos nuevos sin recalibrar -> RECALIBRAR.
      5) En caso contrario -> SCORE (reutiliza los modelos vigentes).
    """
    politica = (modo_override or cfg.POLITICA_RECALIBRACION).lower()
    train_posible = mes_menos(mes, cfg.GAP_CLASE)

    # Contar cuantos meses SANOS nuevos existen entre (ultimo_train_hasta + 1) y train_posible
    siguiente = mes_menos(ultimo_train_hasta, -1)
    nuevos_sanos = [
        m for m in rango_meses(siguiente, train_posible)
        if m not in meses_excluidos
    ] if siguiente <= train_posible else []

    if politica == "nunca" or politica == "score":
        return dict(accion="score", motivo="Politica fijada en 'score' (sin recalibrar).", nuevos_sanos=len(nuevos_sanos))
    if politica == "siempre" or politica == "recalibrar":
        if not nuevos_sanos and train_posible <= ultimo_train_hasta:
            return dict(accion="score", motivo="No hay meses nuevos respecto al ultimo entrenamiento.", nuevos_sanos=0)
        return dict(accion="recalibrar", motivo=f"Politica 'siempre': recalibracion hasta {train_posible} (excluidos: {sorted(meses_excluidos)}).", nuevos_sanos=len(nuevos_sanos))

    # --- Politica AUTO ---
    # 1) Si no hay ningun mes sano nuevo (ej. mes-2 es 202006 roto y ya entrenamos hasta 202005)
    if len(nuevos_sanos) == 0:
        return dict(
            accion="score",
            motivo=f"Sin meses sanos nuevos para entrenar ({train_posible} excluido o ya entrenado): se mantienen modelos vigentes (hasta {ultimo_train_hasta}).",
            nuevos_sanos=0,
        )

    # 2) Alarma de drift real (PSI score / PSI ponderado / top-15 movidas)
    motivos_drift = [m for m in alarma.get("motivos", []) if "PSI" in m or "top-" in m]
    if motivos_drift:
        return dict(
            accion="recalibrar",
            motivo=f"Deriva detectada ({'; '.join(motivos_drift)}): se recalibra incorporando {len(nuevos_sanos)} mes(es) sano(s).",
            nuevos_sanos=len(nuevos_sanos),
        )

    # 3) Caida de AUC en el ultimo mes cerrado (mes - 2)
    h_prev = next((h for h in historial if int(h["mes"]) == train_posible and (h.get("realizado") or {}).get("oficial")), None)
    if h_prev and auc_ref_2019 is not None:
        auc_prev = h_prev["realizado"]["oficial"].get("auc")
        if auc_prev is not None and (auc_ref_2019 - auc_prev) > cfg.CAIDA_AUC_RECALIBRAR:
            caida = auc_ref_2019 - auc_prev
            return dict(
                accion="recalibrar",
                motivo=f"El AUC realizado en {train_posible} ({auc_prev:.4f}) cayo {caida:.4f} vs ref 2019 ({auc_ref_2019:.4f}): se recalibra.",
                nuevos_sanos=len(nuevos_sanos),
            )

    # 4) Actualizacion periodica cuando se acumulan >= MAX_MESES_SIN_RECALIBRAR meses sanos nuevos
    if len(nuevos_sanos) >= cfg.MAX_MESES_SIN_RECALIBRAR:
        return dict(
            accion="recalibrar",
            motivo=f"Actualizacion periodica: hay {len(nuevos_sanos)} meses sanos nuevos ({nuevos_sanos[0]}..{nuevos_sanos[-1]}).",
            nuevos_sanos=len(nuevos_sanos),
        )

    # 5) Todo estable -> reutilizar M3 vigente
    return dict(
        accion="score",
        motivo=f"Sin drift ni caida de AUC y ultimo entrenamiento reciente (hasta {ultimo_train_hasta}): se reutilizan modelos vigentes.",
        nuevos_sanos=len(nuevos_sanos),
    )


def elegir_fraccion_corte(historial: list[dict], frac_inicial: float, mes_actual: int) -> float:
    """Calcula la fraccion de clientes a contactar (R2) usando SOLO meses ya cerrados
    que cumplan estrictamente m + GAP <= mes_actual (cero leak)."""
    cerrados = [
        h["realizado"]["oficial"]["frac_opt"]
        for h in sorted(historial, key=lambda x: x["mes"])
        if mes_menos(int(h["mes"]), -cfg.GAP_CLASE) <= int(mes_actual)
        and h.get("realizado") and h["realizado"].get("oficial")
    ]
    if cerrados:
        f = float(np.median(cerrados[-cfg.VENTANA_MESES_CORTE:]))
    else:
        f = float(frac_inicial)
    return float(np.clip(f, cfg.FRAC_CORTE_MIN, cfg.FRAC_CORTE_MAX))


def elegir_corte_mensual(historial, frac_inicial, mes_actual, cortes_calibracion=None):
    """Mediana acumulada de los cortes óptimos de todos los meses maduros (<= mes_actual - GAP_CLASE),
    incluyendo los meses de calibración 2019 (ej. 201908, 201910, 201911, 201912) a medida que maduran.
    Si todavía no hay meses maduros disponibles, cae en `frac_inicial`."""
    limite = mes_menos(int(mes_actual), cfg.GAP_CLASE)
    cortes = {}
    fuentes = [*(cortes_calibracion or []), *(historial or [])]
    for h in sorted(fuentes, key=lambda x: int(x.get("mes", 0))):
        mes = int(h.get("mes", 0))
        if mes <= 0 or mes > limite:
            continue
        metricas = (h.get("realizado") or {}).get("oficial") or {}
        frac = metricas.get("frac_opt")
        if frac is not None and np.isfinite(frac) and 0 <= frac <= 1:
            cortes[str(mes)] = float(frac)
    valores = list(cortes.values()) if cortes else [float(frac_inicial)]
    fraccion = float(np.clip(np.median(valores), cfg.FRAC_CORTE_MIN, cfg.FRAC_CORTE_MAX))
    return fraccion, cortes


def calcular_metricas_reales(y_baja2: np.ndarray, prob: np.ndarray, enviar: np.ndarray | None = None) -> dict:
    """Evalua un modelo sobre el target real de negocio (BAJA+2 = 1)."""
    y = np.asarray(y_baja2, dtype="int8")
    p = np.asarray(prob, dtype="float64")
    n = len(y)
    orden = np.argsort(-p, kind="stable")
    gan_acum = np.concatenate([[0.0], np.cumsum(np.where(y[orden] == 1, cfg.GANANCIA_ACIERTO, -cfg.COSTO_ESTIMULO))])
    ventana_suav = max(11, n // 300) | 1
    suav = pd.Series(gan_acum).rolling(ventana_suav, center=True, min_periods=1).mean().to_numpy()
    k_opt = int(suav.argmax())
    k_meseta = k_opt
    if suav[k_opt] > 0:
        piso = 0.99 * suav[k_opt]
        while k_meseta > 0 and suav[k_meseta - 1] >= piso:
            k_meseta -= 1
    k10 = max(1, int(0.10 * n))

    if enviar is not None:
        env = np.asarray(enviar, dtype=bool)
        gan_real = float(np.where(y[env] == 1, cfg.GANANCIA_ACIERTO, -cfg.COSTO_ESTIMULO).sum())
        n_env = int(env.sum())
    else:
        gan_real = float(suav[k_opt])
        n_env = k_opt

    auc_val = float(roc_auc_score(y, p)) if y.sum() > 0 and y.sum() < n else float("nan")
    ap_val = float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")
    curva_roc = calcular_curva_roc(y, p)

    return dict(
        n=int(n),
        n_baja2=int(y.sum()),
        tasa_baja2=round(float(y.mean()), 5),
        auc=round(auc_val, 5) if not np.isnan(auc_val) else None,
        ap=round(ap_val, 5) if not np.isnan(ap_val) else None,
        lift10=round(float(y[orden[:k10]].mean() / max(y.mean(), 1e-12)), 3),
        gan_opt_M=round(float(suav[k_opt]) / 1e6, 2),
        frac_opt=round(float(k_opt / max(n, 1)), 5),
        frac_meseta_99=float(k_meseta / max(n, 1)),
        gan_entregada_M=round(gan_real / 1e6, 2),
        n_envios=n_env,
        n_baja2_contactados=int(y[env].sum()) if enviar is not None else None,
        curva_M=[round(float(gan_acum[min(int(f * n), n)]) / 1e6, 2) for f in FR_GRID],
        curva_roc=curva_roc,
    )
