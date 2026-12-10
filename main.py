"""
================================================================================
MAIN.PY — Punto de entrada unico del pipeline productivo (Competencia 2)
================================================================================
Flujo simple en 4 comandos:

  1) Entrenar modelos iniciales SOLO con 2019 (target estricto <= 201910, cero leak):
       python3 main.py entrenar_base --dataset /ruta/a/competencia_02_pq

  2) (Opcional, pre-clase) Generar input/202001.csv..202006.csv sin clase desde tu dataset:
       python3 main.py exportar_meses --dataset /ruta/a/competencia_02_pq --desde 202001 --hasta 202006

  3) Procesar todos los meses pendientes en input/ en orden cronologico (202001 -> 202006):
       python3 main.py procesar_pendientes

  4) En clase: copiar el archivo nuevo en input/<yyyymm>.csv y procesarlo:
       python3 main.py procesar 202007
       (Opciones: --modo auto|recalibrar|score)

Que decide automaticamente en cada mes (modo `auto`, ver `config.py`):
  - Chequea calidad (columnas faltantes/nuevas/rotas/duplicados) y corrige a NaN.
  - Si un mes viene severamente roto (> 15 variables rotas, ej. 202006), lo excluye
    automaticamente de todos los futuros entrenamientos.
  - Mide drift (PSI ponderado + PSI score) y revisa si cayo el AUC de T-2.
  - Decide si reentrenar M3 o puntuar con el modelo vigente
    reutilizando los ultimos modelos sanos.
  - Cierra automaticamente T-2 cuando llega T y actualiza `output/reporte_acumulado.csv`
    + `output/reporte_produccion.html`.
================================================================================
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import gc
import shutil
import datetime
import json
import sys
import time
import warnings
from pathlib import Path
# Se conservan warnings: pueden revelar incompatibilidades o datos inesperados.

import numpy as np
import pandas as pd

import config as cfg
from src import datos, calidad, features, stacking, modelos, monitoreo, reporte, operacion, comercial, progreso, marketing


# ------------------------------------------------------------------------------
# Helpers de estado persistente (estado/*.json)
# ------------------------------------------------------------------------------
def _leer_json(path: Path, defecto):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else defecto


def _escribir_json(path: Path, obj):
    operacion.json_atomico(path, obj)


def _cargar_bundle() -> dict:
    p = cfg.ESTADO_DIR / "bundle.json"
    if not p.exists():
        raise RuntimeError("Falta inicializar el sistema. Corre primero: python3 main.py entrenar_base --dataset <ruta>")
    return _leer_json(p, {})


def _meses_excluidos() -> set[int]:
    rotos = set(int(m) for m in _leer_json(cfg.ESTADO_DIR / "meses_rotos.json", []))
    return rotos | set(cfg.MESES_EXCLUIDOS_MANUAL)


def _preparar_fuente_corregida(meses: list[int], bundle: dict, imp_base: dict | None = None) -> tuple[dict, dict]:
    """Carga los meses pedidos de estado/historia/, normaliza fechas y aplica
    chequeos + correcciones de calidad en orden cronologico estricto."""
    spec = bundle["spec"]
    ref_cal = bundle["ref_calidad"]
    refs_2019 = bundle.get("refs_calidad_2019", {})
    raw = datos.cargar_historia(meses)
    fuente_corr, chequeos = {}, {}
    prev = None
    for m in sorted(raw):
        df_m = calidad.normalizar_fechas(raw[m], spec["fechas"])
        ch = calidad.chequear_mes(df_m, refs_2019.get(str(m), ref_cal), spec["base"], mes=m, prev=prev, imp_base=imp_base)
        df_c = calidad.corregir_mes(df_m, ch, spec["base"])
        fuente_corr[m] = df_c
        chequeos[m] = ch
        prev = df_c
    return fuente_corr, chequeos


def _verificar_causalidad_features(fuente_corr: dict, spec: dict, mes_test: int) -> bool:
    """Candado anti-leak: verifica que las features de `mes_test` sean identicas
    con o sin meses futuros (mes > mes_test) en `fuente_corr`."""
    X_con = features.construir_features_mes(fuente_corr, spec, mes_test)
    solo_pasado = {m: df for m, df in fuente_corr.items() if m <= mes_test}
    X_sin = features.construir_features_mes(solo_pasado, spec, mes_test)
    return bool(np.allclose(X_con.to_numpy("float64"), X_sin.to_numpy("float64"), equal_nan=True))


# ------------------------------------------------------------------------------
# COMANDO 1: entrenar_base (SOLO 201901-201912, target estricto <= 201910)
# ------------------------------------------------------------------------------
@operacion.transaccional
def cmd_entrenar_base(ruta_dataset: str):
    if (cfg.ESTADO_DIR / "bundle.json").exists():
        raise ValueError("La base ya existe. Para reinicializar usar otra carpeta de ejecución; conservar el estado previo.")
    t0 = time.time()
    print(f"=== [entrenar_base] Inicializando pipeline SOLO con 2019 ({cfg.TRAIN_INICIAL_DESDE}..{cfg.TRAIN_INICIAL_HASTA}) ===")
    meses_2019 = datos.rango_meses(cfg.TRAIN_INICIAL_DESDE, cfg.TRAIN_INICIAL_HASTA)
    fuente_raw = datos.leer_dataset_inicial(Path(ruta_dataset), meses_2019)
    if set(fuente_raw) != set(meses_2019):
        raise ValueError(f"Faltan fotos de 2019: {sorted(set(meses_2019) - set(fuente_raw))}")
    prev_raw = None
    for mes_raw in sorted(fuente_raw):
        calidad.validar_padron(fuente_raw[mes_raw], prev_raw)
        prev_raw = fuente_raw[mes_raw]
    assert max(fuente_raw) <= cfg.TRAIN_INICIAL_HASTA, "LEAK: se leyeron meses posteriores a 201912!"

    # 1) Guardar 201901..201912 crudos en estado/historia/ (sin clase fija)
    for m, df_m in sorted(fuente_raw.items()):
        datos.guardar_mes_historia(df_m, m)
    print(f"   Historia 2019 guardada ({len(fuente_raw)} meses: {min(fuente_raw)}..{max(fuente_raw)})")

    # 2) Esquema base y referencia de calidad SOLO sobre 201901..201910
    primer_df = next(iter(fuente_raw.values()))
    spec = features.definir_spec(list(primer_df.columns))
    norm_2019 = {m: calidad.normalizar_fechas(df, spec["fechas"]) for m, df in fuente_raw.items()}
    ultimo_con_target = datos.mes_menos(cfg.TRAIN_INICIAL_HASTA, cfg.GAP_CLASE)  # 201910

    ref_cal = calidad.construir_referencia(
        [norm_2019[m] for m in sorted(norm_2019) if m <= ultimo_con_target],
        spec["base"],
    )

    # 3) Chequeos y correcciones causales en 2019
    fuente_corr, meses_rotos = {}, []
    prev = None
    refs_2019 = {}
    frames_previos = []
    for m in sorted(norm_2019):
        ref_m = calidad.construir_referencia(frames_previos or [norm_2019[m]], spec["base"])
        refs_2019[str(m)] = ref_m
        frames_previos.append(norm_2019[m])
        ch = calidad.chequear_mes(norm_2019[m], ref_m, spec["base"], mes=m, prev=prev)
        fuente_corr[m] = calidad.corregir_mes(norm_2019[m], ch, spec["base"])
        if ch["excluir_de_train"]:
            meses_rotos.append(m)
        prev = fuente_corr[m]
    _escribir_json(cfg.ESTADO_DIR / "meses_rotos.json", sorted(set(meses_rotos)))

    # 4) Clases estrictamente causales a diciembre 2019 (201911 y 201912 quedan NaN)
    clases_2019 = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=cfg.TRAIN_INICIAL_HASTA)
    meses_con_clase = [m for m, s in sorted(clases_2019.items()) if s.notna().any()]
    assert max(meses_con_clase) <= ultimo_con_target, f"LEAK: target posterior a {ultimo_con_target}!"
    print(f"   Meses con target BAJA+2 conocido a {cfg.TRAIN_INICIAL_HASTA}: {meses_con_clase[0]}..{meses_con_clase[-1]} (201911-12 sin target)")

    # 5) Test automatico de causalidad de features (borra 201911 y 201912 y compara)
    causal_ok = _verificar_causalidad_features(fuente_corr, spec, ultimo_con_target)
    assert causal_ok, "FALLO test de causalidad: alguna feature miro meses futuros!"
    print(f"   Test de causalidad de features sobre {ultimo_con_target}: OK (cero leak)")

    # 6) Scores Nivel 1 OOT para 201903..201912 (cada mes t entrena <= t - 2)
    excl = set(meses_rotos) | set(cfg.MESES_EXCLUIDOS_MANUAL)
    for m in sorted(fuente_corr):
        stacking.asegurar_nivel1_mes(m, fuente_corr, clases_2019, spec, excl, forzar=True)
    print("   Scores Nivel 1 OOT generados para 2019.")

    # 7) Construir matrices de entrenamiento 201901..201910
    cache_pct, matrices_stk = {}, {}
    cols_fe = cols_stk = None
    for m in meses_con_clase:
        X_fe = features.construir_features_mes(fuente_corr, spec, m, cache_pct=cache_pct)
        X_stk = pd.concat([X_fe, stacking.construir_features_stack(m, X_fe.index)], axis=1)
        if cols_fe is None:
            cols_fe = list(X_fe.columns)
            cols_stk = list(X_stk.columns)
        matrices_stk[m] = X_stk

    # 8) Preparar rankings históricos con la ventana disponible en cada foto (M3, M4 y M5 desde 201910).
    auc_ref_2019 = None
    frac_inicial = cfg.FRAC_CORTE_DEFAULT
    cortes_2019 = []
    rankings_meta = {}
    dir_rankings = cfg.ESTADO_DIR / "rankings_calibracion"
    dir_rankings.mkdir(parents=True, exist_ok=True)
    orig_set = set(spec["base"])
    cache_pct_extra = {}
    usar_m4 = bool(getattr(cfg, "USAR_MODELO_2", False))
    w4 = float(getattr(cfg, "PESO_MODELO_2", 0.40))
    nombre_m5 = f"M5_ensemble_m3_{int(round((1-w4)*100))}_m4_{int(round(w4*100))}"
    hilos_total = int(cfg.NUM_HILOS)
    en_par_base = usar_m4 and bool(getattr(cfg, "ENTRENAR_EN_PARALELO", False)) and hilos_total >= 2
    hilos_m3_b = max(1, hilos_total // 2) if en_par_base else hilos_total
    hilos_m4_b = max(1, hilos_total - hilos_m3_b) if en_par_base else hilos_total

    for mes_ref in (201908, 201910, 201911, 201912):
        if mes_ref not in fuente_corr:
            raise ValueError(f"Falta la foto histórica {mes_ref}")
        th_ref = datos.mes_menos(mes_ref, cfg.GAP_CLASE)
        excl_ref = {m for m in excl if m <= th_ref}
        X_ref = matrices_stk.get(mes_ref)
        if X_ref is None:
            X_fe_ref = features.construir_features_mes(fuente_corr, spec, mes_ref, cache_pct=cache_pct)
            X_ref = pd.concat([X_fe_ref, stacking.construir_features_stack(mes_ref, X_fe_ref.index)], axis=1)
        else:
            X_fe_ref = X_ref[cols_fe]

        incluir_m4_ref = usar_m4 and mes_ref >= 201910
        drifted_info_ref = []
        prob_m4 = None
        if incluir_m4_ref:
            meses_tr_ref = [
                m for m in sorted(matrices_stk)
                if m <= th_ref and m not in excl_ref and clases_2019[m].notna().any()
            ][-cfg.VENTANA_LARGA:]
            drifted_info_ref = features.detectar_vars_drift_m2(
                fuente_corr, meses_tr_ref, mes_ref, spec["base"], cfg.UMBRAL_PSI_DRIFT_M2,
            )
            drifted_vars_ref = [v for v, _ in drifted_info_ref]
            X_m4_ref = features.preparar_matriz_m2(
                X_fe_ref, fuente_corr, mes_ref, drifted_vars_ref, orig_set, cache_pct_extra,
            )
            cols_m4_ref = list(X_m4_ref.columns)
            if drifted_vars_ref:
                mats_m4_ref = {}
                for m_tr in meses_tr_ref:
                    b_dpct = features.construir_bloque_pct_drift(
                        fuente_corr, drifted_vars_ref, m_tr, matrices_stk[m_tr].index, cache_pct_extra,
                    )
                    cols_keep = [c for c in cols_m4_ref if c in matrices_stk[m_tr].columns]
                    mats_m4_ref[m_tr] = pd.concat([matrices_stk[m_tr][cols_keep], b_dpct], axis=1) if not b_dpct.empty else matrices_stk[m_tr][cols_keep]
            else:
                mats_m4_ref = matrices_stk

            def _fit_m3_ref():
                return modelos.entrenar_lgb(
                    f"ref_m3_{mes_ref}", matrices_stk, clases_2019, cols_stk, th_ref,
                    cfg.CFG_STACK_V2, cfg.SEMILLAS_OFICIAL, cfg.FRAC_CONTINUA_M3,
                    cfg.VENTANA_LARGA, excl_ref, num_hilos=hilos_m3_b, mes_objetivo=mes_ref,
                )

            def _fit_m4_ref():
                return modelos.entrenar_lgb(
                    f"ref_m4_{mes_ref}", mats_m4_ref, clases_2019, cols_m4_ref, th_ref,
                    cfg.CFG_ET_DRIFT, cfg.SEMILLAS_MODELO_2, cfg.FRAC_CONTINUA_M2,
                    cfg.VENTANA_LARGA, excl_ref, num_hilos=hilos_m4_b, mes_objetivo=mes_ref,
                )

            if en_par_base:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    fut3 = ex.submit(copy_context().run, _fit_m3_ref)
                    fut4 = ex.submit(copy_context().run, _fit_m4_ref)
                    mod_ref = fut3.result()
                    mod_m4_ref = fut4.result()
            else:
                mod_ref = _fit_m3_ref()
                mod_m4_ref = _fit_m4_ref()
            if drifted_vars_ref:
                del mats_m4_ref
                gc.collect()
            prob_m3 = mod_ref.predecir(X_ref)
            prob_m4 = mod_m4_ref.predecir(X_m4_ref)
            prob = ((1.0 - w4) * prob_m3 + w4 * prob_m4).astype("float64")
        else:
            mod_ref = modelos.entrenar_lgb(
                f"ref_{mes_ref}", matrices_stk, clases_2019, cols_stk, th_ref,
                cfg.CFG_STACK_V2, cfg.SEMILLAS_OFICIAL, cfg.FRAC_CONTINUA_M3,
                cfg.VENTANA_LARGA, excl_ref, mes_objetivo=mes_ref,
            )
            prob_m3 = mod_ref.predecir(X_ref)
            prob = prob_m3

        if mes_ref <= ultimo_con_target:
            clase_ref = clases_2019[mes_ref].reindex(X_ref.index)
            ok = clase_ref.notna().to_numpy()
            if not ok.any():
                raise ValueError(f"Sin etiquetas maduras para {mes_ref}")
            y = clase_ref.eq("BAJA+2").to_numpy(dtype="int8")
            idx_np = X_ref.index.to_numpy()
            if incluir_m4_ref:
                frac_ref = monitoreo.elegir_fraccion_corte(cortes_2019, frac_inicial, mes_actual=mes_ref)
                n_env_ref = int(round(frac_ref * len(X_ref)))
                def _eval_m(p_vec):
                    ord_v = np.lexsort((idx_np, -p_vec))
                    env_v = np.zeros(len(p_vec), dtype=bool)
                    env_v[ord_v[:n_env_ref]] = True
                    return monitoreo.calcular_metricas_reales(y[ok], p_vec[ok], env_v[ok])
                real_ref = {
                    "oficial": _eval_m(prob),
                    "stack_v2": _eval_m(prob_m3),
                    "et_drift_pruned": _eval_m(prob_m4),
                }
                metricas = real_ref["oficial"]
                cortes_2019.append(dict(
                    mes=mes_ref, n_envios=n_env_ref, frac_corte=round(frac_ref, 5),
                    modelo_oficial=nombre_m5, drifted_vars_m2=drifted_info_ref,
                    realizado=real_ref, n_simulado=n_env_ref,
                ))
                if mes_ref == ultimo_con_target:
                    auc_ref_2019 = metricas["auc"]
                print(
                    f"   Referencia OOT {mes_ref}: M5={metricas['gan_entregada_M']:.2f}M (AUC {metricas['auc']:.4f}) | "
                    f"M3={real_ref['stack_v2']['gan_entregada_M']:.2f}M (AUC {real_ref['stack_v2']['auc']:.4f}) | "
                    f"M4={real_ref['et_drift_pruned']['gan_entregada_M']:.2f}M (AUC {real_ref['et_drift_pruned']['auc']:.4f})"
                )
            else:
                metricas = monitoreo.calcular_metricas_reales(y[ok], prob[ok])
                cortes_2019.append(dict(mes=mes_ref, realizado={"oficial": metricas}))
                if mes_ref == ultimo_con_target:
                    auc_ref_2019 = metricas["auc"]
                print(f"   Referencia OOT {mes_ref}: AUC={metricas['auc']} | GanOpt={metricas['gan_opt_M']}M | Corte={metricas['frac_opt']:.2%}")
        else:
            df_rk = pd.DataFrame({cfg.ID_COL: X_ref.index, "probabilidad": prob})
            if incluir_m4_ref:
                df_rk["prob_stack_v2"] = prob_m3
                df_rk["prob_et_drift_pruned"] = prob_m4
                rankings_meta[str(mes_ref)] = dict(modelo_oficial=nombre_m5, drifted_vars_m2=drifted_info_ref)
            operacion.escribir_atomico(dir_rankings / f"{mes_ref}.csv", lambda p, d=df_rk: d.to_csv(p, index=False))

    # 9) Entrenar M3 (y M4 inicial) con las etiquetas maduras de 2019.
    carpeta_mods = cfg.ESTADO_DIR / "modelos"
    if usar_m4:
        def _fit_m3_init():
            return modelos.entrenar_lgb(
                "stack_v2", matrices_stk, clases_2019, cols_stk, ultimo_con_target,
                cfg.CFG_STACK_V2, cfg.SEMILLAS_OFICIAL, cfg.FRAC_CONTINUA_M3,
                cfg.VENTANA_LARGA, excl, num_hilos=hilos_m3_b, mes_objetivo=cfg.TRAIN_INICIAL_HASTA,
            )

        def _fit_m4_init():
            return modelos.entrenar_lgb(
                "et_drift_pruned", matrices_stk, clases_2019, cols_fe, ultimo_con_target,
                cfg.CFG_ET_DRIFT, cfg.SEMILLAS_MODELO_2, cfg.FRAC_CONTINUA_M2,
                cfg.VENTANA_LARGA, excl, num_hilos=hilos_m4_b, mes_objetivo=cfg.TRAIN_INICIAL_HASTA,
            )

        if en_par_base:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fut3 = ex.submit(copy_context().run, _fit_m3_init)
                fut4 = ex.submit(copy_context().run, _fit_m4_init)
                m3 = fut3.result()
                m4_init = fut4.result()
        else:
            m3 = _fit_m3_init()
            m4_init = _fit_m4_init()
        modelos.guardar_modelo(m3, carpeta_mods)
        modelos.guardar_modelo(m4_init, carpeta_mods)
    else:
        m3 = modelos.entrenar_lgb(
            "stack_v2", matrices_stk, clases_2019, cols_stk, ultimo_con_target,
            cfg.CFG_STACK_V2, cfg.SEMILLAS_OFICIAL, cfg.FRAC_CONTINUA_M3,
            cfg.VENTANA_LARGA, excl, mes_objetivo=cfg.TRAIN_INICIAL_HASTA,
        )
        modelos.guardar_modelo(m3, carpeta_mods)
    imp_base = m3.importancia_por_variable_base()
    # Congelar el stack entero al corte de diciembre de 2019. Las señales
    # históricas OOT anteriores al corte son las mismas en ambas estrategias.
    congelado = cfg.ESTADO_DIR / "congelado"
    modelos.guardar_modelo(m3, congelado)
    for nombre in ("n1_largo", "n1_corto"):
        modelos.guardar_modelo(modelos.cargar_modelo(nombre, cfg.ESTADO_DIR / "nivel1_modelos"), congelado)
    shutil.copytree(cfg.ESTADO_DIR / "nivel1", cfg.ESTADO_DIR / "nivel1_congelado")

    # 10) Perfil de referencia de drift (SOLO 201901..201910)
    muestra_scores = np.concatenate([
        m3.predecir(matrices_stk[m].sample(min(5000, len(matrices_stk[m])), random_state=m))
        for m in meses_con_clase
    ])
    perfil_drift = monitoreo.construir_perfil_drift(
        [fuente_corr[m].sample(min(5000, len(fuente_corr[m])), random_state=m) for m in meses_con_clase],
        spec["base"],
        muestra_scores,
    )

    bundle = dict(
        version_estado=2,
        congelado_corte=cfg.TRAIN_INICIAL_HASTA,
        creado_en=time.strftime("%Y-%m-%d %H:%M:%S"),
        train_inicial=[cfg.TRAIN_INICIAL_DESDE, ultimo_con_target],
        auc_ref_2019=auc_ref_2019,
        causal_ok=causal_ok,
        spec=spec,
        cols_fe=cols_fe,
        cols_stk=cols_stk,
        ref_calidad=ref_cal,
        refs_calidad_2019=refs_2019,
        cortes_calibracion=cortes_2019,
        rankings_meta=rankings_meta,
        perfil_drift=perfil_drift,
        imp_base=imp_base,
        frac_inicial=frac_inicial,
    )
    _escribir_json(cfg.ESTADO_DIR / "bundle.json", bundle)
    print(f"=== [entrenar_base] Listo en {time.time() - t0:.1f}s | Bundle guardado en estado/bundle.json ===")


# ------------------------------------------------------------------------------
# COMANDO AUXILIAR: exportar_meses (genera input/202001..202006.csv SIN clase)
# ------------------------------------------------------------------------------
def cmd_exportar_meses(ruta_dataset: str, desde: int, hasta: int):
    meses = datos.rango_meses(desde, hasta)
    fuente = datos.leer_dataset_inicial(Path(ruta_dataset), meses)
    cfg.INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for m, df in sorted(fuente.items()):
        out = cfg.INPUT_DIR / f"{m}.csv"
        d = df.reset_index()
        if cfg.CLASE_COL in d.columns:
            d = d.drop(columns=[cfg.CLASE_COL])
        operacion.escribir_atomico(out, lambda p: d.to_csv(p, sep=",", index=False))
        print(f"   Exportado {out} ({len(d):,} filas, sin clase)")


# ------------------------------------------------------------------------------
# COMANDO 4 (y automatico en procesar): cerrar mes T-2 cuando llega T
# ------------------------------------------------------------------------------
@operacion.transaccional
def cmd_cerrar(mes: int, regenerar_rep: bool = True) -> bool:
    """Completa metricas reales (AUC, Ganancia entregada, Ganancia optima) de `mes`
    cuando ya existen `mes+1` y `mes+2` en estado/historia/."""
    mes = int(mes)
    m1, m2 = datos.mes_menos(mes, -1), datos.mes_menos(mes, -2)
    hist_meses = set(datos.meses_en_historia())
    if not ({mes, m1, m2} <= hist_meses):
        return False

    fuente_validada = datos.cargar_historia([mes, m1, m2])
    calidad.validar_padron(fuente_validada[m1], fuente_validada[mes])
    calidad.validar_padron(fuente_validada[m2], fuente_validada[m1])
    hist_path = cfg.ESTADO_DIR / "historial.json"
    historial = _leer_json(hist_path, [])
    entrada = next((h for h in historial if int(h["mes"]) == mes), None)
    if entrada is None:
        ranking = cfg.ESTADO_DIR / "rankings_calibracion" / f"{mes}.csv"
        if not ranking.exists():
            return False
        bundle = _cargar_bundle()
        df_rk = pd.read_csv(ranking).set_index(cfg.ID_COL)
        scores = df_rk["probabilidad"]
        fuente_3 = datos.cargar_historia([mes, m1, m2])
        clase = datos.calcular_clase_ternaria(fuente_3, hasta_mes=m2)[mes].reindex(df_rk.index)
        ok = clase.notna().to_numpy()
        if not ok.any():
            return False
        y_b2_h = clase.eq("BAJA+2").to_numpy(dtype="int8")
        idx_h = df_rk.index.to_numpy()
        # Recrear el cupo disponible al scorear este ranking histórico.
        frac = monitoreo.elegir_fraccion_corte(
            bundle.get("cortes_calibracion", []), bundle["frac_inicial"], mes_actual=mes
        )
        n_envios = int(round(frac * len(df_rk)))

        def _eval_rk(p_vec):
            ord_v = np.lexsort((idx_h, -p_vec))
            env_v = np.zeros(len(p_vec), dtype=bool)
            env_v[ord_v[:n_envios]] = True
            return monitoreo.calcular_metricas_reales(y_b2_h[ok], p_vec[ok], env_v[ok])

        real_hist = {"oficial": _eval_rk(scores.to_numpy())}
        for col in df_rk.columns:
            if col.startswith("prob_"):
                real_hist[col[5:]] = _eval_rk(df_rk[col].to_numpy())
        metricas = real_hist["oficial"]
        meta_rk = (bundle.get("rankings_meta") or {}).get(str(mes)) or {}
        cortes = [c for c in bundle.get("cortes_calibracion", []) if int(c["mes"]) != mes]
        cortes.append(dict(
            mes=mes, n_envios=n_envios, frac_corte=round(frac, 5),
            modelo_oficial=meta_rk.get("modelo_oficial", "stack_v2"),
            drifted_vars_m2=meta_rk.get("drifted_vars_m2", []),
            realizado=real_hist, n_simulado=n_envios,
        ))
        bundle["cortes_calibracion"] = cortes
        _escribir_json(cfg.ESTADO_DIR / "bundle.json", bundle)
        print(f"   [Corte histórico {mes}] M5={metricas['gan_entregada_M']:.2f}M (AUC {metricas['auc']}) | Corte={metricas['frac_opt']:.2%}")
        if regenerar_rep:
            reporte.generar_reportes(historial, sorted(_meses_excluidos()), bundle)
        return True

    csv_out = cfg.OUTPUT_DIR / f"churn_{mes}.csv"
    if not csv_out.exists():
        return False

    fuente_3 = datos.cargar_historia([mes, m1, m2])
    clase = datos.calcular_clase_ternaria(fuente_3, hasta_mes=m2)[mes]
    df_out = comercial.leer_salida(csv_out).set_index(cfg.ID_COL)
    c_al = clase.reindex(df_out.index)
    ok = c_al.notna().to_numpy()
    if not ok.any():
        return False
    y_b2 = (c_al == "BAJA+2").to_numpy().astype("int8")

    realizado = {}
    realizado["oficial"] = monitoreo.calcular_metricas_reales(
        y_b2[ok], df_out["probabilidad"].to_numpy()[ok], df_out["enviar"].to_numpy()[ok]
    )
    k_of = int(df_out["enviar"].sum())
    es_solo_stack = entrada.get("modelo_oficial") == "stack_v2"
    for col in df_out.columns:
        if col.startswith("prob_") and not (es_solo_stack and col == "prob_stack_v2"):
            nombre_alt = col[5:]
            p_alt = df_out[col].to_numpy()
            ord_alt = np.lexsort((df_out.index.to_numpy(), -p_alt))
            env_alt = np.zeros(len(p_alt), dtype=bool)
            env_alt[ord_alt[:k_of]] = True
            realizado[nombre_alt] = monitoreo.calcular_metricas_reales(y_b2[ok], p_alt[ok], env_alt[ok])

    entrada["realizado"] = realizado
    _escribir_json(hist_path, historial)
    r_of = realizado["oficial"]
    print(f"   [Cierre automatico {mes}] AUC={r_of['auc']} | Gan entregada={r_of['gan_entregada_M']:.1f}M | Gan opt={r_of['gan_opt_M']:.1f}M")

    if regenerar_rep:
        bundle = _cargar_bundle()
        reporte.generar_reportes(historial, sorted(_meses_excluidos()), bundle)
    return True


# ------------------------------------------------------------------------------
# COMANDO 2: procesar <yyyymm> (decide auto si recalibrar o solo scorear)
# ------------------------------------------------------------------------------
def _procesar_mes(mes: int, modo: str | None = None, forzar: bool = False):
    t0 = time.time()
    progreso.etapa("validacion", "Revisando el mes, los clientes y el formato del CSV.")
    mes = int(mes)
    bundle = _cargar_bundle()
    spec = bundle["spec"]
    if bundle.get('version_estado', 1) < 2:
        raise ValueError("Estado anterior sin stack congelado. Inicializar esta versión en una copia nueva con las fotos de 2019.")

    # 1) Control de consigna: cada archivo se procesa UNA sola vez
    proc_path = cfg.ESTADO_DIR / "procesados.json"
    procesados = set(int(x) for x in _leer_json(proc_path, []))
    csv_in = cfg.INPUT_DIR / f"{mes}.csv"
    csv_out = cfg.OUTPUT_DIR / f"churn_{mes}.csv"

    if mes in procesados:
        if forzar:
            raise ValueError("No se reprocesan meses confirmados contra modelos futuros. Restaurar un checkpoint previo en otra copia.")
        print(f"[AVISO] El mes {mes} ya está completo; no se procesa nuevamente.")
        return None
    operacion.validar_secuencia(mes, procesados)
    if not csv_in.exists():
        raise FileNotFoundError(f"No se encontro el archivo de entrada: {csv_in}")

    print(f"\n================ PROCESANDO MES {mes} ({csv_in.name}) ================")

    # 2) Leer input/<yyyymm>.csv (sin clase) y guardarlo crudo en estado/historia/
    identidad_archivo = (csv_in.stat().st_size, csv_in.stat().st_mtime_ns)
    df_nuevo = datos.leer_csv_mes(csv_in, mes_esperado=mes)
    anterior = datos.mes_menos(mes, 1)
    prev = datos.cargar_historia([anterior]).get(anterior)
    if prev is None:
        raise ValueError(f"Falta la foto anterior {anterior}; no se puede validar el padrón.")
    control_padron = calidad.validar_padron(df_nuevo.set_index(cfg.ID_COL), prev)
    datos.guardar_mes_historia(df_nuevo, mes)
    print(f"[{time.time()-t0:5.1f}s] Leido {csv_in.name}: {len(df_nuevo):,} clientes, {df_nuevo.shape[1]} columnas")

    # El padrón ya fue validado; el cierre se realiza después del chequeo de variables.

    # 4) Cargar ventana de meses necesarios y aplicar chequeos + correcciones de calidad
    progreso.etapa("calidad", "Revisando variables y completando las etiquetas de T−2.")
    desde = datos.mes_menos(mes, cfg.VENTANA_LARGA + cfg.GAP_CLASE + 4)
    meses_ventana = [m for m in datos.rango_meses(desde, mes) if m in set(datos.meses_en_historia())]
    fuente_corr, chequeos = _preparar_fuente_corregida(meses_ventana, bundle, imp_base=bundle["imp_base"])
    ch_mes = chequeos[mes]
    ch_mes['padron'] = control_padron
    cmd_cerrar(datos.mes_menos(mes, cfg.GAP_CLASE), regenerar_rep=False)
    bundle = _cargar_bundle()

    rotos_guardados = set(int(m) for m in _leer_json(cfg.ESTADO_DIR / "meses_rotos.json", []))
    if ch_mes["excluir_de_train"]:
        rotos_guardados.add(mes)
        _escribir_json(cfg.ESTADO_DIR / "meses_rotos.json", sorted(rotos_guardados))
    excluidos = rotos_guardados | set(cfg.MESES_EXCLUIDOS_MANUAL)
    min_ffill = int(getattr(cfg, "FFILL_SOLO_ESTADO_MIN_ROTAS", 20))
    df_estado_mes = None
    cols_ffill_mes = []
    if len(ch_mes["rotas"]) >= min_ffill and anterior in fuente_corr:
        df_estado_mes, cols_ffill_mes = calidad.aplicar_ffill_solo_estado(
            fuente_corr[mes], fuente_corr[anterior], ch_mes["rotas"],
        )
    ch_mes["ffill_solo_estado"] = bool(cols_ffill_mes)
    ch_mes["n_ffill_estado"] = len(cols_ffill_mes)
    ch_mes["ffill_desde"] = int(anterior) if cols_ffill_mes else None

    print(
        f"[{time.time()-t0:5.1f}s] Calidad {mes}: {ch_mes['n_rotas']} rotas, {len(ch_mes['faltantes'])} faltantes, {len(ch_mes['nuevas'])} nuevas"
        + (" [EXCLUIDO de futuros trains]" if ch_mes["excluir_de_train"] else "")
        + (f" [FFILL solo-estado activo en {len(cols_ffill_mes)} cols desde {anterior}]" if cols_ffill_mes else "")
    )

    if ch_mes["n_rotas"]:
        if cols_ffill_mes:
            progreso.aviso(
                f"Se detectaron {ch_mes['n_rotas']} variables rotas (≥ {min_ffill}): contingencia forward fill solo de estado activa "
                f"(niveles recuperados desde {anterior}; variaciones en NaN)."
                + (" Este mes queda excluido de futuros entrenamientos." if ch_mes["excluir_de_train"] else "")
            )
        else:
            progreso.aviso(f"Se detectaron {ch_mes['n_rotas']} variables rotas: se reemplazan por valores faltantes para puntuar."
                           + (" Este mes queda excluido de futuros entrenamientos." if ch_mes["excluir_de_train"] else ""))

    # 5) Clases estrictamente causales usando SOLO meses <= mes (candado anti-leak)
    clases = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=mes)
    train_posible = datos.mes_menos(mes, cfg.GAP_CLASE)

    # 6) Actualizar Nivel 1 OOT para meses faltantes hasta `mes`
    progreso.etapa("auxiliares", "Actualizando los dos LightGBM auxiliares: ventanas de 6 y 3 meses elegibles.")
    recuperaciones = []
    n1 = stacking.asegurar_nivel1_mes(mes, fuente_corr, clases, spec, excluidos, forzar=False, df_pred=df_estado_mes)
    if n1 is None:
        raise ValueError("Sin señal de Nivel 1 para el mes actual.")
    if n1.attrs.get('recuperacion'):
        recuperaciones.append(n1.attrs['recuperacion'])
        progreso.aviso('No se pudieron actualizar los auxiliares. Se sigue con el último par válido; revisar el detalle antes del próximo mes.', n1.attrs['recuperacion'])

    # 7) Construir features del mes actual `mes`
    progreso.etapa("features", "Construyendo historia y variables bancarias; midiendo cambios en los datos.")
    cache_pct = {}
    X_fe_mes = features.construir_features_mes(
        fuente_corr, spec, mes, cache_pct=cache_pct,
        df_estado=df_estado_mes, cols_ffill=cols_ffill_mes,
    )
    X_stk_only = stacking.construir_features_stack(mes, X_fe_mes.index)
    X_mes = pd.concat([X_fe_mes, X_stk_only], axis=1)

    # 8) Medir drift y alarmas ANTES de decidir si recalibrar (100% causal, usando modelo vigente)
    carpeta_mods = cfg.ESTADO_DIR / "modelos"
    mod_vigente = modelos.cargar_modelo("stack_v2", carpeta_mods)
    score_previo = mod_vigente.predecir(X_mes)
    drift = monitoreo.calcular_drift(fuente_corr[mes], score_previo, bundle["perfil_drift"], bundle["imp_base"])
    alarma = monitoreo.evaluar_alarmas(drift, ch_mes)

    hist_path = cfg.ESTADO_DIR / "historial.json"
    historial = _leer_json(hist_path, [])
    decision = monitoreo.decidir_recalibracion(
        mes=mes,
        drift=drift,
        alarma=alarma,
        historial=historial,
        ultimo_train_hasta=mod_vigente.train_hasta,
        auc_ref_2019=bundle.get("auc_ref_2019"),
        meses_excluidos=excluidos,
        modo_override=modo,
    )
    print(f"[{time.time()-t0:5.1f}s] Drift: PSI_pond={drift['psi_ponderado']} | PSI_score={drift['psi_score']} | Alarma={alarma['nivel']}")
    print(f"[{time.time()-t0:5.1f}s] DECISION -> {decision['accion'].upper()}: {decision['motivo']}")

    # 9) Puntuar con M3 (+ Modelo 2 ET_drift_pruned en paralelo) y reentrenar si la política lo indica.
    usar_m2 = bool(getattr(cfg, "USAR_MODELO_2", False))
    progreso.etapa(
        "m3",
        (("Reentrenando M3 y M4 en paralelo." if getattr(cfg, "ENTRENAR_EN_PARALELO", True)
          else "Reentrenando M3 y M4 en secuencia.") if usar_m2 else "Reentrenando el modelo final M3.")
        if decision["accion"] != "score"
        else "La política conserva los modelos vigentes: no corresponde reentrenarlos.",
    )
    progreso.emitir("decision", accion=decision["accion"], detalle=decision["motivo"])
    tm = time.time()
    m3 = mod_vigente
    m2 = None
    m2_path = carpeta_mods / "et_drift_pruned.json"
    if usar_m2 and m2_path.exists():
        try:
            m2 = modelos.cargar_modelo("et_drift_pruned", carpeta_mods)
        except Exception:
            m2 = None

    m2_vigente = m2

    def registrar_fallo_m4(error):
        accion = "se usó el último M4 válido" if m2_vigente is not None else "no hay M4 válido; se usa M3 solo"
        detalle = f"M4: {accion}. {type(error).__name__}: {error}"
        recuperaciones.append(detalle)
        progreso.aviso("No se pudo actualizar M4; " + accion + ". Revisar la causa antes del próximo mes.", detalle)

    drifted_m2_info = []
    cache_pct_extra = {}
    orig_set = set(spec["base"])
    X_m2_mes = X_fe_mes
    t_m3_train = 0.0
    t_m2_train = 0.0
    t_par_wall = 0.0

    if decision["accion"] != "score":
        try:
            operacion.verificar_presupuesto()
            t_prep = time.time()
            meses_train_cand = [
                m for m in sorted(fuente_corr)
                if m <= train_posible and m not in excluidos and clases[m].notna().any()
            ][-cfg.VENTANA_LARGA:]

            cols_m2 = None
            drifted_vars_m2 = []
            if usar_m2:
                drifted_m2_info = features.detectar_vars_drift_m2(
                    fuente_corr, meses_train_cand, mes, spec["base"], cfg.UMBRAL_PSI_DRIFT_M2,
                )
                drifted_vars_m2 = [v for v, _ in drifted_m2_info]
                X_m2_mes = features.preparar_matriz_m2(
                    X_fe_mes, fuente_corr, mes, drifted_vars_m2, orig_set, cache_pct_extra,
                )
                cols_m2 = list(X_m2_mes.columns)

            # Una sola copia en RAM por mes (compartida por M3 y M2; evita 3x uso de memoria/swap)
            matrices_train = {}
            for m in meses_train_cand:
                X_fe = features.construir_features_mes(fuente_corr, spec, m, cache_pct=cache_pct)
                bloques = [X_fe, stacking.construir_features_stack(m, X_fe.index)]
                if drifted_vars_m2:
                    b_dpct = features.construir_bloque_pct_drift(fuente_corr, drifted_vars_m2, m, X_fe.index, cache_pct_extra)
                    if not b_dpct.empty:
                        bloques.append(b_dpct)
                matrices_train[m] = pd.concat(bloques, axis=1)
                del X_fe, bloques

            if usar_m2:
                print(
                    f"[{time.time()-t0:5.1f}s] Prep matrices ({time.time()-t_prep:.1f}s, 1 copia RAM) | "
                    f"M4 drift PSI>{cfg.UMBRAL_PSI_DRIFT_M2}: {len(drifted_vars_m2)} vars {drifted_m2_info[:5]} -> "
                    f"reemplazadas por dpct_*+lags/deltas ({len(cols_m2)} cols)"
                )

            hilos_total = int(cfg.NUM_HILOS)
            en_paralelo = usar_m2 and bool(getattr(cfg, "ENTRENAR_EN_PARALELO", False)) and hilos_total >= 2
            hilos_m3 = max(1, hilos_total // 2) if en_paralelo else hilos_total
            hilos_m2 = max(1, hilos_total - hilos_m3) if en_paralelo else hilos_total

            def _fit_m3():
                t_a = time.time()
                mod = modelos.entrenar_lgb(
                    nombre="stack_v2", matrices_train=matrices_train, clases=clases,
                    cols=bundle["cols_stk"], train_hasta=train_posible, cfg_modelo=cfg.CFG_STACK_V2,
                    semillas=cfg.SEMILLAS_OFICIAL, frac_continua=cfg.FRAC_CONTINUA_M3,
                    ventana=cfg.VENTANA_LARGA, meses_excluidos=excluidos,
                    num_hilos=hilos_m3, mes_objetivo=mes,
                )
                return mod, time.time() - t_a

            def _fit_m2():
                t_a = time.time()
                mod = modelos.entrenar_lgb(
                    nombre="et_drift_pruned", matrices_train=matrices_train, clases=clases,
                    cols=cols_m2, train_hasta=train_posible, cfg_modelo=cfg.CFG_ET_DRIFT,
                    semillas=cfg.SEMILLAS_MODELO_2, frac_continua=cfg.FRAC_CONTINUA_M2,
                    ventana=cfg.VENTANA_LARGA, meses_excluidos=excluidos,
                    num_hilos=hilos_m2, mes_objetivo=mes,
                )
                mod.drifted_vars = list(drifted_vars_m2)
                return mod, time.time() - t_a

            t_par0 = time.time()
            if en_paralelo:
                print(f"[{time.time()-t0:5.1f}s] Entrenando EN PARALELO: M3 ({hilos_m3} hilos) + M4 ET_drift_pruned ({hilos_m2} hilos)...")
                with ThreadPoolExecutor(max_workers=2) as ex:
                    fut_m3 = ex.submit(copy_context().run, _fit_m3)
                    fut_m2 = ex.submit(copy_context().run, _fit_m2)
                    m3_new, t_m3_train = fut_m3.result()
                    try:
                        m2_new, t_m2_train = fut_m2.result()
                    except (TimeoutError, ValueError, modelos.lgb.basic.LightGBMError, MemoryError) as e2:
                        m2_new, t_m2_train = None, 0.0
                        registrar_fallo_m4(e2)
            else:
                print(f"[{time.time()-t0:5.1f}s] Entrenando M3 ({hilos_m3} hilos) y luego M4 ET_drift_pruned ({hilos_m2} hilos)...")
                m3_new, t_m3_train = _fit_m3()
                m2_new = None
                if usar_m2:
                    try:
                        m2_new, t_m2_train = _fit_m2()
                    except (TimeoutError, ValueError, modelos.lgb.basic.LightGBMError, MemoryError) as e2:
                        m2_new, t_m2_train = None, 0.0
                        registrar_fallo_m4(e2)
            t_par_wall = time.time() - t_par0
            del matrices_train
            gc.collect()

            prueba = m3_new.predecir(X_mes)
            if not (np.isfinite(prueba) & (prueba >= 0) & (prueba <= 1)).all():
                raise ValueError("El modelo recalibrado devolvió scores inválidos.")
            if m2_new is not None:
                try:
                    prueba_m2 = m2_new.predecir(X_m2_mes)
                    if not (np.isfinite(prueba_m2) & (prueba_m2 >= 0) & (prueba_m2 <= 1)).all():
                        raise ValueError("El M4 recalibrado devolvió scores inválidos.")
                except (TimeoutError, ValueError, modelos.lgb.basic.LightGBMError, MemoryError) as e2:
                    registrar_fallo_m4(e2)
                else:
                    m2 = m2_new
            m3 = m3_new
            print(
                f"[{time.time()-t0:5.1f}s] Entrenamiento listo -> pared={t_par_wall:.1f}s "
                f"(M3={t_m3_train:.1f}s, M4={t_m2_train:.1f}s, ahorro paralelo={max(0.0, t_m3_train + t_m2_train - t_par_wall):.1f}s)"
            )
        except (TimeoutError, ValueError, modelos.lgb.basic.LightGBMError, MemoryError) as e:
            m3 = mod_vigente
            recuperaciones.append(f"M3: se usó el último modelo válido. {type(e).__name__}: {e}")
            decision = {**decision, "accion": "respaldo", "motivo": recuperaciones[-1]}
            progreso.aviso("No se pudo completar el nuevo M3. Se calcularán los scores con el último M3 válido; la campaña puede continuar. Revisar la causa antes del próximo mes.", recuperaciones[-1])
    # Un error de persistencia debe revertir la transacción completa; no es
    # una falla recuperable de entrenamiento.
    if m3 is not mod_vigente:
        modelos.guardar_modelo(m3, carpeta_mods)
    if m2 is not None and m2 is not m2_vigente:
        modelos.guardar_modelo(m2, carpeta_mods)
    if usar_m2 and m2 is not None:
        # El respaldo conserva su esquema, aunque el drift detectado haya cambiado.
        X_m2_mes = features.preparar_matriz_m2(X_fe_mes, fuente_corr, mes, m2.drifted_vars, orig_set, cache_pct_extra)

    progreso.etapa("scores", (
        "Calculando los scores de M3 y M4, combinándolos en M5 y puntuando con el congelado de 2019."
        if usar_m2 and m2 is not None else
        "Calculando los scores de M3 y del congelado de 2019."
    ))
    prob_m3 = m3.predecir(X_mes)
    preds = {}
    modelo_oficial_nombre = "stack_v2"
    w2 = 0.0
    if usar_m2 and m2 is not None:
        w2 = float(getattr(cfg, "PESO_MODELO_2", 0.40))
        prob_m2 = m2.predecir(X_m2_mes)
        prob_oficial = ((1.0 - w2) * prob_m3 + w2 * prob_m2).astype("float64")
        preds["stack_v2"] = prob_m3
        preds["et_drift_pruned"] = prob_m2
        modelo_oficial_nombre = f"M5_ensemble_m3_{int(round((1-w2)*100))}_m4_{int(round(w2*100))}"
    else:
        prob_oficial = prob_m3

    tf = time.monotonic()
    stack_fijo = stacking.puntuar_congelado(mes, fuente_corr, spec, df_pred=df_estado_mes)
    m3_fijo = modelos.cargar_modelo("stack_v2", cfg.ESTADO_DIR / "congelado")
    if m3_fijo.train_hasta > datos.mes_menos(cfg.TRAIN_INICIAL_HASTA, cfg.GAP_CLASE):
        raise ValueError("M3 congelado supera el corte inicial.")
    prob_fijo = m3_fijo.predecir(pd.concat([X_fe_mes, stack_fijo], axis=1))
    preds["congelado_2019"] = prob_fijo
    tiempo_fijo = time.monotonic() - tf
    tiempos_modelos = {
        "stack_v2": round(t_m3_train if t_m3_train else (time.time() - tm - tiempo_fijo), 2),
        "et_drift_pruned": round(t_m2_train, 2),
        "paralelo_wall": round(t_par_wall, 2),
        "congelado_2019": round(tiempo_fijo, 2),
    }
    meses_usados = {"stack_v2": m3.meses_train}
    if m2 is not None:
        meses_usados["et_drift_pruned"] = m2.meses_train
    train_efectivo = m3.train_hasta

    # Candado final anti-leak sobre el mes entrenado efectivo
    max_train = max(meses_usados["stack_v2"])
    gap_ok = datos.mes_menos(max_train, -cfg.GAP_CLASE) <= mes
    assert gap_ok, f"LEAK detectado: max_train={max_train} para mes={mes}"

    # 10) Score oficial y corte causal R2 (mediana acumulada de meses maduros 2019+ <= T-2)
    frac_inicial_cupo = cfg.FRAC_CORTE_DEFAULT
    frac_corte, cortes_usados = monitoreo.elegir_corte_mensual(
        historial, frac_inicial_cupo, mes_actual=mes,
        cortes_calibracion=bundle.get("cortes_calibracion"),
    )
    fuente_corte = "mediana_acumulada_maduros"
    print(f"   Cupo: {frac_corte:.2%} ({fuente_corte}; meses={list(cortes_usados)})")
    n_clientes = len(X_mes)
    k_envios = int(round(frac_corte * n_clientes))

    # 11) Exportar output/churn_<yyyymm>.csv (formato consigna + valor comercial)
    progreso.etapa("campana", "Priorizando clientes, explicando los scores y validando el CSV de campaña.")
    orden = np.lexsort((X_mes.index.to_numpy(), -prob_oficial))
    enviar = np.zeros(n_clientes, dtype="int8")
    enviar[orden[:k_envios]] = 1

    rank_pos = np.empty(n_clientes, dtype="int32")
    rank_pos[orden] = np.arange(1, n_clientes + 1)
    pct_riesgo = rank_pos / max(n_clientes, 1)
    segmento = np.where(
        rank_pos <= int(np.ceil(k_envios / 2)), "Critico",
        np.where(rank_pos <= k_envios, "Alto",
                 np.where(pct_riesgo <= 0.10, "Medio", "Bajo"))
    )
    d1_rk = X_stk_only["stk_rank_delta1"].to_numpy("float32") if "stk_rank_delta1" in X_stk_only.columns else np.full(n_clientes, np.nan)
    tendencia = np.where(np.isnan(d1_rk), "Sin_historia", np.where(d1_rk > 0.05, "Subiendo", np.where(d1_rk < -0.05, "Bajando", "Estable")))
    saldo = fuente_corr[mes]["mcuentas_saldo"].reindex(X_mes.index).to_numpy("float64") if "mcuentas_saldo" in fuente_corr[mes].columns else np.full(n_clientes, np.nan)

    m4_activo = m2 if (usar_m2 and m2 is not None and w2 > 0.0) else None
    inicio_motivos = time.time()
    motivos = m3.motivos_contacto(
        X_mes.iloc[orden[:k_envios]],
        spec["base"],
        m4=m4_activo,
        X_m4=X_m2_mes.iloc[orden[:k_envios]] if m4_activo is not None else None,
        peso_m4=w2,
    ).reindex(X_mes.index)
    print(f"   Motivos del score para {k_envios:,} contactos: {time.time()-inicio_motivos:.1f}s")
    df_out = pd.DataFrame({
        cfg.ID_COL: X_mes.index.to_numpy(),
        "probabilidad": prob_oficial,
        "enviar": enviar,
        "rank_riesgo": rank_pos,
        "segmento_riesgo": segmento,
        "tendencia_riesgo": tendencia,
        "stk_rank": X_stk_only["stk_rank"].to_numpy(),
        "stk_rank_lag1": X_stk_only["stk_rank_lag1"].to_numpy(),
        "stk_rank_delta1": d1_rk,
        "saldo_cuentas": saldo,
        "prioridad_comercial": np.where(enviar == 1, np.where(segmento == "Critico", "1 · Alta", "2 · Media"), "Sin contacto"),
        "indice_score_saldo": np.round(prob_oficial * np.maximum(saldo, 0.0), 2),
        **{col: motivos[col].to_numpy() for col in motivos},
        **{f"prob_{k}": v for k, v in preds.items()},
    }).sort_values("rank_riesgo").reset_index(drop=True)

    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    inicio_mkt = time.time()
    analisis_mkt = marketing.construir_analisis_marketing(
        mes=mes,
        m3=m3,
        X_mes=X_mes,
        fuente_mes=fuente_corr[mes],
        fuente_prev=fuente_corr.get(anterior),
        df_out=df_out,
        spec=spec,
        output_dir=cfg.OUTPUT_DIR,
        m4=m4_activo,
        X_m4_mes=X_m2_mes if m4_activo is not None else None,
        peso_m4=w2,
    )
    etiquetas_mkt = marketing.etiquetas_para_csv(analisis_mkt, df_out[cfg.ID_COL])
    for col in etiquetas_mkt.columns:
        df_out[col] = etiquetas_mkt[col].array
    if analisis_mkt is not None:
        marketing.guardar_analisis_marketing(mes, analisis_mkt)
        print(
            f"   Clustering marketing ({analisis_mkt.get('modelo_explicado', 'M3')} · "
            f"{analisis_mkt['k_clusters']} clusters, "
            f"{analisis_mkt['metodo_proyeccion']}): {time.time()-inicio_mkt:.1f}s"
        )

    comercial.validar_salida(df_out, X_mes.index, k_envios)
    operacion.escribir_atomico(csv_out, lambda p: df_out.to_csv(p, sep=",", index=False))
    comercial.validar_salida(comercial.leer_salida(csv_out), X_mes.index, k_envios)

    progreso.etapa("publicacion", "Generando el dashboard y publicando las salidas. El mes se confirma al terminar.")
    # 12) Solapamiento y reporte acumulativo
    top_of = set(df_out.loc[df_out["enviar"] == 1, cfg.ID_COL])
    solape = {
        k: round(len(top_of & set(X_mes.index[np.lexsort((X_mes.index.to_numpy(), -v))[:k_envios]])) / max(k_envios, 1), 4)
        for k, v in preds.items()
    }

    tiempo_total = round(time.time() - t0, 1)
    registro = dict(
        mes=mes,
        recuperaciones=recuperaciones,
        comercial=comercial.resumir(df_out),
        salida_validada=True,
        nivel1_train_hasta=n1.attrs.get('train_hasta'),
        congelado_train_hasta=m3_fijo.train_hasta,
        modelo_oficial=modelo_oficial_nombre,
        n_semillas_m3=len(m3.boosters),
        drifted_vars_m2=drifted_m2_info,
        drifted_vars_m2_usadas=list(m2.drifted_vars) if m2 is not None else [],
        m4_train_hasta=m2.train_hasta if m2 is not None else None,
        frac_continua_m3=m3.frac_continua,
        decision=decision["accion"],
        motivo_decision=decision["motivo"],
        train_hasta=int(train_efectivo),
        meses_train=meses_usados.get("stack_v2", []),
        gap_ok=gap_ok,
        tiempos_modelos=tiempos_modelos,
        n_clientes=int(n_clientes),
        n_envios=int(k_envios),
        frac_corte=round(float(frac_corte), 5),
        fuente_corte=fuente_corte,
        frac_inicial_cupo=frac_inicial_cupo,
        cortes_usados=cortes_usados,
        solape=solape,
        calidad=ch_mes,
        drift=drift,
        alarma=alarma,
        tiempo_s=tiempo_total,
        dentro_del_limite=tiempo_total < cfg.LIMITE_TIEMPO_SEG,
    )

    historial = [h for h in historial if int(h["mes"]) != mes] + [registro]
    historial.sort(key=lambda h: int(h["mes"]))
    _escribir_json(hist_path, historial)

    csv_rep, html_rep = reporte.generar_reportes(historial, sorted(excluidos), bundle)
    if not csv_rep.exists() or not html_rep.exists() or html_rep.stat().st_size == 0:
        raise RuntimeError("No se generaron todos los reportes.")
    # Este tiempo ya incluye la primera generación de CSV y HTML; la recepción
    # final agrega también la publicación y se muestra en tiempos.js.
    registro['tiempo_s'] = round(time.time() - t0, 3)
    registro['dentro_del_limite'] = registro['tiempo_s'] <= cfg.LIMITE_TIEMPO_SEG
    _escribir_json(hist_path, historial)
    reporte.generar_reportes(historial, sorted(excluidos), bundle)
    if (csv_in.stat().st_size, csv_in.stat().st_mtime_ns) != identidad_archivo:
        raise ValueError("El archivo de entrada cambió durante la ejecución. Reintentar con una copia estable.")
    procesados.add(mes)
    _escribir_json(proc_path, sorted(procesados))
    print(f"=== MES {mes}: salidas validadas; publicando ===")
    print(f"    Salida: churn_{mes}.csv ({k_envios:,} envíos) + reporte_produccion.html + reporte_acumulado.csv")
    return registro


def cmd_procesar(mes: int, modo: str | None = None, forzar: bool = False):
    inicio = time.monotonic()
    inicio_epoch = time.time()
    registro = None
    recibo = _leer_json(cfg.INPUT_DIR / f"{mes}.recepcion.json", {})
    entrada = cfg.INPUT_DIR / f"{mes}.csv"
    if recibo and (not entrada.exists() or [entrada.stat().st_size, entrada.stat().st_mtime_ns] != recibo.get('identidad_archivo')):
        recibo = {}  # Archivo reemplazado: no atribuirle la recepción de otro contenido.
    espera = max(0, inicio_epoch - recibo['inicio_copia_epoch']) if recibo else 0

    def finalizar():
        if registro is None:
            return
        tiempos = _leer_json(cfg.OUTPUT_DIR / 'tiempos.json', {})
        total = operacion.tiempo_transcurrido(inicio, inicio_epoch) + espera
        tiempos[str(mes)] = dict(tiempo_s=round(total, 3), origen='inicio de copia' if recibo else 'inicio del comando',
                                 dentro_del_limite=total <= cfg.LIMITE_TIEMPO_SEG,
                                 recepcion_registrada=bool(recibo), reloj='max(monotónico, pared)')
        operacion.json_atomico(cfg.OUTPUT_DIR / 'tiempos.json', tiempos)
        operacion.escribir_atomico(cfg.OUTPUT_DIR / 'tiempos.js', lambda p: p.write_text('window.TIEMPOS=' + json.dumps(tiempos) + ';', encoding='utf-8'))
        registro['tiempo_total_publicacion'] = tiempos[str(mes)]

    try:
        with operacion.presupuesto(inicio - espera), operacion.transaccion(finalizar=finalizar):
            registro = _procesar_mes(mes, modo, forzar)
    except Exception as e:
        # El fallo no confirma el mes ni modifica sus etiquetas/modelos. Se
        # conserva un evento separado, visible en el último reporte válido.
        try:
            with operacion.transaccion():
                eventos = _leer_json(cfg.ESTADO_DIR / 'eventos.json', [])
                eventos.append(dict(mes=int(mes), fecha=datetime.datetime.now().isoformat(timespec='seconds'),
                                    nivel='critica', detalle=f'{type(e).__name__}: {e}',
                                    accion='Mes sin confirmar. Corregir la causa y repetir el comando. Estado anterior conservado.'))
                _escribir_json(cfg.ESTADO_DIR / 'eventos.json', eventos)
            # El evento ya quedó guardado. Regenerar en otra transacción;
            # si vuelve a fallar el HTML, conservar el último reporte íntegro.
            with operacion.transaccion():
                reporte.generar_reportes(_leer_json(cfg.ESTADO_DIR / 'historial.json', []), sorted(_meses_excluidos()), _leer_json(cfg.ESTADO_DIR / 'bundle.json', {}))
        except Exception as error_reporte:
            print(f'No se pudo actualizar el reporte de fallo: {error_reporte}', file=sys.stderr)
        raise
    if registro is not None:
        t = registro['tiempo_total_publicacion']
        print(f"MES {mes} COMPLETO: {t['tiempo_s']:.1f}s desde {t['origen']}." )
    return registro


def cmd_recibir(archivo: str, mes: int, modo=None, inicio_recepcion=None):
    """Copia controlada para medir la consigna desde el inicio de recepción."""
    origen = Path(archivo)
    destino = cfg.INPUT_DIR / f'{mes}.csv'
    if destino.exists():
        raise ValueError(f'Ya existe {destino}; procesarlo o corregirlo explícitamente.')
    inicio = time.time() if inicio_recepcion is None else inicio_recepcion
    operacion.escribir_atomico(destino, lambda p: shutil.copyfile(origen, p))
    operacion.json_atomico(cfg.INPUT_DIR / f'{mes}.recepcion.json', dict(inicio_copia_epoch=inicio, identidad_archivo=[destino.stat().st_size, destino.stat().st_mtime_ns]))
    return cmd_procesar(mes, modo=modo)


# ------------------------------------------------------------------------------
# COMANDO 3: procesar_pendientes
# ------------------------------------------------------------------------------
def cmd_procesar_pendientes(modo: str | None = None):
    procesados = set(int(x) for x in _leer_json(cfg.ESTADO_DIR / "procesados.json", []))
    archivos = sorted(cfg.INPUT_DIR.glob("*.csv"))
    pendientes = [int(p.stem) for p in archivos if p.stem.isdigit() and int(p.stem) not in procesados]
    if not pendientes:
        print("No hay archivos pendientes en input/.")
        return
    print(f"Meses pendientes encontrados en input/: {pendientes}")
    for m in pendientes:
        cmd_procesar(m, modo=modo, forzar=False)


def main():
    ap = argparse.ArgumentParser(description="Pipeline Productivo de Churn (Competencia 2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("entrenar_base", help="Inicializa el pipeline SOLO con datos 201901-201912")
    p1.add_argument("--dataset", required=True, help="Ruta a competencia_02 (.csv, .csv.gz o carpeta parquet)")

    p_exp = sub.add_parser("exportar_meses", help="Exporta meses de un dataset historico a input/<yyyymm>.csv sin clase")
    p_exp.add_argument("--dataset", required=True, help="Ruta a competencia_02")
    p_exp.add_argument("--desde", type=int, default=202001)
    p_exp.add_argument("--hasta", type=int, default=202006)

    p2 = sub.add_parser("procesar", help="Procesa un mes puntual desde input/<yyyymm>.csv")
    p2.add_argument("mes", type=int, help="Mes AAAAMM (ej. 202007)")
    p2.add_argument("--modo", choices=["auto", "recalibrar", "score"], default=None, help="Pisa POLITICA_RECALIBRACION")
    p2.add_argument("--forzar", action="store_true", help="Obsoleto: no permite reprocesar meses confirmados")

    p3 = sub.add_parser("procesar_pendientes", help="Procesa en orden todos los input/<yyyymm>.csv aun no procesados")
    p3.add_argument("--modo", choices=["auto", "recalibrar", "score"], default=None)

    p4 = sub.add_parser("cerrar", help="Calcula metricas reales de un mes ya procesado cuando ya llego T+2")
    p4.add_argument("mes", type=int, help="Mes AAAAMM a cerrar (ej. 202005)")

    pr = sub.add_parser('recibir', help='Copia el archivo y procesa midiendo desde inicio de copia')
    pr.add_argument('mes', type=int)
    pr.add_argument('--archivo', required=True)
    pr.add_argument('--modo', choices=['auto', 'recalibrar', 'score'])
    args = ap.parse_args()
    if args.cmd == "recibir":
        cmd_recibir(args.archivo, args.mes, args.modo)
    elif args.cmd == "entrenar_base":
        cmd_entrenar_base(args.dataset)
    elif args.cmd == "exportar_meses":
        cmd_exportar_meses(args.dataset, args.desde, args.hasta)
    elif args.cmd == "procesar":
        cmd_procesar(args.mes, modo=args.modo, forzar=args.forzar)
    elif args.cmd == "procesar_pendientes":
        cmd_procesar_pendientes(modo=args.modo)
    elif args.cmd == "cerrar":
        ok = cmd_cerrar(args.mes, regenerar_rep=True)
        if not ok:
            print(f"No se pudo cerrar {args.mes} (faltan {datos.mes_menos(args.mes,-1)}/{datos.mes_menos(args.mes,-2)} en historia o no fue procesado).")
            sys.exit(1)


if __name__ == "__main__":
    main()
