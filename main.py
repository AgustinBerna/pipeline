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
       (Opciones: --modo auto|recalibrar|score, --forzar)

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
import json
import sys
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import config as cfg
from src import datos, calidad, features, stacking, modelos, monitoreo, reporte


# ------------------------------------------------------------------------------
# Helpers de estado persistente (estado/*.json)
# ------------------------------------------------------------------------------
def _leer_json(path: Path, defecto):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else defecto


def _escribir_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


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
    prev, previo_modelo, mes_prev = None, None, None
    for m in sorted(raw):
        df_m = calidad.normalizar_fechas(raw[m], spec["fechas"])
        ch = calidad.chequear_mes(df_m, refs_2019.get(str(m), ref_cal), spec["base"], mes=m, prev=prev, imp_base=imp_base)
        df_c = calidad.corregir_mes(df_m, ch, spec["base"])
        foto_modelo = calidad.aplicar_ffill_de_rotas(
            df_m, df_c, ch, m, mes_prev, prev, previo_modelo,
        )
        fuente_corr[m] = foto_modelo
        chequeos[m] = ch
        # La detección del mes siguiente conserva la foto corregida sin imputar.
        prev, previo_modelo, mes_prev = df_c, foto_modelo, m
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
def cmd_entrenar_base(ruta_dataset: str):
    t0 = time.time()
    print(f"=== [entrenar_base] Inicializando pipeline SOLO con 2019 ({cfg.TRAIN_INICIAL_DESDE}..{cfg.TRAIN_INICIAL_HASTA}) ===")
    meses_2019 = datos.rango_meses(cfg.TRAIN_INICIAL_DESDE, cfg.TRAIN_INICIAL_HASTA)
    fuente_raw = datos.leer_dataset_inicial(Path(ruta_dataset), meses_2019)
    assert fuente_raw, "No se encontraron filas de 2019 en el dataset."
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
    prev, previo_modelo, mes_prev = None, None, None
    refs_2019 = {}
    frames_previos = []
    for m in sorted(norm_2019):
        ref_m = calidad.construir_referencia(frames_previos or [norm_2019[m]], spec["base"])
        refs_2019[str(m)] = ref_m
        frames_previos.append(norm_2019[m])
        ch = calidad.chequear_mes(norm_2019[m], ref_m, spec["base"], mes=m, prev=prev)
        corregida = calidad.corregir_mes(norm_2019[m], ch, spec["base"])
        fuente_corr[m] = calidad.aplicar_ffill_de_rotas(
            norm_2019[m], corregida, ch, m, mes_prev, prev, previo_modelo,
        )
        if ch["excluir_de_train"]:
            meses_rotos.append(m)
        prev, previo_modelo, mes_prev = corregida, fuente_corr[m], m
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
    if stacking.USAR_STACKING:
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

    # 8) Preparar rankings históricos con la ventana disponible en cada foto.
    auc_ref_2019 = None
    frac_inicial = cfg.FRAC_CORTE_DEFAULT
    cortes_2019 = []
    dir_rankings = cfg.ESTADO_DIR / "rankings_calibracion"
    dir_rankings.mkdir(parents=True, exist_ok=True)
    for mes_ref in (201908, 201910, 201911, 201912):
        if mes_ref not in fuente_corr:
            raise ValueError(f"Falta la foto histórica {mes_ref}")
        th_ref = datos.mes_menos(mes_ref, cfg.GAP_CLASE)
        excl_ref = {m for m in excl if m <= th_ref}
        mod_ref = modelos.entrenar_lgb(
            f"ref_{mes_ref}", matrices_stk, clases_2019, cols_stk, th_ref,
            cfg.CFG_STACK_V2, cfg.SEMILLAS_OFICIAL, cfg.FRAC_CONTINUA_M3,
            cfg.VENTANA_LARGA, excl_ref, mes_objetivo=mes_ref,
        )
        X_ref = matrices_stk.get(mes_ref)
        if X_ref is None:
            X_fe = features.construir_features_mes(fuente_corr, spec, mes_ref, cache_pct=cache_pct)
            X_ref = pd.concat([X_fe, stacking.construir_features_stack(mes_ref, X_fe.index)], axis=1)
        prob = mod_ref.predecir(X_ref)
        if mes_ref in (201910, 201911, 201912):
            temporal = dir_rankings / f"{mes_ref}.csv.tmp"
            pd.DataFrame({cfg.ID_COL: X_ref.index, "probabilidad": prob}).to_csv(
                temporal, index=False,
            )
            temporal.replace(dir_rankings / f"{mes_ref}.csv")
        if mes_ref <= ultimo_con_target:
            clase_ref = clases_2019[mes_ref].reindex(X_ref.index)
            ok = clase_ref.notna().to_numpy()
            if not ok.any():
                raise ValueError(f"Sin etiquetas maduras para {mes_ref}")
            y = clase_ref.eq("BAJA+2").to_numpy(dtype="int8")
            metricas = monitoreo.calcular_metricas_reales(y[ok], prob[ok])
            cortes_2019.append(dict(mes=mes_ref, realizado={"oficial": metricas}))
            if mes_ref == ultimo_con_target:
                auc_ref_2019 = metricas["auc"]
            print(f"   Referencia OOT {mes_ref}: AUC={metricas['auc']} | GanOpt={metricas['gan_opt_M']}M | Corte={metricas['frac_opt']:.2%}")

    # 9) Entrenar M3 con las etiquetas maduras de 2019.
    carpeta_mods = cfg.ESTADO_DIR / "modelos"
    m3 = modelos.entrenar_lgb(
        "stack_v2", matrices_stk, clases_2019, cols_stk, ultimo_con_target,
        cfg.CFG_STACK_V2, cfg.SEMILLAS_OFICIAL, cfg.FRAC_CONTINUA_M3,
        cfg.VENTANA_LARGA, excl, mes_objetivo=cfg.TRAIN_INICIAL_HASTA,
    )
    modelos.guardar_modelo(m3, carpeta_mods)
    imp_base = m3.importancia_por_variable_base()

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
        d.to_csv(out, sep=",", index=False)
        print(f"   Exportado {out} ({len(d):,} filas, sin clase)")


# ------------------------------------------------------------------------------
# COMANDO 4 (y automatico en procesar): cerrar mes T-2 cuando llega T
# ------------------------------------------------------------------------------
def cmd_cerrar(mes: int, regenerar_rep: bool = True) -> bool:
    """Completa metricas reales (AUC, Ganancia entregada, Ganancia optima) de `mes`
    cuando ya existen `mes+1` y `mes+2` en estado/historia/."""
    mes = int(mes)
    m1, m2 = datos.mes_menos(mes, -1), datos.mes_menos(mes, -2)
    hist_meses = set(datos.meses_en_historia())
    if not ({mes, m1, m2} <= hist_meses):
        return False

    hist_path = cfg.ESTADO_DIR / "historial.json"
    historial = _leer_json(hist_path, [])
    entrada = next((h for h in historial if int(h["mes"]) == mes), None)
    if entrada is None:
        ranking = cfg.ESTADO_DIR / "rankings_calibracion" / f"{mes}.csv"
        if not ranking.exists():
            return False
        bundle = _cargar_bundle()
        scores = pd.read_csv(ranking).set_index(cfg.ID_COL)["probabilidad"]
        fuente_3 = datos.cargar_historia([mes, m1, m2])
        clase = datos.calcular_clase_ternaria(fuente_3, hasta_mes=m2)[mes].reindex(scores.index)
        ok = clase.notna()
        if not ok.any():
            return False
        # Recrear el cupo disponible al scorear este ranking histórico.
        frac = monitoreo.elegir_fraccion_corte(
            bundle.get("cortes_calibracion", []), bundle["frac_inicial"], mes_actual=mes
        )
        n_envios = int(round(frac * len(scores)))
        orden = np.argsort(-scores.to_numpy(), kind="stable")
        enviar = np.zeros(len(scores), dtype=bool)
        enviar[orden[:n_envios]] = True
        metricas = monitoreo.calcular_metricas_reales(
            clase[ok].eq("BAJA+2").to_numpy(dtype="int8"), scores[ok].to_numpy(),
            enviar[ok.to_numpy()],
        )
        cortes = [c for c in bundle.get("cortes_calibracion", []) if int(c["mes"]) != mes]
        cortes.append(dict(mes=mes, realizado={"oficial": metricas}, n_simulado=n_envios))
        bundle["cortes_calibracion"] = cortes
        _escribir_json(cfg.ESTADO_DIR / "bundle.json", bundle)
        print(f"   [Corte histórico {mes}] {metricas['frac_opt']:.2%}")
        if regenerar_rep:
            reporte.generar_reportes(historial, sorted(_meses_excluidos()), bundle)
        return True

    csv_out = cfg.OUTPUT_DIR / f"churn_{mes}.csv"
    if not csv_out.exists():
        return False

    fuente_3 = datos.cargar_historia([mes, m1, m2])
    clase = datos.calcular_clase_ternaria(fuente_3, hasta_mes=m2)[mes]
    df_out = pd.read_csv(csv_out).set_index(cfg.ID_COL)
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
    for col in df_out.columns:
        if col.startswith("prob_"):
            nombre_alt = col[5:]
            p_alt = df_out[col].to_numpy()
            ord_alt = np.argsort(-p_alt, kind="stable")
            env_alt = np.zeros(len(p_alt), dtype=bool)
            env_alt[ord_alt[:k_of]] = True
            realizado[nombre_alt] = monitoreo.calcular_metricas_reales(y_b2[ok], p_alt[ok], env_alt[ok])

    entrada["realizado"] = realizado
    _escribir_json(hist_path, historial)
    r_of = realizado["oficial"]
    print(f"   [Cierre automatico {mes}] AUC={r_of['auc']:.4f} | Gan entregada={r_of['gan_entregada_M']:.1f}M | Gan opt={r_of['gan_opt_M']:.1f}M")

    if regenerar_rep:
        bundle = _cargar_bundle()
        reporte.generar_reportes(historial, sorted(_meses_excluidos()), bundle)
    return True


# ------------------------------------------------------------------------------
# COMANDO 2: procesar <yyyymm> (decide auto si recalibrar o solo scorear)
# ------------------------------------------------------------------------------
def cmd_procesar(mes: int, modo: str | None = None, forzar: bool = False):
    t0 = time.time()
    mes = int(mes)
    bundle = _cargar_bundle()
    spec = bundle["spec"]

    # 1) Control de consigna: cada archivo se procesa UNA sola vez
    proc_path = cfg.ESTADO_DIR / "procesados.json"
    procesados = set(int(x) for x in _leer_json(proc_path, []))
    csv_in = cfg.INPUT_DIR / f"{mes}.csv"
    csv_out = cfg.OUTPUT_DIR / f"churn_{mes}.csv"

    if mes in procesados and not forzar:
        print(f"[AVISO] El mes {mes} YA fue procesado ({csv_out}). Usa --forzar solo si queres reprocesar.")
        return None
    if not csv_in.exists():
        raise FileNotFoundError(f"No se encontro el archivo de entrada: {csv_in}")

    print(f"\n================ PROCESANDO MES {mes} ({csv_in.name}) ================")

    # 2) Leer input/<yyyymm>.csv (sin clase) y guardarlo crudo en estado/historia/
    df_nuevo = datos.leer_csv_mes(csv_in, mes_esperado=mes)
    datos.guardar_mes_historia(df_nuevo, mes)
    print(f"[{time.time()-t0:5.1f}s] Leido {csv_in.name}: {len(df_nuevo):,} clientes, {df_nuevo.shape[1]} columnas")

    # 3) Cierre automatico de mes-2 (ahora que llego `mes`, ya conocemos BAJA+2 de `mes-2`)
    cmd_cerrar(datos.mes_menos(mes, cfg.GAP_CLASE), regenerar_rep=False)
    bundle = _cargar_bundle()

    # 4) Cargar ventana de meses necesarios y aplicar chequeos + correcciones de calidad
    desde = datos.mes_menos(mes, cfg.VENTANA_LARGA + cfg.GAP_CLASE + 4)
    meses_ventana = [m for m in datos.rango_meses(desde, mes) if m in set(datos.meses_en_historia())]
    fuente_corr, chequeos = _preparar_fuente_corregida(meses_ventana, bundle, imp_base=bundle["imp_base"])
    ch_mes = chequeos[mes]

    rotos_guardados = set(int(m) for m in _leer_json(cfg.ESTADO_DIR / "meses_rotos.json", []))
    if ch_mes["excluir_de_train"]:
        rotos_guardados.add(mes)
        _escribir_json(cfg.ESTADO_DIR / "meses_rotos.json", sorted(rotos_guardados))
    excluidos = rotos_guardados | set(cfg.MESES_EXCLUIDOS_MANUAL)
    print(
        f"[{time.time()-t0:5.1f}s] Calidad {mes}: {ch_mes['n_rotas']} rotas, {len(ch_mes['faltantes'])} faltantes, {len(ch_mes['nuevas'])} nuevas"
        + (" [EXCLUIDO de futuros trains]" if ch_mes["excluir_de_train"] else "")
    )

    if "ffill_rotas" in ch_mes:
        print(f"   Forward fill de variables rotas: {ch_mes['ffill_rotas']}", flush=True)

    # 5) Clases estrictamente causales usando SOLO meses <= mes (candado anti-leak)
    clases = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=mes)
    train_posible = datos.mes_menos(mes, cfg.GAP_CLASE)

    # 6) Actualizar Nivel 1 OOT para meses faltantes hasta `mes`
    for m in sorted(fuente_corr):
        stacking.asegurar_nivel1_mes(m, fuente_corr, clases, spec, excluidos, forzar=False)

    # 7) Construir features del mes actual `mes`
    cache_pct = {}
    X_fe_mes = features.construir_features_mes(fuente_corr, spec, mes, cache_pct=cache_pct)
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

    # 9) Puntuar con M3 y reentrenarlo si la política lo indica.
    tm = time.time()
    m3 = mod_vigente
    if decision["accion"] != "score":
        matrices_train = {}
        meses_train_cand = [
            m for m in sorted(fuente_corr)
            if m <= train_posible and m not in excluidos and clases[m].notna().any()
        ][-cfg.VENTANA_LARGA:]
        for m in meses_train_cand:
            X_fe = features.construir_features_mes(fuente_corr, spec, m, cache_pct=cache_pct)
            matrices_train[m] = pd.concat([X_fe, stacking.construir_features_stack(m, X_fe.index)], axis=1)
        m3 = modelos.entrenar_lgb(
            nombre="stack_v2", matrices_train=matrices_train, clases=clases,
            cols=bundle["cols_stk"], train_hasta=train_posible, cfg_modelo=cfg.CFG_STACK_V2,
            semillas=cfg.SEMILLAS_OFICIAL, frac_continua=cfg.FRAC_CONTINUA_M3,
            ventana=cfg.VENTANA_LARGA, meses_excluidos=excluidos,
            num_hilos=cfg.NUM_HILOS, mes_objetivo=mes,
        )
        modelos.guardar_modelo(m3, carpeta_mods)

    prob_oficial = m3.predecir(X_mes)
    preds = {"stack_v2": prob_oficial}
    tiempos_modelos = {"stack_v2": round(time.time() - tm, 1)}
    meses_usados = {"stack_v2": m3.meses_train}
    train_efectivo = m3.train_hasta

    # Candado final anti-leak sobre el mes entrenado efectivo
    max_train = max(meses_usados["stack_v2"])
    gap_ok = datos.mes_menos(max_train, -cfg.GAP_CLASE) <= mes
    assert gap_ok, f"LEAK detectado: max_train={max_train} para mes={mes}"

    # 10) Score oficial y corte causal R2
    frac_inicial_cupo = cfg.FRAC_CORTE_DEFAULT
    frac_corte, cortes_usados = monitoreo.elegir_corte_mensual(
        historial, frac_inicial_cupo, mes_actual=mes,
    )
    fuente_corte = "mediana_acumulada"
    print(f"   Cupo: {frac_corte:.2%} ({fuente_corte}; inicial={frac_inicial_cupo:.3%}, meses={list(cortes_usados)})")
    n_clientes = len(X_mes)
    k_envios = int(round(frac_corte * n_clientes))

    # 11) Exportar output/churn_<yyyymm>.csv (formato consigna + valor comercial)
    orden = np.argsort(-prob_oficial, kind="stable")
    enviar = np.zeros(n_clientes, dtype="int8")
    enviar[orden[:k_envios]] = 1

    rank_pos = np.empty(n_clientes, dtype="int32")
    rank_pos[orden] = np.arange(1, n_clientes + 1)
    pct_riesgo = rank_pos / max(n_clientes, 1)
    segmento = np.where(
        pct_riesgo <= frac_corte * 0.5, "Critico",
        np.where(pct_riesgo <= frac_corte, "Alto",
                 np.where(pct_riesgo <= 0.10, "Medio", "Bajo"))
    )
    d1_rk = X_stk_only["stk_rank_delta1"].to_numpy("float32") if "stk_rank_delta1" in X_stk_only.columns else np.full(n_clientes, np.nan)
    tendencia = np.where(np.isnan(d1_rk), "Sin_historia", np.where(d1_rk > 0.05, "Acelerando", np.where(d1_rk < -0.05, "Bajando", "Estable")))
    saldo = fuente_corr[mes]["mcuentas_saldo"].fillna(0).to_numpy("float64") if "mcuentas_saldo" in fuente_corr[mes].columns else np.zeros(n_clientes)

    inicio_motivos = time.time()
    motivos = m3.motivos_contacto(X_mes.iloc[orden[:k_envios]], spec["base"]).reindex(X_mes.index)
    print(f"   Motivos del score para {k_envios:,} contactos: {time.time()-inicio_motivos:.1f}s")
    df_out = pd.DataFrame({
        cfg.ID_COL: X_mes.index.to_numpy(),
        "probabilidad": np.round(prob_oficial, 6),
        "enviar": enviar,
        "rank_riesgo": rank_pos,
        "segmento_riesgo": segmento,
        "tendencia_riesgo": tendencia,
        "stk_rank": X_stk_only.reindex(columns=["stk_rank"])["stk_rank"].to_numpy(),
        "stk_rank_lag1": X_stk_only.reindex(columns=["stk_rank_lag1"])["stk_rank_lag1"].to_numpy(),
        "stk_rank_delta1": d1_rk,
        "prioridad_saldo_en_riesgo": np.round(prob_oficial * np.maximum(saldo, 0.0), 2),
        **{col: motivos[col].to_numpy() for col in motivos},
        **{f"prob_{k}": np.round(v, 6) for k, v in preds.items()},
    }).sort_values("rank_riesgo").reset_index(drop=True)

    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(csv_out, sep=",", index=False)

    # 12) Solapamiento y reporte acumulativo
    top_of = set(df_out.loc[df_out["enviar"] == 1, cfg.ID_COL])
    solape = {
        k: round(len(top_of & set(X_mes.index[np.argsort(-v, kind="stable")[:k_envios]])) / max(k_envios, 1), 4)
        for k, v in preds.items()
    }

    tiempo_total = round(time.time() - t0, 1)
    registro = dict(
        mes=mes,
        modelo_oficial="stack_v2",
        n_semillas_m3=len(m3.boosters),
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

    procesados.add(mes)
    _escribir_json(proc_path, sorted(procesados))

    csv_rep, html_rep = reporte.generar_reportes(historial, sorted(excluidos), bundle)
    print(f"=== MES {mes} COMPLETADO en {tiempo_total}s ({decision['accion'].upper()} | {'OK < 15m' if registro['dentro_del_limite'] else 'EXCEDE 15m'}) ===")
    print(f"    Salida   : {csv_out} ({k_envios:,} envios = {100*frac_corte:.2f}%)")
    print(f"    Reportes : {html_rep} | {csv_rep}")
    return registro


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
    p2.add_argument("--forzar", action="store_true", help="Permite reprocesar un mes ya corrido")

    p3 = sub.add_parser("procesar_pendientes", help="Procesa en orden todos los input/<yyyymm>.csv aun no procesados")
    p3.add_argument("--modo", choices=["auto", "recalibrar", "score"], default=None)

    p4 = sub.add_parser("cerrar", help="Calcula metricas reales de un mes ya procesado cuando ya llego T+2")
    p4.add_argument("mes", type=int, help="Mes AAAAMM a cerrar (ej. 202005)")

    args = ap.parse_args()
    if args.cmd == "entrenar_base":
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
