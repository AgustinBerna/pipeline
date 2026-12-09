"""Dashboard local, sin dependencias web y sin identificadores de clientes en el HTML."""
from collections import Counter
import csv as csv_io
import datetime
import json
import math
import re
from pathlib import Path
import pandas as pd
import copy
import config as cfg
from src.monitoreo import FR_GRID, ROC_FPR_GRID, calcular_curva_roc
from src.operacion import escribir_atomico
from src.alertas import catalogo_alertas, preparar_alertas
from src.datos import mes_menos, cargar_historia, calcular_clase_ternaria
from src import marketing


def _seguro(obj):
    if isinstance(obj, dict):
        return {str(k): _seguro(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_seguro(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _lectura_observada(texto, variable):
    if not texto:
        return "Sin detalle disponible"
    medicion = texto.partition(": ")[2]
    if medicion == "sin dato":
        return "Sin dato para esa medición"
    temporales = (
        ("respecto del mes anterior", "vs. su mes anterior"),
        ("respecto de hace 2 meses", "vs. su dato de hace dos meses"),
        ("respecto de hace 3 meses", "vs. su dato de hace tres meses"),
    )
    for referencia, etiqueta in temporales:
        if medicion.endswith(referencia):
            if medicion.startswith("bajó "):
                return f"Bajó {etiqueta}"
            if medicion.startswith("subió "):
                return f"Subió {etiqueta}"
            if medicion.startswith("sin cambio"):
                return f"Sin cambio {etiqueta}"
    ratio = re.fullmatch(r"(-?[0-9.]+) veces su promedio de cuatro meses", medicion)
    if ratio:
        if variable == "cproductos":
            valor = float(ratio.group(1))
            if valor < 1:
                return "Menos productos que su promedio de cuatro meses"
            if valor > 1:
                return "Más productos que su promedio de cuatro meses"
            return "Misma cantidad que su promedio de cuatro meses"
        return "Relación con su propio promedio de cuatro meses"
    if medicion.endswith(" en el mes"):
        return "Valor del mes, sin comparación explícita"
    return "Otra medida derivada, sin dirección resumida"


def _resumen_observado(serie):
    validos = serie.replace([float("inf"), -float("inf")], float("nan")).dropna()
    if validos.empty:
        return dict(n=0)
    cuartiles = validos.quantile([.25, .5, .75])
    positivos = validos[validos > 0]
    return dict(n=int(validos.size), p25=float(cuartiles.loc[.25]),
                mediana=float(cuartiles.loc[.5]), p75=float(cuartiles.loc[.75]),
                pct_cero=float(100 * validos.eq(0).mean()),
                pct_positivo=float(100 * validos.gt(0).mean()),
                mediana_positivos=float(positivos.median()) if not positivos.empty else None)


def _comparar_con_fuera_de_cupo(mes, ruta, fechas, meses_score):
    from pyarrow.parquet import ParquetFile

    historia = cfg.ESTADO_DIR / "historia"
    actual = historia / f"{mes}.parquet"
    anterior = historia / f"{mes_menos(mes, 1)}.parquet"
    if not actual.is_file():
        return {}, []
    campos = [cfg.ID_COL, "enviar", "rank_riesgo", "perfil_marketing",
              "motivo_riesgo_1", "motivo_riesgo_2"]
    campana = pd.read_csv(ruta, usecols=campos, dtype={
        campo: "string" for campo in campos[3:]
    }).set_index(cfg.ID_COL)
    seleccionados = campana.loc[campana["enviar"].eq(1)].dropna(subset=["perfil_marketing"])
    variables = set(seleccionados["motivo_riesgo_1"].dropna()) | set(seleccionados["motivo_riesgo_2"].dropna())
    presentes = set(ParquetFile(actual).schema_arrow.names)
    columnas = sorted((variables & presentes) - set(fechas) - {cfg.ID_COL, cfg.MES_COL})
    foto = pd.read_parquet(actual, columns=[cfg.ID_COL, *columnas]).set_index(cfg.ID_COL)
    niveles = foto.reindex(campana.index)
    prev = None
    if anterior.is_file():
        disponibles = set(ParquetFile(anterior).schema_arrow.names)
        previas = [col for col in columnas if col in disponibles]
        if previas:
            prev = pd.read_parquet(anterior, columns=[cfg.ID_COL, *previas]).set_index(cfg.ID_COL)
            prev = prev.reindex(campana.index)
    fuera = campana["enviar"].eq(0)
    dentro = campana["enviar"].eq(1)
    resultado = {}
    contextos = {}
    for variable in columnas:
        elegidos = dentro & campana["motivo_riesgo_1"].eq(variable).fillna(False)
        actual_num = pd.to_numeric(niveles[variable], errors="coerce").replace(
            [float("inf"), -float("inf")], float("nan")
        )
        validos = actual_num.dropna()
        if not validos.empty:
            contextos[variable] = (
                actual_num, validos.rank(pct=True).mul(100),
                validos.value_counts(normalize=True).mul(100),
            )
        medidas = [("Valor del mes", actual_num)]
        if prev is not None and variable in prev:
            medidas.append(("Cambio vs. el mes anterior",
                            actual_num - pd.to_numeric(prev[variable], errors="coerce")))
        resultado[variable] = [
            dict(medida=medida, elegidos=_resumen_observado(serie[elegidos]),
                 fuera=_resumen_observado(serie[fuera]))
            for medida, serie in medidas
        ]
    scores_por_mes = []
    for mes_score in meses_score:
        csv_mes = cfg.OUTPUT_DIR / f"churn_{mes_score}.csv"
        if not csv_mes.is_file():
            scores_por_mes.append(pd.Series(index=seleccionados.index, dtype=float))
            continue
        score = pd.read_csv(csv_mes, usecols=[cfg.ID_COL, "probabilidad"]).set_index(cfg.ID_COL)
        scores_por_mes.append(score["probabilidad"].reindex(seleccionados.index))
    scores = pd.concat(scores_por_mes, axis=1)
    fichas = []
    for id_cliente, fila in seleccionados.iterrows():
        motivos = []
        textos = fila["perfil_marketing"].split(" · ", 1)
        for variable, texto in zip([fila["motivo_riesgo_1"], fila["motivo_riesgo_2"]], textos):
            if pd.isna(variable):
                continue
            medicion = texto.partition(": ")[2]
            lectura = _lectura_observada(texto, variable)
            if medicion.startswith(("bajó ", "subió ", "sin cambio respecto")):
                lectura = medicion[:1].upper() + medicion[1:]
            elif lectura in ("Otra medida derivada, sin dirección resumida",
                             "Relación con su propio promedio de cuatro meses"):
                lectura = "Su historial aportó al riesgo estimado"
            elif lectura == "Valor del mes, sin comparación explícita":
                lectura = "Su nivel del mes aportó al riesgo estimado"
            contexto = None
            if variable in contextos:
                valores, percentiles, frecuencias = contextos[variable]
                valor = valores.loc[id_cliente]
                if pd.notna(valor):
                    contexto = dict(p=round(float(percentiles.loc[id_cliente]), 1),
                                    empate=round(float(frecuencias.loc[valor]), 1),
                                    cero=bool(valor == 0))
            motivos.append([variable, lectura, contexto])
        if motivos:
            serie = [float(valor) if math.isfinite(valor) else None for valor in scores.loc[id_cliente]]
            fichas.append([int(fila["rank_riesgo"]), motivos, serie])
    return resultado, sorted(fichas)


def _perfiles_marketing(ruta):
    if not ruta.is_file():
        return None
    grupos = {}
    con_perfil = 0
    contactos = 0
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        filas = csv_io.DictReader(archivo)
        necesarias = {"enviar", "perfil_marketing", "motivo_riesgo_1", "motivo_riesgo_2"}
        if not necesarias.issubset(filas.fieldnames or []):
            return None
        for fila in filas:
            if fila["enviar"] != "1":
                continue
            contactos += 1
            perfil = fila["perfil_marketing"]
            if not perfil:
                continue
            con_perfil += 1
            principal = fila["motivo_riesgo_1"]
            secundario = fila["motivo_riesgo_2"]
            grupo = grupos.setdefault(principal, dict(contactos=0, secundarios=Counter(), lecturas=Counter(), lecturas_secundarias={}))
            grupo["contactos"] += 1
            grupo["secundarios"][secundario] += 1
            primero, _, segundo = perfil.partition(" · ")
            grupo["lecturas"][_lectura_observada(primero, principal)] += 1
            if secundario:
                lecturas = grupo["lecturas_secundarias"].setdefault(secundario, Counter())
                lecturas[_lectura_observada(segundo, secundario)] += 1
    resumen = []
    for principal, grupo in sorted(grupos.items(), key=lambda par: (-par[1]["contactos"], par[0])):
        secundarios = sorted(grupo["secundarios"].items(), key=lambda par: (-par[1], par[0]))
        resumen.append(dict(motivo=principal, contactos=grupo["contactos"],
                            secundarios=secundarios, lecturas=grupo["lecturas"].most_common(),
                            lecturas_secundarias={
                                motivo: lecturas.most_common(1)[0]
                                for motivo, lecturas in grupo["lecturas_secundarias"].items()
                            }))
    return dict(contactos=contactos, con_perfil=con_perfil, grupos=resumen)


def _completar_curvas_roc(hist):
    """Completa curva_roc en memoria para meses ya cerrados que fueron evaluados antes de guardar ROC."""
    hist_out = copy.deepcopy(hist)
    carpeta_hist = cfg.ESTADO_DIR / "historia"
    for h in hist_out:
        real = h.get("realizado") or {}
        if not real or all((m_val or {}).get("curva_roc") for m_val in real.values()):
            continue
        mes = int(h["mes"])
        m1, m2 = mes_menos(mes, -1), mes_menos(mes, -2)
        csv_out = cfg.OUTPUT_DIR / f"churn_{mes}.csv"
        if not csv_out.is_file():
            continue
        if not all((carpeta_hist / f"{mm}.parquet").is_file() for mm in (mes, m1, m2)):
            continue
        try:
            fuente_3 = cargar_historia([mes, m1, m2])
            clase = calcular_clase_ternaria(fuente_3, hasta_mes=m2)[mes]
            df_cols = pd.read_csv(csv_out, nrows=0).columns.tolist()
            cols_leer = [c for c in df_cols if c == cfg.ID_COL or c == "probabilidad" or c.startswith("prob_")]
            df_out = pd.read_csv(csv_out, usecols=cols_leer).set_index(cfg.ID_COL)
            c_al = clase.reindex(df_out.index)
            ok = c_al.notna().to_numpy()
            if not ok.any():
                continue
            y_b2 = (c_al == "BAJA+2").to_numpy().astype("int8")[ok]
            for clave, m_val in real.items():
                if not isinstance(m_val, dict) or m_val.get("curva_roc"):
                    continue
                col_prob = "probabilidad" if clave == "oficial" else f"prob_{clave}"
                if col_prob in df_out.columns:
                    p = pd.to_numeric(df_out[col_prob], errors="coerce").to_numpy()[ok]
                    if pd.notna(p).all():
                        m_val["curva_roc"] = calcular_curva_roc(y_b2, p)
        except Exception:
            continue
    return hist_out


def generar_reportes(historial, meses_excluidos, bundle=None):
    bundle = bundle or {}
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hist = _completar_curvas_roc(sorted(historial, key=lambda h: h['mes']))
    filas = []
    for h in hist:
        of = (h.get('realizado') or {}).get('oficial') or {}
        cg = (h.get('realizado') or {}).get('congelado_2019') or {}
        m3s = (h.get('realizado') or {}).get('stack_v2') or {}
        m2s = (h.get('realizado') or {}).get('et_drift_pruned') or {}
        filas.append(dict(mes=h['mes'], modelo_oficial=h.get('modelo_oficial', 'stack_v2'),
                          decision=h.get('decision'), train_hasta=h.get('train_hasta'),
                          n_clientes=h.get('n_clientes'), n_envios=h.get('n_envios'),
                          tiempo_hasta_reportes_s=h.get('tiempo_s'),
                          n_rotas=h.get('calidad', {}).get('n_rotas'),
                          n_drift_m2=len(h.get('drifted_vars_m2') or []),
                          gan_oficial_M=of.get('gan_entregada_M'), gan_opt_oficial_M=of.get('gan_opt_M'),
                          gan_congelado_M=cg.get('gan_entregada_M'),
                          gan_stack_v2_M=m3s.get('gan_entregada_M'), gan_opt_stack_v2_M=m3s.get('gan_opt_M'),
                          gan_et_drift_M=m2s.get('gan_entregada_M'), gan_opt_et_drift_M=m2s.get('gan_opt_M'),
                          auc_oficial=of.get('auc'), auc_stack_v2=m3s.get('auc'),
                          auc_et_drift=m2s.get('auc'), auc_congelado=cg.get('auc'),
                          baja2_oficial=of.get('n_baja2_contactados'), baja2_congelado=cg.get('n_baja2_contactados')))
    csv = cfg.OUTPUT_DIR / 'reporte_acumulado.csv'
    escribir_atomico(csv, lambda p: pd.DataFrame(filas, columns=list(filas[0]) if filas else ['mes','n_clientes','n_envios']).to_csv(p, index=False))
    eventos_path = cfg.ESTADO_DIR / 'eventos.json'
    eventos = json.loads(eventos_path.read_text()) if eventos_path.exists() else []
    campana = cfg.OUTPUT_DIR / f'churn_{hist[-1]["mes"]}.csv' if hist else None
    marketing_clusters = (
        marketing.cargar_o_generar_analisis_marketing(hist[-1]["mes"], bundle, cfg.OUTPUT_DIR)
        if hist else None
    )
    perfiles = None
    if marketing_clusters is None and campana:
        perfiles = _perfiles_marketing(campana)
        if perfiles and perfiles["grupos"]:
            meses_score = [h["mes"] for h in hist]
            perfiles["meses_score"] = meses_score
            comparaciones, perfiles["fichas"] = _comparar_con_fuera_de_cupo(
                hist[-1]["mes"], campana, bundle.get("spec", {}).get("fechas", []), meses_score,
            )
            for grupo in perfiles["grupos"]:
                grupo["comparacion"] = comparaciones.get(grupo["motivo"], [])
    meses_hist = {int(h['mes']) for h in hist}
    cal_2019 = []
    for c in sorted(bundle.get('cortes_calibracion') or [], key=lambda x: int(x.get('mes', 0))):
        m_cal = int(c.get('mes', 0))
        if m_cal < 201910 or m_cal in meses_hist:
            continue
        real_c = c.get('realizado') or {}
        if not real_c.get('oficial'):
            continue
        of_c = real_c['oficial']
        n_env_c = c.get('n_envios') or c.get('n_simulado') or of_c.get('n_envios')
        frac_c = c.get('frac_corte')
        if frac_c is None and n_env_c and of_c.get('n'):
            frac_c = round(float(n_env_c) / float(of_c['n']), 5)
        cal_2019.append(dict(
            mes=m_cal,
            es_calibracion_2019=True,
            modelo_oficial=c.get('modelo_oficial', 'stack_v2'),
            n_envios=n_env_c,
            frac_corte=frac_c,
            drifted_vars_m2=c.get('drifted_vars_m2') or [],
            realizado=real_c,
        ))
    cfg_m3 = getattr(cfg, 'CFG_STACK_V2', {})
    cfg_m2 = getattr(cfg, 'CFG_ET_DRIFT', {})
    payload = _seguro(dict(marketing_clusters=marketing_clusters, perfiles_marketing=perfiles, historial=hist, calibracion_2019=cal_2019, eventos=eventos, excluidos=sorted(set(meses_excluidos)),
                          generado=datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                          fr_grid=FR_GRID.tolist(), roc_fpr_grid=ROC_FPR_GRID.tolist(),
                          train_inicial=bundle.get('train_inicial'),
                          causal_ok=bundle.get('causal_ok'), demo=bundle.get('demo', False),
                          validacion_muestra=bundle.get('validacion_muestra'),
                          politica=cfg.POLITICA_RECALIBRACION, limite=cfg.LIMITE_TIEMPO_SEG,
                          ganancia_acierto=cfg.GANANCIA_ACIERTO, costo_estimulo=cfg.COSTO_ESTIMULO,
                          max_rotas_train=cfg.MAX_ROTAS_PARA_TRAIN,
                          alertas=preparar_alertas(hist, eventos, demo=bundle.get('demo', False)),
                          catalogo_alertas=catalogo_alertas(),
                          imp_base=bundle.get('imp_base', {}),
                          umbrales=dict(psi_score=cfg.ALARMA_PSI_SCORE,
                                        psi_ponderado=cfg.ALARMA_PSI_PONDERADO,
                                        top_movidas=cfg.ALARMA_TOP_MOVIDAS),
                          ensemble=dict(activo=bool(getattr(cfg, 'USAR_MODELO_2', False)),
                                        peso_m2=float(getattr(cfg, 'PESO_MODELO_2', 0.40)),
                                        umbral_psi=float(getattr(cfg, 'UMBRAL_PSI_DRIFT_M2', 0.50)),
                                        paralelo=bool(getattr(cfg, 'ENTRENAR_EN_PARALELO', True)),
                                        cortar_por_tiempo=bool(getattr(cfg, 'CORTAR_ENTRENAMIENTO_POR_TIEMPO', False)),
                                        num_hilos=int(getattr(cfg, 'NUM_HILOS', 4)),
                                        ventana=int(getattr(cfg, 'VENTANA_LARGA', 12)),
                                        semillas_m3=list(getattr(cfg, 'SEMILLAS_OFICIAL', [])),
                                        semillas_m2=list(getattr(cfg, 'SEMILLAS_MODELO_2', [])),
                                        frac_m3=float(getattr(cfg, 'FRAC_CONTINUA_M3', 0.20)),
                                        frac_m2=float(getattr(cfg, 'FRAC_CONTINUA_M2', 0.20)),
                                        hp_m3=dict(rondas=cfg_m3.get('rondas'), decay=cfg_m3.get('decay'),
                                                   peso_b2=cfg_m3.get('peso_b2'), **(cfg_m3.get('params') or {})),
                                        hp_m2=dict(rondas=cfg_m2.get('rondas'), decay=cfg_m2.get('decay'),
                                                   peso_b2=cfg_m2.get('peso_b2'), **(cfg_m2.get('params') or {})))))
    # Los nombres de variables / errores pueden contener HTML. Se escapan tanto
    # en el JSON embebido como al renderizar cada celda en el navegador.
    js = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    template = Path(__file__).with_name('reporte.html').read_text(encoding='utf-8')
    html = cfg.OUTPUT_DIR / 'reporte_produccion.html'
    html_render = template.replace('/*__DATA__*/', 'const D=' + js + ';')
    escribir_atomico(html, lambda p: p.write_text(html_render, encoding='utf-8'))
    if hist:
        html_mes = cfg.OUTPUT_DIR / f'reporte_{hist[-1]["mes"]}.html'
        escribir_atomico(html_mes, lambda p: p.write_text(html_render, encoding='utf-8'))
    # Permite abrir con file://; no usa fetch, servidores ni CDN.
    tiempos = cfg.OUTPUT_DIR / 'tiempos.json'
    contenido = tiempos.read_text() if tiempos.exists() else '{}'
    escribir_atomico(cfg.OUTPUT_DIR / 'tiempos.js', lambda p: p.write_text('window.TIEMPOS=' + contenido + ';', encoding='utf-8'))
    return csv, html
