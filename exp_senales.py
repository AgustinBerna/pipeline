"""Ablación de señales OOT. Ejecutar en un clon y checkpoint por variante."""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as cfg
import main as pipeline
from src import datos, features, monitoreo, stacking


def asegurar_senales(mes, fuente_corr, clases, spec, meses_excluidos, forzar=False):
    destino = stacking._ruta_n1(mes)
    if destino.exists() and not forzar:
        return
    limite = datos.mes_menos(mes, cfg.GAP_CLASE)
    meses = [
        m for m in sorted(fuente_corr)
        if m <= limite and m not in meses_excluidos and m in clases and clases[m].notna().any()
    ]
    if not meses:
        return
    ids = fuente_corr[mes].index

    def puntuar(ventana, construir, frac, rondas, decay, semilla_muestreo):
        train = {}
        rng = np.random.default_rng(semilla_muestreo + mes % 100)
        for m in ventana:
            X = construir(m)
            clase = clases[m].reindex(X.index)
            y = clase.isin(["BAJA+1", "BAJA+2"]).to_numpy(dtype="int8")
            incluir = clase.notna().to_numpy() & ((y == 1) | (rng.random(len(y)) < frac))
            train[m] = (X.iloc[incluir], y[incluir])
        X_mes = construir(mes).reindex(ids)
        ranking, _ = stacking._fit_predict_n1(train, X_mes, ventana, rondas, decay)
        return ranking

    corto = puntuar(
        meses[-1:], lambda m: stacking._foto_estatica(fuente_corr[m], spec),
        cfg.FRAC_CONTINUA_CORTO, max(120, int(cfg.RONDAS_NIVEL1 * 0.85)), 0.90, 19,
    )
    ventana = meses[-cfg.VENTANA_NIVEL1_6M:]
    largo = np.full(len(ids), np.nan, dtype="float32")
    cantidad = 0
    if len(ventana) >= 3:
        cache = {}
        largo = puntuar(
            ventana, lambda m: features.construir_features_mes(fuente_corr, spec, m, cache_pct=cache),
            cfg.FRAC_CONTINUA_TRAIN, cfg.RONDAS_NIVEL1, 0.88, 7,
        )
        cantidad = len(ventana)
    scores = pd.DataFrame(
        {"rank": largo, "srank": corto, "n_meses_historico": cantidad}, index=ids
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp")
    scores.rename_axis(cfg.ID_COL).reset_index().to_parquet(temporal, index=False)
    temporal.replace(destino)


def construir_senales(mes, ids):
    anterior = datos.mes_menos(mes, 1)
    fotos = stacking.cargar_nivel1([mes, anterior])

    def leer(m, col, default=np.nan):
        if m not in fotos:
            return np.full(len(ids), default, dtype="float32")
        return fotos[m].reindex(ids)[col].to_numpy(dtype="float32")

    largo = leer(mes, "rank")
    lag = leer(anterior, "rank")
    return pd.DataFrame({
        "stk_rank": largo,
        "stk_short_rank": leer(mes, "srank"),
        "stk_n_meses_train_historico": leer(mes, "n_meses_historico", 0),
        "stk_rank_lag1": lag,             # Diagnóstico de tendencia del CSV.
        "stk_rank_delta1": largo - lag,  # Diagnóstico de tendencia del CSV.
    }, index=ids)


def comparar(control, nuevas, salida):
    filas = []
    for mes in range(202001, 202007):
        archivos = [d / "output" / f"churn_{mes}.csv" for d in (control, nuevas)]
        rankings = [
            pd.read_csv(p, usecols=[cfg.ID_COL, "rank_riesgo", "enviar", "probabilidad"]).sort_values("rank_riesgo")
            for p in archivos
        ]
        ids = [pd.Index(r[cfg.ID_COL]) for r in rankings]
        if not all(i.is_unique and not i.hasnans for i in ids) or set(ids[0]) != set(ids[1]):
            raise ValueError(f"Carteras distintas o IDs inválidos en {mes}")
        for r in rankings:
            if not np.array_equal(r.rank_riesgo.to_numpy(), np.arange(1, len(r) + 1)):
                raise ValueError(f"Ranking inválido en {mes}")
        meses_futuros = [datos.mes_menos(mes, -k) for k in (1, 2)]
        p1, p2 = [
            set(pd.read_parquet(control / "estado" / "historia" / f"{m}.parquet",
                                columns=[cfg.ID_COL])[cfg.ID_COL])
            for m in meses_futuros
        ]
        n = int(rankings[0].enviar.eq(1).sum())
        if not n or not rankings[0].head(n).enviar.eq(1).all():
            raise ValueError(f"El control no tiene un top N válido en {mes}")
        es_b1 = [~x.isin(p1) for x in ids]
        es_b2 = [x.isin(p1) & ~x.isin(p2) for x in ids]
        scores = [r.probabilidad.to_numpy() for r in rankings]
        if not all(r.enviar.isin([0, 1]).all() for r in rankings):
            raise ValueError(f"Columna enviar inválida en {mes}")
        aciertos = [int(y[:n].sum()) for y in es_b2]
        auc = [roc_auc_score(y, p) for y, p in zip(es_b2, scores)]

        def auc_entre_bajas(b1, b2, p):
            if not b1.any() or not b2.any():
                return np.nan
            bajas = b1 | b2
            return roc_auc_score(b2[bajas], p[bajas])

        auc_bajas = [auc_entre_bajas(b1, b2, p) for b1, b2, p in zip(es_b1, es_b2, scores)]
        ganancias = [a * cfg.GANANCIA_ACIERTO - (n - a) * cfg.COSTO_ESTIMULO for a in aciertos]
        propio = rankings[1].enviar.eq(1).to_numpy()
        n_propio = int(propio.sum())
        baja2_propia = int(es_b2[1][propio].sum())
        gan_propia = baja2_propia * cfg.GANANCIA_ACIERTO - (n_propio - baja2_propia) * cfg.COSTO_ESTIMULO
        controles_opt = [monitoreo.calcular_metricas_reales(y, p) for y, p in zip(es_b2, scores)]
        filas.append(dict(
            mes=mes, N=n, baja2_control=aciertos[0], baja2_nuevas=aciertos[1],
            auc_control=auc[0], auc_nuevas=auc[1],
            gan_control_M=ganancias[0] / 1e6, gan_nuevas_M=ganancias[1] / 1e6,
            delta_M=(ganancias[1] - ganancias[0]) / 1e6,
            baja1_control=int(es_b1[0][:n].sum()), baja1_nuevas=int(es_b1[1][:n].sum()),
            auc_b2_vs_b1_control=auc_bajas[0], auc_b2_vs_b1_nuevas=auc_bajas[1],
            N_propio_nuevas=n_propio, gan_propia_nuevas_M=gan_propia / 1e6,
            delta_propia_M=(gan_propia - ganancias[0]) / 1e6,
            frac_opt_control=controles_opt[0]["frac_opt"], frac_opt_nuevas=controles_opt[1]["frac_opt"],
            gan_opt_control_M=controles_opt[0]["gan_opt_M"], gan_opt_nuevas_M=controles_opt[1]["gan_opt_M"],
        ))
    resultado = pd.DataFrame(filas)
    for etiqueta, carpeta in (("control", control), ("nuevas", nuevas)):
        fuente = carpeta / "estado" / "historial.json"
        if not fuente.is_file():
            continue
        historial = json.loads(fuente.read_text(encoding="utf-8"))
        por_mes = {int(h["mes"]): h["tiempo_s"] for h in historial if h.get("tiempo_s") is not None}
        tiempos = resultado["mes"].map(por_mes)
        resultado[f"tiempo_{etiqueta}_s"] = tiempos
        if tiempos.notna().any():
            media, maximo = tiempos.mean(), tiempos.max()
            resultado[f"tiempo_medio_{etiqueta}_s"] = media
            resultado[f"tiempo_max_{etiqueta}_s"] = maximo
            print(f"Tiempo {etiqueta} ({tiempos.count()} meses): medio={media:.1f}s, "
                  f"máximo={maximo:.1f}s, todos <900s={bool(maximo < 900)}")
    salida.parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(salida, index=False)
    print(resultado.to_string(index=False))
    print(f"Delta acumulado al mismo N: {resultado.delta_M.sum():.2f} millones")
    print(f"Delta acumulado con cupo propio: {resultado.delta_propia_M.sum():.2f} millones")
    evitadas = int((resultado.baja1_control - resultado.baja1_nuevas).sum())
    print(f"BAJA+1 evitadas en el top N: {evitadas:+d}")
    print(f"AUC medio BAJA+2 vs. BAJA+1: control={resultado.auc_b2_vs_b1_control.mean():.4f}, "
          f"variante={resultado.auc_b2_vs_b1_nuevas.mean():.4f}")


def cargar_config_n1(ruta):
    try:
        config = json.loads(ruta.read_text(encoding="utf-8"))
        ramas = [config[k] for k in ("rama_6m", "rama_3m")]
        if any(not isinstance(c["params"], dict) or int(c["rondas"]) < 1
               or not 0 < float(c["decay"]) <= 1 or float(c["peso_b2"]) <= 0 for c in ramas):
            raise ValueError("parámetros, rondas, decay o pesos inválidos")
        return [{k: c[k] for k in ("params", "rondas", "decay", "peso_b2")} for c in ramas]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"No se pudo cargar la BO de Nivel 1 ({ruta}): {exc}") from exc


def ejecutar(variant, sampling, config_n1=Path("resultados/bo_nivel1_best.json")):
    marca = cfg.ESTADO_DIR / "experimento_senales.json"
    esperado = {"variante": variant, "frac_continua_m3": sampling, "semillas": [101, 202, 303]}
    if variant == "n1_bo":
        stacking.CFG_N1_6M, stacking.CFG_N1_3M = cargar_config_n1(config_n1)
        configs = [stacking.CFG_N1_6M, stacking.CFG_N1_3M]
        esperado["config_n1_sha256"] = hashlib.sha256(
            json.dumps(configs, sort_keys=True).encode("utf-8")
        ).hexdigest()
    if marca.exists():
        if json.loads(marca.read_text(encoding="utf-8")) != esperado:
            raise SystemExit("La variante o el sampling no coinciden con este checkpoint")
    elif (cfg.ESTADO_DIR / "bundle.json").exists():
        raise SystemExit("Usá un clon y checkpoint exclusivos para el experimento")
    cfg.ESTADO_DIR.mkdir(parents=True, exist_ok=True)
    marca.write_text(json.dumps(esperado), encoding="utf-8")
    cfg.FRAC_CONTINUA_M3 = sampling
    cfg.SEMILLAS_OFICIAL = esperado["semillas"]
    cfg.PARAMS_NIVEL1 = {**cfg.PARAMS_NIVEL1, "metric": "auc"}
    if variant in ("n1_semillas", "n1_bo", "n1_6m_lags"):
        stacking.MUESTREO_POR_SEMILLA_N1 = True
        stacking.SEMILLAS_N1 = [101, 202, 303]
        stacking.FRAC_N1_6M, stacking.FRAC_N1_3M = 0.30, 0.45
        stacking.USAR_LAGS_EN_6M = variant == "n1_6m_lags"
    if variant == "baja2":
        stacking.POSITIVOS_NIVEL1 = ("BAJA+2",)
    if variant == "m3_b2_exacto":
        pipeline.modelos.MODO_TARGET_M3 = "b2_exacto"
    elif variant == "m3_b2_sin_b1":
        pipeline.modelos.MODO_TARGET_M3 = "b2_sin_b1"
    elif variant == "m3_b2_peso3":
        cfg.CFG_STACK_V2 = {**cfg.CFG_STACK_V2, "peso_b2": 3.0}
    if variant == "nuevas":
        stacking.asegurar_nivel1_mes = asegurar_senales
        stacking.construir_features_stack = construir_senales
        original = pipeline.modelos.entrenar_lgb

        def entrenar(nombre, matrices_train, clases, cols, *args, **kwargs):
            columnas = [c for c in cols if c not in {"stk_rank_lag1", "stk_rank_delta1"}]
            return original(nombre, matrices_train, clases, columnas, *args, **kwargs)

        pipeline.modelos.entrenar_lgb = entrenar
    pipeline.main()


if __name__ == "__main__":
    import sys
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="accion", required=True)
    run = sub.add_parser("correr")
    run.add_argument("variante", choices=["control", "nuevas", "baja2", "m3_b2_exacto", "m3_b2_sin_b1", "m3_b2_peso3", "n1_semillas", "n1_bo", "n1_6m_lags"])
    run.add_argument("--config-n1", type=Path, default=Path("resultados/bo_nivel1_best.json"))
    run.add_argument("sampling", type=float)
    run.add_argument("comando", nargs=argparse.REMAINDER)
    audit = sub.add_parser("comparar")
    audit.add_argument("control", type=Path)
    audit.add_argument("nuevas", type=Path)
    audit.add_argument("--salida", type=Path, default=Path("auditoria/senales_enero_junio.csv"))
    args = parser.parse_args()
    if args.accion == "comparar":
        comparar(args.control, args.nuevas, args.salida)
    else:
        if not 0 < args.sampling <= 1:
            parser.error("sampling debe estar en (0, 1]")
        sys.argv = [sys.argv[0], *args.comando]
        ejecutar(args.variante, args.sampling, args.config_n1)
