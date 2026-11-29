"""Ablación de señales OOT. Ejecutar en un clon y checkpoint por variante."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config as cfg
import main as pipeline
from src import datos, features, stacking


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
        targets = [np.array([i in p1 and i not in p2 for i in x], dtype=bool) for x in ids]
        aciertos = [int(y[:n].sum()) for y in targets]
        auc = [roc_auc_score(y, r.probabilidad) for y, r in zip(targets, rankings)]
        ganancias = [a * cfg.GANANCIA_ACIERTO - (n - a) * cfg.COSTO_ESTIMULO for a in aciertos]
        filas.append(dict(mes=mes, N=n, baja2_control=aciertos[0], baja2_nuevas=aciertos[1],
                          auc_control=auc[0], auc_nuevas=auc[1],
                          gan_control_M=ganancias[0]/1e6, gan_nuevas_M=ganancias[1]/1e6,
                          delta_M=(ganancias[1]-ganancias[0])/1e6))
    resultado = pd.DataFrame(filas)
    salida.parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(salida, index=False)
    print(resultado.to_string(index=False))
    print(f"Delta acumulado: {resultado.delta_M.sum():.2f} millones")


def ejecutar(variant, sampling):
    marca = cfg.ESTADO_DIR / "experimento_senales.json"
    esperado = {"variante": variant, "frac_continua_m3": sampling, "semillas": [101, 202, 303]}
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
    if variant == "baja2":
        stacking.POSITIVOS_NIVEL1 = ("BAJA+2",)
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
    run.add_argument("variante", choices=["control", "nuevas", "baja2"])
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
        ejecutar(args.variante, args.sampling)
