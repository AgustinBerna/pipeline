"""BO walk-forward de las ramas de Nivel 1, con fotos de 2019."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config as cfg
from src import calidad, datos, features, stacking

VAL_MESES = (201907, 201908, 201909, 201910)
SEMILLAS = (101, 202)
RAMAS = {"rama_6m": (6, .25, 7), "rama_3m": (3, .40, 19)}


def preparar(dataset):
    inicio, fin = 201901, 201912
    meses = datos.rango_meses(inicio, fin)
    raw = datos.leer_dataset_inicial(dataset, meses)
    if set(raw) != set(meses):
        raise ValueError(f"Faltan fotos de 2019: {sorted(set(meses) - set(raw))}")
    spec = features.definir_spec(list(raw[inicio].columns))
    corregidas, excluidos, previos = {}, set(cfg.MESES_EXCLUIDOS_MANUAL), []
    prev = None
    for m in meses:
        foto = calidad.normalizar_fechas(raw.pop(m), spec["fechas"])
        ref = calidad.construir_referencia(previos or [foto], spec["base"])
        previos.append(foto)
        ch = calidad.chequear_mes(foto, ref, spec["base"], mes=m, prev=prev)
        prev = calidad.corregir_mes(foto, ch, spec["base"])
        corregidas[m] = prev
        if ch["excluir_de_train"]:
            excluidos.add(m)
    clases = datos.calcular_clase_ternaria(corregidas, hasta_mes=fin)
    ultimo = datos.mes_menos(fin, cfg.GAP_CLASE)
    assert all(not c.notna().any() for m, c in clases.items() if m > ultimo)
    fotos = {m: stacking._foto_estatica(corregidas[m], spec) for m in meses if m <= ultimo}
    return fotos, clases, excluidos


def propuesta(trial, rama, base):
    parametros = dict(base["params"])
    parametros.update(
        learning_rate=trial.suggest_float("learning_rate", .015, .05, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15 if rama == 6 else 12, 45 if rama == 6 else 35),
        max_depth=trial.suggest_int("max_depth", 5, 9),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 60, 250),
        min_gain_to_split=trial.suggest_float("min_gain_to_split", 0., 1.5),
        feature_fraction=trial.suggest_float("feature_fraction", .35, .85),
        bagging_fraction=trial.suggest_float("bagging_fraction", .70, .95),
        lambda_l1=trial.suggest_float("lambda_l1", 0., 5.),
        lambda_l2=trial.suggest_float("lambda_l2", 5., 80.),
    )
    return {
        "params": parametros, "rondas": trial.suggest_int("rondas", 180, 500),
        "decay": trial.suggest_float("decay", .80, .98),
        "peso_b2": trial.suggest_float("peso_b2", 1., 2.),
    }


def evaluar(fotos, clases, excluidos, rama, frac, seed_base, config, hilos):
    auc, ap = {}, {}
    for mes in VAL_MESES:
        limite = datos.mes_menos(mes, cfg.GAP_CLASE)
        train = [m for m in sorted(fotos) if m <= limite and m not in excluidos
                 and clases[m].notna().any()][-rama:]
        assert train and all(datos.mes_menos(m, -cfg.GAP_CLASE) <= mes for m in train)
        c = clases[mes].reindex(fotos[mes].index)
        if not c.notna().all() or c.eq("BAJA+2").nunique() != 2:
            raise ValueError(f"Validación {mes} sin etiquetas completas o sin ambas clases")
        p = stacking.predecir_n1_configurado(fotos, clases, train, mes, config, SEMILLAS,
                                             frac, seed_base, hilos)
        y = c.eq("BAJA+2")
        auc[str(mes)] = float(roc_auc_score(y, p))
        ap[str(mes)] = float(average_precision_score(y, p))
    return auc, ap


def respaldo_sqlite(storage, remoto):
    """Publica una copia SQLite consistente al cerrar un trial, con un único escritor."""
    from run_spot import describe, gcloud

    db = Path(storage.removeprefix("sqlite:///")).resolve()
    generacion = os.environ.get("BO_GENERACION")
    if not generacion or not generacion.isdecimal():
        raise ValueError("Definí BO_GENERACION con 0 o la generación restaurada")
    if not storage.startswith("sqlite:///") or not remoto.startswith("gs://"):
        raise ValueError("El respaldo BO requiere SQLite local y una URI gs://")

    def publicar(*_):
        nonlocal generacion
        with tempfile.TemporaryDirectory(dir=db.parent) as directorio:
            copia = Path(directorio) / "optuna_n1.db"
            with closing(sqlite3.connect(db)) as origen, closing(sqlite3.connect(copia)) as destino:
                origen.backup(destino)
            gcloud("cp", f"--if-generation-match={generacion}", str(copia), remoto)
        generacion, _ = describe(remoto)

    return publicar


def optimizar(args, optuna):
    if args.trials < 1 or args.hilos < 1:
        raise ValueError("--trials y --hilos deben ser mayores a cero")
    if args.storage.startswith("sqlite:///"):
        Path(args.storage.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    remoto = os.environ.get("BO_CHECKPOINT")
    publicar = respaldo_sqlite(args.storage, remoto) if remoto else None
    fotos, clases, excluidos = preparar(args.dataset)
    generacion_inicial_sin_trials = bool(publicar and os.environ.get("BO_GENERACION") == "0")
    resultados = {}
    tablas = []

    for nombre, (rama, frac, seed_base) in RAMAS.items():
        base = stacking.configuracion_n1(rama)
        estudio = optuna.create_study(
            study_name=nombre, storage=args.storage, load_if_exists=True, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        # Un proceso por estudio. Un trial interrumpido no consume el presupuesto.
        for trial in estudio.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            estudio.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        completos = estudio.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        pendientes = estudio.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
        if not completos and not pendientes:
            # El baseline usa sus parámetros exactos (incluido max_depth por defecto),
            # aunque alguno esté fuera del espacio de búsqueda de los trials nuevos.
            fijos = {**base["params"], **{k: base[k] for k in ("rondas", "decay", "peso_b2")}}
            estudio.enqueue_trial(fijos, user_attrs={"baseline": True})

        def objetivo(trial):
            config = base if trial.user_attrs.get("baseline") else propuesta(trial, rama, base)
            trial.set_user_attr("config_n1", config)
            auc, ap = evaluar(fotos, clases, excluidos, rama, frac, seed_base, config, args.hilos)
            trial.set_user_attr("auc_por_mes", auc)
            trial.set_user_attr("ap_por_mes", ap)
            trial.set_user_attr("ap_medio", sum(ap.values()) / len(ap))
            return sum(auc.values()) / len(auc)

        faltan = max(0, args.trials - len(completos))
        if faltan:
            generacion_inicial_sin_trials = False
            estudio.optimize(objetivo, n_trials=faltan, callbacks=[publicar] if publicar else None)
        ganador = estudio.best_trial
        baseline = next(t for t in estudio.trials
                        if t.value is not None and t.user_attrs.get("baseline"))
        resultados[nombre] = {
            **ganador.user_attrs["config_n1"], "trial": ganador.number,
            "baseline_auc": baseline.value, "best_auc": ganador.value,
            "auc_por_mes": ganador.user_attrs["auc_por_mes"],
            "baseline_auc_por_mes": baseline.user_attrs["auc_por_mes"],
            "ap_medio": ganador.user_attrs["ap_medio"],
            "ap_por_mes": ganador.user_attrs["ap_por_mes"],
        }
        tablas.append(estudio.trials_dataframe().assign(rama=nombre))
        print(f"{nombre}: baseline={baseline.value:.5f} mejor={ganador.value:.5f}", flush=True)

    if publicar and generacion_inicial_sin_trials:
        publicar()
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    csv = args.salida.with_name("bo_nivel1_trials.csv")
    pd.concat(tablas, ignore_index=True).to_csv(csv, index=False)
    temporal = args.salida.with_suffix(".tmp")
    temporal.write_text(json.dumps(resultados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporal.replace(args.salida)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--trials", type=int, default=60)
    p.add_argument("--storage", default="sqlite:///estado_bo/optuna_n1.db")
    p.add_argument("--salida", type=Path, default=Path("resultados/bo_nivel1_best.json"))
    p.add_argument("--hilos", type=int, default=cfg.NUM_HILOS)
    args = p.parse_args()
    try:
        import optuna
    except ModuleNotFoundError as exc:
        if exc.name != "optuna":
            raise
        p.exit(2, "Optuna no está instalado. Ejecutá: pip install optuna\n")
    optimizar(args, optuna)


if __name__ == "__main__":
    main()
