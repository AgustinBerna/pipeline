"""
Experimento causal de selección de pesos del Ensemble M5 = (1-w)*M3 + w*M4.

Bloques evaluados (cero leak):
  A) Selección estricta 100% pre-2020: folds 201908, 201909, 201910
     (tanto X como target BAJA+2 están 100% contenidos en las fotos 201901..201912).
  B) Cierre 2019 OOT: 201911, 201912 (modelos entrenados <= 201910; targets maduran en 202001/02).
  C) Validación ciega OOT 2020: 202001..202006 (usando prob_stack_v2 y prob_et_drift_pruned
     ya emitidos en <repo>/output/churn_<mes>.csv).

Uso:
  python exp_pesos_m5_2019.py --repo /ruta/a/pipeline_main --out-dir resultados/pesos_m5_m3_m4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PESOS_W4 = [0.00, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
MESES_2019_STRICT = [201908, 201909, 201910]
MESES_2019_EXTRA = [201911, 201912]
MESES_2019_ALL = MESES_2019_STRICT + MESES_2019_EXTRA
MESES_2020_OOT = [202001, 202002, 202003, 202004, 202005, 202006]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                        help="Ruta al directorio del pipeline (rama main con estado/ y output/).")
    parser.add_argument("--out-dir", type=Path, default=Path("resultados/pesos_m5_m3_m4"),
                        help="Directorio donde guardar CSV y metadatos.")
    parser.add_argument("--boot", type=int, default=300, help="Réplicas bootstrap pareado.")
    args = parser.parse_args()

    repo = args.repo.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))

    import config as cfg
    from src import calidad, datos, features, modelos, stacking

    def _preparar_historia_y_clases():
        bundle = json.loads((cfg.ESTADO_DIR / "bundle.json").read_text(encoding="utf-8"))
        spec = bundle["spec"]
        ref_cal = bundle["ref_calidad"]
        imp_base = bundle.get("imp_base")
        raw = datos.cargar_historia(datos.meses_en_historia())
        fuente_corr, excluidos, prev = {}, set(), None
        for m in sorted(raw):
            df_m = calidad.normalizar_fechas(raw[m], spec["fechas"])
            ch = calidad.chequear_mes(df_m, ref_cal, spec["base"], mes=m, prev=prev, imp_base=imp_base)
            df_c = calidad.corregir_mes(df_m, ch, spec["base"])
            fuente_corr[m] = df_c
            if ch["excluir_de_train"]:
                excluidos.add(m)
            prev = df_c
        clases_2019 = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=201912)
        clases_full = datos.calcular_clase_ternaria(fuente_corr, hasta_mes=max(fuente_corr))
        return bundle, spec, fuente_corr, excluidos, clases_2019, clases_full

    def generar_preds_2019():
        cache_path = out_dir / "preds_2019_oot.parquet"
        meta_path = out_dir / "meta_2019_oot.json"
        if cache_path.is_file() and meta_path.is_file():
            return pd.read_parquet(cache_path), json.loads(meta_path.read_text(encoding="utf-8"))

        t0 = time.time()
        bundle, spec, fuente_corr, excluidos, clases_2019, clases_full = _preparar_historia_y_clases()
        orig_set, cols_stk = set(spec["base"]), bundle["cols_stk"]
        cache_pct, X_fe_by_m, X_m3_by_m = {}, {}, {}
        for m in datos.rango_meses(201901, 201912):
            X_fe = features.construir_features_mes(fuente_corr, spec, m, cache_pct=cache_pct)
            X_stk = stacking.construir_features_stack(m, X_fe.index)
            X_fe_by_m[m] = X_fe
            X_m3_by_m[m] = pd.concat([X_fe, X_stk], axis=1)

        hilos_tot = int(cfg.NUM_HILOS)
        hilos_m3 = max(1, hilos_tot // 2)
        hilos_m4 = max(1, hilos_tot - hilos_m3)
        filas_out, meta_folds = [], {}

        for m_eval in MESES_2019_ALL:
            tf = time.time()
            train_hasta = datos.mes_menos(m_eval, cfg.GAP_CLASE)
            clases_train = clases_2019 if m_eval in MESES_2019_STRICT else clases_full
            meses_tr = [
                m for m in sorted(X_m3_by_m)
                if m <= train_hasta and m not in excluidos and m in clases_train and clases_train[m].notna().any()
            ][-cfg.VENTANA_LARGA:]

            drifted_info = features.detectar_vars_drift_m2(
                fuente_corr, meses_tr, m_eval, spec["base"], cfg.UMBRAL_PSI_DRIFT_M2,
            )
            drifted_vars = [v for v, _ in drifted_info]
            cache_pct_extra = {}
            X_m4_eval = features.preparar_matriz_m2(
                X_fe_by_m[m_eval], fuente_corr, m_eval, drifted_vars, orig_set, cache_pct_extra,
            )
            cols_m4 = list(X_m4_eval.columns)

            matrices_tr = {}
            for m in meses_tr:
                if drifted_vars:
                    b_dpct = features.construir_bloque_pct_drift(fuente_corr, drifted_vars, m, X_m3_by_m[m].index, cache_pct_extra)
                    matrices_tr[m] = pd.concat([X_m3_by_m[m], b_dpct], axis=1) if not b_dpct.empty else X_m3_by_m[m]
                else:
                    matrices_tr[m] = X_m3_by_m[m]

            def _fit_m3():
                return modelos.entrenar_lgb(
                    nombre="stack_v2", matrices_train=matrices_tr, clases=clases_train,
                    cols=cols_stk, train_hasta=train_hasta, cfg_modelo=cfg.CFG_STACK_V2,
                    semillas=cfg.SEMILLAS_OFICIAL, frac_continua=cfg.FRAC_CONTINUA_M3,
                    ventana=cfg.VENTANA_LARGA, meses_excluidos=excluidos,
                    num_hilos=hilos_m3, mes_objetivo=m_eval,
                )

            def _fit_m4():
                mod = modelos.entrenar_lgb(
                    nombre="et_drift_pruned", matrices_train=matrices_tr, clases=clases_train,
                    cols=cols_m4, train_hasta=train_hasta, cfg_modelo=cfg.CFG_ET_DRIFT,
                    semillas=cfg.SEMILLAS_MODELO_2, frac_continua=cfg.FRAC_CONTINUA_M2,
                    ventana=cfg.VENTANA_LARGA, meses_excluidos=excluidos,
                    num_hilos=hilos_m4, mes_objetivo=m_eval,
                )
                mod.drifted_vars = list(drifted_vars)
                return mod

            with ThreadPoolExecutor(max_workers=2) as ex:
                m3 = ex.submit(copy_context().run, _fit_m3).result()
                m4 = ex.submit(copy_context().run, _fit_m4).result()

            p3, p4 = m3.predecir(X_m3_by_m[m_eval]), m4.predecir(X_m4_eval)
            idx = X_m3_by_m[m_eval].index
            c_eval = (clases_2019[m_eval] if m_eval in MESES_2019_STRICT else clases_full[m_eval]).reindex(idx)
            y_b2 = (c_eval == "BAJA+2").to_numpy().astype("int8")

            filas_out.append(pd.DataFrame({
                "mes": np.int32(m_eval), cfg.ID_COL: idx.to_numpy(),
                "y_baja2": y_b2, "p_m3": p3.astype("float64"), "p_m4": p4.astype("float64"),
            }))
            meta_folds[str(m_eval)] = dict(
                train_hasta=int(train_hasta), n_meses_train=len(meses_tr),
                meses_train=[int(x) for x in meses_tr], n_clientes=int(len(idx)),
                n_baja2=int(y_b2.sum()), drifted_vars=drifted_info,
                tiempo_s=round(time.time() - tf, 1),
            )
            print(f"[{time.time()-t0:5.1f}s] Fold {m_eval} ({time.time()-tf:.1f}s) | AUC M3={roc_auc_score(y_b2, p3):.5f} | AUC M4={roc_auc_score(y_b2, p4):.5f}")
            del matrices_tr, m3, m4
            gc.collect()

        df_preds = pd.concat(filas_out, ignore_index=True)
        df_preds.to_parquet(cache_path, index=False)
        meta_path.write_text(json.dumps(meta_folds, indent=2), encoding="utf-8")
        return df_preds, meta_folds

    def cargar_preds_2020():
        _, _, _, _, _, clases_full = _preparar_historia_y_clases()
        filas, cupos = [], {}
        for m in MESES_2020_OOT:
            csv_p = cfg.OUTPUT_DIR / f"churn_{m}.csv"
            if not csv_p.is_file():
                continue
            df = pd.read_csv(csv_p, usecols=[cfg.ID_COL, "enviar", "prob_stack_v2", "prob_et_drift_pruned"]).set_index(cfg.ID_COL)
            c_eval = clases_full[m].reindex(df.index)
            ok = c_eval.notna().to_numpy()
            df = df.iloc[ok]
            y_b2 = (c_eval.iloc[ok] == "BAJA+2").to_numpy().astype("int8")
            cupos[m] = int(df["enviar"].sum())
            filas.append(pd.DataFrame({
                "mes": np.int32(m), cfg.ID_COL: df.index.to_numpy(),
                "y_baja2": y_b2, "p_m3": df["prob_stack_v2"].to_numpy("float64"),
                "p_m4": df["prob_et_drift_pruned"].to_numpy("float64"),
            }))
        return (pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()), cupos

    def combinar_score(p3, p4, w4, modo):
        if modo == "prob":
            return (1.0 - w4) * p3 + w4 * p4
        return (1.0 - w4) * pd.Series(p3).rank(pct=True).to_numpy("float64") + w4 * pd.Series(p4).rank(pct=True).to_numpy("float64")

    def eval_mes(y, score, k_env):
        n = len(y)
        orden = np.argsort(-score, kind="stable")
        hits = int(y[orden[:k_env]].sum())
        gan = (hits * cfg.GANANCIA_ACIERTO - (k_env - hits) * cfg.COSTO_ESTIMULO) / 1e6
        gan_acum = np.concatenate([[0.0], np.cumsum(np.where(y[orden] == 1, cfg.GANANCIA_ACIERTO, -cfg.COSTO_ESTIMULO))])
        suav = pd.Series(gan_acum).rolling(max(11, n // 300) | 1, center=True, min_periods=1).mean().to_numpy()
        prec_k = hits / max(k_env, 1)
        return dict(
            gan=gan, gan_opt=float(suav.max()) / 1e6,
            auc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)),
            hits=hits, prec_k=prec_k, rec_k=hits / max(int(y.sum()), 1),
            lift_k=prec_k / max(float(y.mean()), 1e-12),
        )

    def bootstrap_delta(datos_meses, w4, modo, B=300, seed=2026):
        rng = np.random.default_rng(seed)
        deltas = np.zeros(B, dtype="float64")
        paso = (cfg.GANANCIA_ACIERTO + cfg.COSTO_ESTIMULO) / 1e6
        for _, y, p3, p4, k_env in datos_meses:
            n, sc = len(y), combinar_score(p3, p4, w4, modo)
            for b in range(B):
                idx = rng.integers(0, n, size=n)
                yb = y[idx]
                h3 = int(yb[np.argpartition(-p3[idx], k_env - 1)[:k_env]].sum())
                he = int(yb[np.argpartition(-sc[idx], k_env - 1)[:k_env]].sum())
                deltas[b] += (he - h3) * paso
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        return float(lo), float(hi), float((deltas > 0).mean())

    def evaluar_bloque(nombre, df, meses, cupos=None):
        datos_meses = []
        for m in meses:
            sub = df.loc[df["mes"] == m]
            if sub.empty:
                continue
            y = sub["y_baja2"].to_numpy("int8")
            k_env = cupos[m] if (cupos and m in cupos) else int(round(cfg.FRAC_CORTE_DEFAULT * len(y)))
            datos_meses.append((m, y, sub["p_m3"].to_numpy("float64"), sub["p_m4"].to_numpy("float64"), k_env))
        res, base = [], {}
        for modo in ("prob", "rank"):
            for w4 in PESOS_W4:
                evs = {m: eval_mes(y, combinar_score(p3, p4, w4, modo), k) for m, y, p3, p4, k in datos_meses}
                gan_tot = sum(e["gan"] for e in evs.values())
                if w4 == 0.0:
                    base[modo] = gan_tot
                boot = bootstrap_delta(datos_meses, w4, modo, B=args.boot) if w4 in (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 1.00) else (None, None, None)
                res.append(dict(
                    bloque=nombre, modo=modo, w3=round(1.0 - w4, 2), w4=round(w4, 2),
                    gan_tot=round(gan_tot, 2), delta_m3=round(gan_tot - base[modo], 2),
                    gan_opt_tot=round(sum(e["gan_opt"] for e in evs.values()), 2),
                    auc_mean=round(float(np.mean([e["auc"] for e in evs.values()])), 5),
                    ap_mean=round(float(np.mean([e["ap"] for e in evs.values()])), 5),
                    prec_k=round(100.0 * float(np.mean([e["prec_k"] for e in evs.values()])), 2),
                    rec_k=round(100.0 * float(np.mean([e["rec_k"] for e in evs.values()])), 2),
                    lift_k=round(float(np.mean([e["lift_k"] for e in evs.values()])), 2),
                    hits_tot=int(sum(e["hits"] for e in evs.values())),
                    boot_lo=round(boot[0], 2) if boot[0] is not None else None,
                    boot_hi=round(boot[1], 2) if boot[1] is not None else None,
                    boot_pwin=round(100.0 * boot[2], 1) if boot[2] is not None else None,
                    por_mes={m: round(e["gan"], 2) for m, e in evs.items()},
                ))
        return pd.DataFrame(res)

    df_2019, _ = generar_preds_2019()
    bloques = [
        evaluar_bloque("A_2019_ESTRICTO_PRE2020 (201908..201910)", df_2019, MESES_2019_STRICT),
        evaluar_bloque("B1_2019_Q4 (201910..201912)", df_2019, [201910, 201911, 201912]),
        evaluar_bloque("B2_2019_COMPLETO (201908..201912)", df_2019, MESES_2019_ALL),
    ]
    df_2020, cupos_2020 = cargar_preds_2020()
    if not df_2020.empty:
        bloques.append(evaluar_bloque("C_2020_OOT_CIEGO (202001..202006)", df_2020, MESES_2020_OOT, cupos=cupos_2020))
    todo = pd.concat(bloques, ignore_index=True)
    todo.to_csv(out_dir / "resumen_pesos_m5.csv", index=False)
    print(f"OK -> {out_dir / 'resumen_pesos_m5.csv'}")


if __name__ == "__main__":
    main()
