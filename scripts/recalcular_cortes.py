"""Recalcula los cupos operativos (R2 causal) y métricas de una corrida ya ejecutada,
SIN reentrenar modelos ni modificar probabilidades.

Uso:
  python scripts/recalcular_cortes.py /ruta/al/entorno
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from src import comercial, datos, marketing, monitoreo, operacion, reporte


def recalcular_entorno(root: Path) -> None:
    root = root.resolve()
    estado = root / "estado"
    salida = root / "output"
    if not (estado / "historial.json").is_file() or not (estado / "bundle.json").is_file():
        raise FileNotFoundError(f"Faltan estado/historial.json o estado/bundle.json en {root}")

    cfg.ESTADO_DIR, cfg.OUTPUT_DIR = estado, salida
    bundle = json.loads((estado / "bundle.json").read_text(encoding="utf-8"))
    historial = sorted(json.loads((estado / "historial.json").read_text(encoding="utf-8")), key=lambda h: int(h["mes"]))
    excluidos = json.loads((estado / "meses_rotos.json").read_text(encoding="utf-8")) if (estado / "meses_rotos.json").is_file() else []
    cal_2019 = bundle.get("cortes_calibracion") or []

    meses_hist = datos.meses_en_historia()
    raw = datos.cargar_historia(meses_hist)
    clases = datos.calcular_clase_ternaria(raw, hasta_mes=max(raw))

    nuevo_hist = []
    resumen = []
    for h in historial:
        mes = int(h["mes"])
        csv_path = salida / f"churn_{mes}.csv"
        if not csv_path.is_file():
            nuevo_hist.append(h)
            continue

        frac_corte, cortes_usados = monitoreo.elegir_corte_mensual(
            nuevo_hist, cfg.FRAC_CORTE_DEFAULT, mes_actual=mes, cortes_calibracion=cal_2019,
        )
        df = pd.read_csv(csv_path, low_memory=False)
        n = len(df)
        k_envios = int(round(frac_corte * n))

        ids = df[cfg.ID_COL].to_numpy()
        prob = df["probabilidad"].to_numpy("float64")
        orden = np.lexsort((ids, -prob))
        enviar = np.zeros(n, dtype="int8")
        enviar[orden[:k_envios]] = 1
        rank_pos = np.empty(n, dtype="int32")
        rank_pos[orden] = np.arange(1, n + 1)
        pct_riesgo = rank_pos / max(n, 1)
        segmento = np.where(
            rank_pos <= int(np.ceil(k_envios / 2)), "Critico",
            np.where(rank_pos <= k_envios, "Alto", np.where(pct_riesgo <= 0.10, "Medio", "Bajo")),
        )
        df["enviar"] = enviar
        df["rank_riesgo"] = rank_pos
        df["segmento_riesgo"] = segmento
        df["prioridad_comercial"] = np.where(enviar == 1, np.where(segmento == "Critico", "1 · Alta", "2 · Media"), "Sin contacto")
        df = df.sort_values("rank_riesgo").reset_index(drop=True)

        comercial.validar_salida(df, pd.Index(ids), k_envios)
        operacion.escribir_atomico(csv_path, lambda p: df.to_csv(p, sep=",", index=False))

        h_new = dict(h)
        h_new["n_envios"] = int(k_envios)
        h_new["frac_corte"] = round(float(frac_corte), 5)
        h_new["fuente_corte"] = "mediana_acumulada_maduros"
        h_new["cortes_usados"] = cortes_usados
        h_new["comercial"] = comercial.resumir(df)

        # Recalcular solape al nuevo cupo
        top_of = set(df.loc[df["enviar"] == 1, cfg.ID_COL])
        solape = {}
        for col in [c for c in df.columns if c.startswith("prob_")]:
            clave = col[5:]
            v = df[col].to_numpy("float64")
            top_k = set(df[cfg.ID_COL].to_numpy()[np.lexsort((df[cfg.ID_COL].to_numpy(), -v))[:k_envios]])
            solape[clave] = round(len(top_of & top_k) / max(k_envios, 1), 4)
        h_new["solape"] = solape

        # Si el mes ya estaba cerrado (T+2 maduro), recalcular métricas al mismo nuevo cupo
        gan_antes = ((h.get("realizado") or {}).get("oficial") or {}).get("gan_entregada_M")
        gan_desp = None
        if h.get("realizado") and mes in clases and clases[mes].notna().any():
            df_idx = df.set_index(cfg.ID_COL)
            c_al = clases[mes].reindex(df_idx.index)
            ok = c_al.notna().to_numpy()
            y_b2 = (c_al == "BAJA+2").to_numpy().astype("int8")[ok]
            real = {}
            env_of = (df_idx["enviar"].to_numpy() == 1)[ok]
            real["oficial"] = monitoreo.calcular_metricas_reales(
                y_b2, df_idx["probabilidad"].to_numpy("float64")[ok], env_of,
            )
            for col in [c for c in df_idx.columns if c.startswith("prob_")]:
                clave = col[5:]
                p_vec = df_idx[col].to_numpy("float64")
                env_m = np.zeros(len(df_idx), dtype=bool)
                env_m[np.lexsort((df_idx.index.to_numpy(), -p_vec))[:k_envios]] = True
                real[clave] = monitoreo.calcular_metricas_reales(y_b2, p_vec[ok], env_m[ok])
            h_new["realizado"] = real
            gan_desp = real["oficial"]["gan_entregada_M"]

        nuevo_hist.append(h_new)
        resumen.append((mes, round(100 * h.get("frac_corte", 0), 2), round(100 * frac_corte, 2), gan_antes, gan_desp))

    operacion.json_atomico(estado / "historial.json", nuevo_hist)

    # Invalidar solo el análisis de Marketing del último mes para regenerarlo con el nuevo enviar=1
    if nuevo_hist:
        ult_mes = int(nuevo_hist[-1]["mes"])
        mkt_p = marketing.ruta_analisis(ult_mes)
        if mkt_p.is_file():
            mkt_p.unlink()

    _, html = reporte.generar_reportes(nuevo_hist, excluidos, bundle)

    # Si existe snapshot de interfaz web, actualizar el último para que se vea al refrescar
    interfaz_dir = root / ".interfaz"
    if interfaz_dir.is_dir():
        snaps = sorted(interfaz_dir.glob("*/salidas/reporte_produccion.html"), key=lambda p: p.stat().st_mtime)
        if snaps:
            snaps[-1].write_text(html.read_text(encoding="utf-8"), encoding="utf-8")

    print("Resumen de cortes recalculados:")
    tot_a, tot_d = 0.0, 0.0
    for mes, fa, fd, ga, gd in resumen:
        if ga is not None and gd is not None:
            tot_a += ga
            tot_d += gd
            print(f"  {mes}: cupo {fa:5.2f}% -> {fd:5.2f}% | gan {ga:6.2f}M -> {gd:6.2f}M ({gd-ga:+6.2f}M)")
        else:
            print(f"  {mes}: cupo {fa:5.2f}% -> {fd:5.2f}% | (abierto, pendiente T+2)")
    if tot_a or tot_d:
        print(f"  TOTAL cerrados: {tot_a:.2f}M -> {tot_d:.2f}M ({tot_d - tot_a:+.2f}M)")
    print(f"Dashboard actualizado: {html}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entornos", nargs="+", type=Path)
    args = parser.parse_args()
    for ent in args.entornos:
        recalcular_entorno(ent)


if __name__ == "__main__":
    main()
