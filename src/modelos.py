"""
================================================================================
MODULO: modelos.py — Entrenamiento, prediccion, ensemble y guardado de modelos
================================================================================
Que hace:
  - Define la clase `ModeloLGB` (lista de boosters de LightGBM + columnas +
    tasa de submuestreo para corregir probabilidades a escala real).
  - `entrenar_lgb`: entrena un semillerio de LightGBM sobre target combinado
    `BAJA+1 + BAJA+2` (con peso opcional `peso_b2` para BAJA+2 y decay temporal),
    excluyendo automaticamente los meses rotos.
  - `combinar_ensemble`: utilidad opcional para promediar rankings percentiles.
    No se usa en la recomendación oficial.
  - `guardar_modelo` / `cargar_modelo`: guarda/lee modelos en `estado/modelos/`.

Si queres agregar otro modelo (ej. CatBoost o XGBoost):
  - Solo agregas una funcion `entrenar_catboost()` que devuelva un objeto con
    metodo `.predecir(X)` y lo sumas en `main.py`.
================================================================================
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

import config as cfg
from src.datos import mes_menos
from src.operacion import escribir_atomico, json_atomico, verificar_presupuesto
from src.features import alinear_columnas


def corregir_probabilidad(p: np.ndarray, frac_continua: float) -> np.ndarray:
    """Deshace el submuestreo de negativos para devolver probabilidades en escala real."""
    b = float(frac_continua)
    return (b * p / (b * p + (1.0 - p))).astype("float64")


def _origen_directo(col, originales):
    """Identifica variables originales y derivados de una sola variable."""
    if col in originales:
        return col
    if col.startswith(("stk_", "dom_")):
        return None
    for prefijo in ("cur_", "pctdelta1_", "pctlag1_", "pct_"):
        if col.startswith(prefijo):
            col = col[len(prefijo):]
            break
    if col in originales:
        return col
    sufijos = (
        "_pos_rango4", "_ratio_avg4", "_desvio_tend4", "_ratiolag1",
        "_ratioavg3", "_ratiomax3", "_delta1", "_delta2", "_delta3",
        "_lag1", "_lag2", "_lag3", "_avg3", "_avg4", "_max3",
        "_max4", "_min3", "_min4", "_rango4", "_slope4", "_zscore4",
    )
    for sufijo in sufijos:
        if col.endswith(sufijo) and col[:-len(sufijo)] in originales:
            return col[:-len(sufijo)]
    return None


def _caminos_por_hoja(arbol, grupos):
    """Por hoja, reúne los cambios de valor atribuibles a cada variable."""
    hojas = {}

    def recorrer(nodo, aportes):
        if "leaf_index" in nodo:
            hojas[nodo["leaf_index"]] = aportes
            return
        if "split_feature" not in nodo:  # Árbol constante.
            hojas[0] = {}
            return
        grupo = grupos[nodo["split_feature"]]
        for lado in ("left_child", "right_child"):
            hijo = nodo[lado]
            ruta = aportes.copy()
            if grupo is not None:
                valor = hijo["leaf_value"] if "leaf_value" in hijo else hijo["internal_value"]
                ruta[grupo] = ruta.get(grupo, 0.0) + valor - nodo["internal_value"]
            recorrer(hijo, ruta)

    recorrer(arbol, {})
    ancho = max((len(ruta) for ruta in hojas.values()), default=0)
    indices = np.full((len(hojas), ancho), -1, dtype=np.int32)
    valores = np.zeros((len(hojas), ancho), dtype=np.float64)
    for hoja, ruta in hojas.items():
        for i, (grupo, valor) in enumerate(ruta.items()):
            indices[hoja, i] = grupo
            valores[hoja, i] = valor
    return indices, valores


def _texto_motivo(nombre, columna, valor):
    etiquetas = {
        "ctrx_quarter": "Transacciones del trimestre",
        "mcuentas_saldo": "Saldo en cuentas",
        "cliente_antiguedad": "Antigüedad del cliente",
        "cproductos": "Cantidad de productos",
        "mpayroll": "Acreditación de sueldo",
    }
    etiqueta = etiquetas.get(nombre, nombre)
    if pd.isna(valor):
        return f"{etiqueta} ({columna}): sin dato"
    if columna in {f"{nombre}_delta1", f"{nombre}_delta2", f"{nombre}_delta3"}:
        meses = int(columna[-1])
        periodo = "respecto del mes anterior" if meses == 1 else f"respecto de hace {meses} meses"
        cambio = "bajó" if valor < 0 else "subió" if valor > 0 else "sin cambio"
        detalle = f" {abs(valor):.2f}" if valor else ""
        return f"{etiqueta}: {cambio}{detalle} {periodo}"
    if columna == f"cur_{nombre}_ratio_avg4":
        return f"{etiqueta}: {valor:.2f} veces su promedio de cuatro meses"
    if columna in {nombre, f"cur_{nombre}"}:
        return f"{etiqueta}: {valor:.2f} en el mes"
    return f"{etiqueta} ({columna}): {valor:.2f}"


@dataclass
class ModeloLGB:
    nombre: str
    boosters: list
    cols: list[str]
    frac_continua: float
    train_hasta: int
    meses_train: list[int]
    drifted_vars: list[str] = field(default_factory=list)

    def predecir(self, X: pd.DataFrame) -> np.ndarray:
        """Predice alineando automaticamente columnas (si falta alguna, pone NaN)."""
        Xa = alinear_columnas(X, self.cols)
        p_raw = np.mean([b.predict(Xa, num_threads=cfg.NUM_HILOS) for b in self.boosters], axis=0)
        return corregir_probabilidad(p_raw, self.frac_continua)


    def motivos_contacto(self, X: pd.DataFrame, originales: list[str]) -> pd.DataFrame:
        """Dos aportes positivos directos según los caminos del ensamble.

        Los aportes son cambios acumulados en el margen de cada booster.
        No descompone las señales de stacking ni las variables compuestas.
        """
        nombres = sorted(set(originales))
        codigos = {nombre: i for i, nombre in enumerate(nombres)}
        grupos = [codigos.get(_origen_directo(col, codigos)) for col in self.cols]
        resultado = pd.DataFrame(index=X.index)
        resultado["perfil_marketing"] = None
        if X.empty or not nombres:
            for k in (1, 2):
                resultado[f"motivo_riesgo_{k}"] = None
                resultado[f"aporte_riesgo_{k}"] = np.nan
            return resultado

        alineado = alinear_columnas(X, self.cols)
        # La última columna absorbe posiciones de relleno de cada camino.
        aportes_columnas = np.zeros((len(X), len(self.cols) + 1))
        columnas_por_grupo = [[] for _ in nombres]
        for columna, grupo in enumerate(grupos):
            if grupo is not None:
                columnas_por_grupo[grupo].append(columna)
        columnas_validas = [i if grupo is not None else None for i, grupo in enumerate(grupos)]
        filas = np.arange(len(X))
        for booster in self.boosters:
            hojas = np.asarray(booster.predict(alineado, pred_leaf=True, num_threads=cfg.NUM_HILOS)).reshape(len(X), -1)
            for i, arbol in enumerate(booster.dump_model()["tree_info"]):
                indices, valores = _caminos_por_hoja(arbol["tree_structure"], columnas_validas)
                for posicion in range(indices.shape[1]):
                    ids = indices[hojas[:, i], posicion]
                    aportes_columnas[filas, ids] += valores[hojas[:, i], posicion]

        aportes = np.column_stack([
            aportes_columnas[:, columnas].sum(axis=1)
            for columnas in columnas_por_grupo
        ]) / len(self.boosters)
        top = np.argsort(-aportes, axis=1, kind="stable")[:, :2]
        perfiles = [[] for _ in filas]
        valores_observados = alineado.to_numpy(copy=False)
        for i in range(2):
            if i >= top.shape[1]:
                resultado[f"motivo_riesgo_{i+1}"] = None
                resultado[f"aporte_riesgo_{i+1}"] = np.nan
                continue
            valores = aportes[filas, top[:, i]]
            resultado[f"motivo_riesgo_{i+1}"] = np.where(
                valores > 0, np.asarray(nombres, dtype=object)[top[:, i]], None
            )
            resultado[f"aporte_riesgo_{i+1}"] = np.where(valores > 0, valores, np.nan)
            for fila in filas[valores > 0]:
                grupo = top[fila, i]
                candidatas = columnas_por_grupo[grupo]
                columna = candidatas[np.argmax(aportes_columnas[fila, candidatas])]
                perfiles[fila].append(_texto_motivo(
                    nombres[grupo], self.cols[columna], valores_observados[fila, columna]
                ))
        resultado["perfil_marketing"] = [" · ".join(partes) or None for partes in perfiles]
        return resultado

    def importancia_por_variable_base(self) -> dict[str, float]:
        """Importancia (gain) normalizada y agregada por variable cruda de origen."""
        g = pd.Series(np.sum([b.feature_importance("gain") for b in self.boosters], axis=0), index=self.cols)
        total = float(g.sum())
        if total <= 0:
            return {}
        g = g / total
        out = {}
        sufijos = (
            "_ratiolag1", "_ratioavg3", "_ratiomax3", "_delta1", "_delta2", "_delta3",
            "_lag1", "_lag2", "_lag3", "_avg3", "_avg4", "_max3", "_max4", "_min3", "_min4",
            "_rango4", "_pos_rango4", "_slope4", "_ratio_avg4", "_zscore4", "_desvio_tend4",
        )
        prefijos = ("cur_", "pctdelta1_", "pctlag1_", "pct_")
        for col, val in g.items():
            base = col
            for pre in prefijos:
                if base.startswith(pre):
                    base = base[len(pre):]
                    break
            for suf in sufijos:
                if base.endswith(suf):
                    base = base[:-len(suf)]
                    break
            out[base] = out.get(base, 0.0) + float(val)
        return out


def entrenar_lgb(
    nombre: str,
    matrices_train: dict[int, pd.DataFrame],
    clases: dict[int, pd.Series],
    cols: list[str],
    train_hasta: int,
    cfg_modelo: dict,
    semillas: list[int],
    frac_continua: float,
    ventana: int,
    meses_excluidos: set[int] = frozenset(),
    num_hilos: int | None = None,
    mes_objetivo: int | None = None,
) -> ModeloLGB:
    """Entrena un semillerio LightGBM usando los ultimos `ventana` meses <= train_hasta
    que tengan clase conocida y NO esten en `meses_excluidos`."""
    disponibles = [
        m for m in sorted(matrices_train)
        if m <= train_hasta and m not in meses_excluidos and m in clases and clases[m].notna().any()
    ]
    meses = disponibles[-ventana:]
    if not meses:
        raise ValueError(f"No hay meses sanos elegibles para entrenar {nombre}.")
    assert meses, f"No hay meses con clase conocida <= {train_hasta} para entrenar {nombre}."
    # Candado anti-leak: verifica con aritmetica real de meses que m + GAP <= mes_objetivo
    if mes_objetivo is not None:
        violaciones = [m for m in meses if mes_menos(m, -cfg.GAP_CLASE) > int(mes_objetivo)]
        assert not violaciones, f"LEAK detectado en {nombre} para {mes_objetivo}: meses {violaciones}"

    params = {**cfg_modelo["params"], "num_threads": int(num_hilos or cfg.NUM_HILOS)}
    rondas = int(cfg_modelo["rondas"])
    decay = float(cfg_modelo["decay"])
    peso_b2 = float(cfg_modelo.get("peso_b2", 1.0))

    boosters = []
    for s in semillas:
        verificar_presupuesto()
        rng = np.random.default_rng(s)
        Xs, ys, ws = [], [], []
        for i, m in enumerate(meses):
            Xm = matrices_train[m]
            c_ser = clases[m].reindex(Xm.index)
            ok = c_ser.notna().to_numpy()
            y_b12 = c_ser.isin(["BAJA+1", "BAJA+2"]).to_numpy().astype("int8")
            is_b2 = (c_ser == "BAJA+2").to_numpy()
            keep = ok & ((y_b12 == 1) | (rng.random(len(y_b12)) < frac_continua))

            Xs.append(alinear_columnas(Xm.iloc[keep], cols))
            ys.append(y_b12[keep])
            w_mes = decay ** (len(meses) - 1 - i)
            ws.append(np.where(is_b2[keep], w_mes * peso_b2, w_mes).astype("float32"))

        dtr = lgb.Dataset(pd.concat(Xs), label=np.concatenate(ys), weight=np.concatenate(ws))
        bst = lgb.train({**params, "seed": s}, dtr, num_boost_round=rondas, callbacks=[verificar_presupuesto])
        boosters.append(bst)

    return ModeloLGB(
        nombre=nombre,
        boosters=boosters,
        cols=list(cols),
        frac_continua=frac_continua,
        train_hasta=int(train_hasta),
        meses_train=[int(m) for m in meses],
    )


def combinar_ensemble(preds_por_modelo: dict[str, np.ndarray], pesos: dict[str, float]) -> np.ndarray:
    """Combina modelos por promedio ponderado de rankings percentiles (inmune a
    diferencias de calibracion entre modelos). Devuelve un score en [0, 1]."""
    activos = [(m, w) for m, w in pesos.items() if m in preds_por_modelo and w > 0]
    assert activos, "No hay modelos activos para construir el ensemble."
    total_w = sum(w for _, w in activos)
    score = np.zeros(len(next(iter(preds_por_modelo.values()))), dtype="float64")
    for m, w in activos:
        rk = pd.Series(preds_por_modelo[m]).rank(pct=True).to_numpy("float64")
        score += (w / total_w) * rk
    return score


def guardar_modelo(modelo: ModeloLGB, carpeta: Path):
    carpeta.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(modelo.boosters):
        escribir_atomico(carpeta / f"{modelo.nombre}_{i}.txt", lambda p: p.write_text(b.model_to_string(), encoding="utf-8"))
    meta = dict(
        nombre=modelo.nombre,
        cols=modelo.cols,
        frac_continua=modelo.frac_continua,
        train_hasta=modelo.train_hasta,
        meses_train=modelo.meses_train,
        n_boosters=len(modelo.boosters),
        drifted_vars=list(modelo.drifted_vars),
    )
    json_atomico(carpeta / f"{modelo.nombre}.json", meta)


def cargar_modelo(nombre: str, carpeta: Path) -> ModeloLGB:
    meta = json.loads((carpeta / f"{nombre}.json").read_text(encoding="utf-8"))
    boosters = [
        lgb.Booster(model_str=(carpeta / f"{nombre}_{i}.txt").read_text(encoding="utf-8"))
        for i in range(meta["n_boosters"])
    ]
    return ModeloLGB(
        nombre=meta["nombre"],
        boosters=boosters,
        cols=meta["cols"],
        frac_continua=meta["frac_continua"],
        train_hasta=meta["train_hasta"],
        meses_train=meta["meses_train"],
        drifted_vars=list(meta.get("drifted_vars", [])),
    )
