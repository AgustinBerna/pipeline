"""
================================================================================
MODULO: datos.py — Lectura robusta, historia mensual y calculo de target
================================================================================
Que hace:
  - Aritmetica de meses AAAAMM (mes_menos, rango_meses).
  - Lee archivos CSV (input/<yyyymm>.csv) o Parquet de forma segura, forzando
    conversion numerica para tolerar formatos raros.
  - Mantiene una "historia cruda" en estado/historia/<yyyymm>.parquet (un archivo
    por mes, rapido de leer) para construir lags y cerrar meses pasados.
  - Calcula clase_ternaria (CONTINUA / BAJA+1 / BAJA+2) de forma 100% causal
    mirando presencia del cliente en mes+1 y mes+2.

Si queres cambiar algo:
  - Si la catedra cambia el separador del CSV (ej. ';' en vez de ','), solo
    cambia `sep=","` en `leer_csv_mes()`.
================================================================================
"""
from pathlib import Path
import numpy as np
import pandas as pd
import config as cfg
from src.operacion import escribir_atomico


# ------------------------------------------------------------------------------
# Utilidades de calendario AAAAMM
# ------------------------------------------------------------------------------
def mes_menos(mes: int, k: int) -> int:
    """Resta k meses a un entero AAAAMM (si k es negativo, suma meses)."""
    total = (mes // 100) * 12 + (mes % 100 - 1) - k
    return (total // 12) * 100 + (total % 12) + 1


def rango_meses(desde: int, hasta: int) -> list[int]:
    """Lista ordenada de todos los meses entre `desde` y `hasta` inclusive."""
    out, cur = [], int(desde)
    while cur <= hasta:
        out.append(cur)
        cur = mes_menos(cur, -1)
    return out


# ------------------------------------------------------------------------------
# Lectura segura de archivos crudos
# ------------------------------------------------------------------------------
def _limpiar_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Asegura tipos consistentes (ID int64, foto_mes int32, features float32).
    Si una columna vino con texto inesperado, convierte errores a NaN sin romper."""
    if cfg.ID_COL not in df.columns:
        raise ValueError(f"Falta la columna obligatoria '{cfg.ID_COL}' en el archivo.")
    ids = pd.to_numeric(df[cfg.ID_COL], errors="raise")
    if not (np.isfinite(ids) & (ids % 1 == 0) & (ids > 0) & (ids < 2**63)).all():
        raise ValueError("Los IDs deben ser enteros positivos, finitos y sin nulos.")
    df[cfg.ID_COL] = ids.astype("int64")
    if cfg.MES_COL in df.columns:
        meses = pd.to_numeric(df[cfg.MES_COL], errors="raise")
        if not (np.isfinite(meses) & (meses % 1 == 0) & meses.mod(100).between(1, 12)).all():
            raise ValueError("foto_mes debe contener meses AAAAMM válidos.")
        df[cfg.MES_COL] = meses.astype("int32")

    for c in df.columns:
        if c in (cfg.ID_COL, cfg.MES_COL, cfg.CLASE_COL):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].astype("float32")
    return df


def leer_csv_mes(ruta: Path, mes_esperado: int | None = None) -> pd.DataFrame:
    """Lee un input/<yyyymm>.csv de la catedra (separador ',', con encabezado, sin clase)."""
    df = pd.read_csv(ruta, sep=",", low_memory=False)
    if cfg.MES_COL not in df.columns and mes_esperado is not None:
        df[cfg.MES_COL] = int(mes_esperado)
    df = _limpiar_tipos(df)
    if mes_esperado is not None:
        if not df[cfg.MES_COL].eq(int(mes_esperado)).all():
            raise ValueError(f"El archivo contiene filas de otro mes; se esperaba {mes_esperado}.")
    if cfg.CLASE_COL in df:
        raise ValueError("El archivo mensual debe venir sin clase_ternaria.")
    if df[cfg.ID_COL].duplicated().any():
        raise ValueError("Hay clientes duplicados; corregir el archivo antes de procesarlo.")
    if df.empty:
        raise ValueError(f"El archivo {ruta} no tiene filas para el mes {mes_esperado}.")
    return df


def leer_dataset_inicial(ruta: Path, meses: list[int]) -> dict[int, pd.DataFrame]:
    """Lee el dataset historico inicial (CSV, CSV.GZ o carpeta Parquet) filtrando `meses`."""
    ruta = Path(ruta)
    meses_set = sorted(set(int(m) for m in meses))

    if ruta.is_dir() or ruta.suffix == ".parquet":
        import pyarrow.dataset as ds
        dataset = ds.dataset(str(ruta), format="parquet", partitioning="hive")
        df = dataset.to_table(filter=ds.field(cfg.MES_COL).isin(meses_set)).to_pandas()
    else:
        try:
            import duckdb
            lista = ",".join(map(str, meses_set))
            sql = f"SELECT * FROM read_csv_auto('{ruta.as_posix()}') WHERE {cfg.MES_COL} IN ({lista})"
            df = duckdb.sql(sql).df()
        except Exception:
            partes = []
            for ch in pd.read_csv(ruta, chunksize=200_000, low_memory=False):
                sub = ch[ch[cfg.MES_COL].isin(meses_set)]
                if not sub.empty:
                    partes.append(sub)
            df = pd.concat(partes, ignore_index=True)

    df = _limpiar_tipos(df)
    if df.duplicated([cfg.MES_COL, cfg.ID_COL]).any():
        raise ValueError("El dataset tiene clientes duplicados dentro de un mes.")
    return {int(m): g.set_index(cfg.ID_COL) for m, g in df.groupby(cfg.MES_COL)}


# ------------------------------------------------------------------------------
# Almacenamiento de historia mensual en estado/historia/<yyyymm>.parquet
# ------------------------------------------------------------------------------
def ruta_historia(mes: int) -> Path:
    return cfg.ESTADO_DIR / "historia" / f"{int(mes)}.parquet"


def guardar_mes_historia(df_mes: pd.DataFrame, mes: int) -> Path:
    """Guarda un mes CRUDO (sin corregir) en estado/historia/<mes>.parquet."""
    dest = ruta_historia(mes)
    dest.parent.mkdir(parents=True, exist_ok=True)
    d = df_mes.reset_index() if cfg.ID_COL not in df_mes.columns else df_mes.copy()
    d[cfg.MES_COL] = int(mes)
    # Nunca guardamos clase_ternaria fija en historia cruda: se calcula dinamicamente sin leak
    if cfg.CLASE_COL in d.columns:
        d = d.drop(columns=[cfg.CLASE_COL])
    escribir_atomico(dest, lambda p: d.to_parquet(p, index=False))
    return dest


def meses_en_historia() -> list[int]:
    """Devuelve la lista ordenada de todos los meses ya guardados en estado/historia/."""
    carpeta = cfg.ESTADO_DIR / "historia"
    if not carpeta.exists():
        return []
    return sorted(int(p.stem) for p in carpeta.glob("*.parquet") if p.stem.isdigit())


def cargar_historia(meses: list[int]) -> dict[int, pd.DataFrame]:
    """Carga un dict {mes: DataFrame indexado por numero_de_cliente} desde estado/historia/."""
    fuente = {}
    for m in sorted(set(int(x) for x in meses)):
        p = ruta_historia(m)
        if p.exists():
            df = _limpiar_tipos(pd.read_parquet(p))
            if df[cfg.ID_COL].duplicated().any():
                raise ValueError(f"Historia {m} con clientes duplicados.")
            fuente[m] = df.set_index(cfg.ID_COL)
    return fuente


# ------------------------------------------------------------------------------
# Calculo causal de clase_ternaria (SOLO usando meses <= hasta_mes)
# ------------------------------------------------------------------------------
def calcular_clase_ternaria(fuente: dict[int, pd.DataFrame], hasta_mes: int) -> dict[int, pd.Series]:
    """Calcula CONTINUA / BAJA+1 / BAJA+2 para cada mes m en `fuente` usando
    UNICAMENTE presencia de clientes en meses <= hasta_mes.
    Regla estricta: si m+2 > hasta_mes (o falta m+1 o m+2), devuelve todo NaN (sin leak)."""
    presencia = {m: set(df.index) for m, df in fuente.items() if m <= hasta_mes}
    clases = {}
    for m, df in fuente.items():
        m1, m2 = mes_menos(m, -1), mes_menos(m, -2)
        if m2 > hasta_mes or m1 not in presencia or m2 not in presencia:
            clases[m] = pd.Series(np.nan, index=df.index, dtype=object)
            continue
        en1 = df.index.isin(presencia[m1])
        en2 = df.index.isin(presencia[m2])
        etiquetas = np.where(~en1, "BAJA+1", np.where(~en2, "BAJA+2", "CONTINUA"))
        clases[m] = pd.Series(etiquetas, index=df.index, dtype=object)
    return clases
