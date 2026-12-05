"""Contrato de campaña y resúmenes de negocio sin exponer la cartera en el HTML."""
import numpy as np
import pandas as pd
import config as cfg


def validar_salida(df, ids_esperados, n_envios):
    requeridas = {cfg.ID_COL, 'probabilidad', 'enviar'}
    if not requeridas <= set(df):
        raise ValueError(f'Salida sin columnas obligatorias: {requeridas - set(df)}')
    ids = df[cfg.ID_COL]
    if ids.isna().any() or ids.duplicated().any() or len(ids) != len(ids_esperados) or set(ids) != set(ids_esperados):
        raise ValueError('La salida debe contener exactamente una fila por cliente de entrada.')
    for col in ['probabilidad', *[c for c in df if c.startswith('prob_')]]:
        valores = pd.to_numeric(df[col], errors='coerce').to_numpy()
        if not (np.isfinite(valores) & (valores >= 0) & (valores <= 1)).all():
            raise ValueError(f'Scores inválidos en {col}.')
    if not df.enviar.isin([0, 1]).all() or int(df.enviar.sum()) != n_envios:
        raise ValueError('enviar debe ser 0/1 y respetar exactamente el cupo.')
    # Orden estable por ID en empates: el contrato debe reproducirse al leer el CSV.
    top = df.sort_values(['probabilidad', cfg.ID_COL], ascending=[False, True]).head(n_envios)
    if set(top[cfg.ID_COL]) != set(df.loc[df.enviar.eq(1), cfg.ID_COL]):
        raise ValueError('Los contactos no coinciden con el ranking de scores.')


def resumir(df):
    segmentos = []
    for nombre, g in df.groupby('segmento_riesgo', sort=False):
        segmentos.append(dict(segmento=nombre, clientes=len(g), contactos=int(g.enviar.sum())))
    contactados = df.loc[df.enviar.eq(1)]
    hist, bordes = np.histogram(df.probabilidad, bins=np.linspace(0, 1, 11))
    return dict(segmentos=segmentos, tendencias=contactados.tendencia_riesgo.value_counts().to_dict(),
                distribucion_score=[dict(desde=float(bordes[i]), hasta=float(bordes[i+1]), clientes=int(n)) for i,n in enumerate(hist)],
                saldo_contactos=float(contactados.saldo_cuentas.sum(min_count=1)),
                contactos_sin_saldo=int(contactados.saldo_cuentas.isna().sum()))


def leer_salida(path):
    """Parsea scores con float de Python para conservar el ranking en empates."""
    columnas = pd.read_csv(path, nrows=0).columns
    converters = {c: float for c in columnas if c == 'probabilidad' or c.startswith('prob_')}
    return pd.read_csv(path, converters=converters, low_memory=False)
