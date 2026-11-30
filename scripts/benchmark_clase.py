"""Mide los siguientes meses en una copia del checkpoint, sin tocar su origen.

Uso: PROD_HILOS=4 .venv/bin/python scripts/benchmark_clase.py \
  --dataset datos/competencia_02_crudo.csv.gz --origen benchmark_completo \
  --destino benchmark_completo_clase --hasta 202009
"""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.benchmark_completo import guardar, hash_carpeta
from src import datos
import config as cfg


def ejecutar(dataset, origen, destino, hasta):
    import pandas as pd
    dataset, origen, destino = (Path(p).resolve() for p in (dataset, origen, destino))
    if not (origen / 'estado/bundle.json').is_file():
        raise ValueError('El origen debe conservar un estado inicializado.')
    if destino.exists() or origen in destino.parents:
        raise ValueError('Elegir un destino nuevo fuera del origen.')
    inicio = time.monotonic()
    # Copiar una foto consistente. El checkpoint de clase se conserva separado.
    with (origen / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (origen / '.pipeline-transaccion').exists():
            raise ValueError('El origen tiene una transacción pendiente; recuperarla antes de copiar.')
        procesados = json.loads((origen / 'estado/procesados.json').read_text())
        desde = datos.mes_menos(max(procesados), -1)
        if hasta < desde:
            raise ValueError(f'El próximo mes del checkpoint es {desde}.')
        antes = hash_carpeta(origen / 'estado')
        salidas_antes = hash_carpeta(origen / 'output')
        destino.mkdir(parents=True)
        shutil.copytree(origen / 'estado', destino / 'estado')
        shutil.copytree(origen / 'output', destino / 'output')
    fuente = destino / 'archivos_profesor'
    fuente.mkdir()
    conteos = {}
    for chunk in pd.read_csv(dataset, chunksize=100_000, low_memory=False):
        chunk = chunk.loc[chunk[cfg.MES_COL].between(desde, hasta)]
        if chunk.empty:
            continue
        chunk = datos._limpiar_tipos(chunk.drop(columns=[cfg.CLASE_COL], errors='ignore'))
        for mes, df in chunk.groupby(cfg.MES_COL):
            mes = int(mes)
            anterior = conteos.get(mes, 0)
            df.to_csv(fuente / f'{mes}.csv', index=False, mode='a' if anterior else 'w', header=not anterior)
            conteos[mes] = anterior + len(df)
    meses = datos.rango_meses(desde, hasta)
    if set(conteos) != set(meses):
        raise ValueError('Faltan meses en el dataset de prueba.')
    preparacion_s = round(time.monotonic() - inicio, 3)
    guardar(destino / 'preparacion.json', dict(segundos=preparacion_s, filas=conteos,
            checkpoint_hasta=max(procesados), universo='Todos los clientes; sin muestreo de IDs.'))
    congelado = hash_carpeta(destino / 'estado/congelado')
    for mes in meses:
        print(f'[Mes {mes}] Recepción completa con recalibración.', flush=True)
        subprocess.run([sys.executable, '-u', str(REPO / 'scripts/benchmark_completo.py'),
                        '--destino', str(destino), '--worker', 'mes', '--mes', str(mes)],
                       cwd=REPO, check=True)
        assert congelado == hash_carpeta(destino / 'estado/congelado'), 'Cambió el congelado.'
        medicion_path = destino / 'mediciones' / f'{mes}.json'
        medicion = json.loads(medicion_path.read_text())
        medicion['meses_train_auxiliares'] = {
            nombre: json.loads((destino / 'estado/nivel1_modelos' / f'{nombre}.json').read_text())['meses_train']
            for nombre in ('n1_largo', 'n1_corto')
        }
        guardar(medicion_path, medicion)
        mediciones = [json.loads(p.read_text()) for p in sorted((destino / 'mediciones').glob('*.json'))]
        resumen = dict(checkpoint_hasta=max(procesados), preparacion_s=preparacion_s,
            meses=mediciones, maximo_mes_s=max(m['tiempo_llamada_completa_s'] for m in mediciones),
            todos_dentro_15_min=all(m['tiempo_llamada_completa_s'] <= cfg.LIMITE_TIEMPO_SEG for m in mediciones),
            todos_recalibrados_sin_respaldo=all(m['decision']=='recalibrar' and not m['recuperaciones'] for m in mediciones),
            congelado_intacto=True, ultimo_mes_completado=mes, ultimo_mes_objetivo=hasta,
            segundos_totales_incluye_preparacion=round(time.monotonic()-inicio, 3))
        guardar(destino / 'benchmark.json', resumen)
        print(f'[Resumen] {mes}: {mediciones[-1]["tiempo_llamada_completa_s"]:.1f} s.', flush=True)
    assert antes == hash_carpeta(origen / 'estado'), 'Cambió el estado de origen.'
    assert salidas_antes == hash_carpeta(origen / 'output'), 'Cambiaron las salidas de origen.'
    resumen['checkpoint_origen_intacto'] = True
    guardar(destino / 'benchmark.json', resumen)
    print(json.dumps(resumen, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--origen', type=Path, required=True)
    p.add_argument('--destino', type=Path, required=True)
    p.add_argument('--hasta', type=int, default=202009)
    a = p.parse_args()
    ejecutar(a.dataset, a.origen, a.destino, a.hasta)
