"""Benchmark de cartera completa, desde recepción hasta CSV y reporte.

Inicializa una vez y procesa meses en orden, cada uno en un proceso nuevo.
No modifica parámetros de modelos. Los archivos exportados no contienen clase.
Uso: PROD_HILOS=4 .venv/bin/python scripts/benchmark_completo.py \
  --dataset datos/competencia_02_crudo.csv.gz --destino benchmark_completo
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def guardar(path, obj):
    from src.operacion import json_atomico
    json_atomico(path, obj)


def rutas(root):
    import config as cfg
    for clave, nombre in [('ESTADO_DIR', 'estado'), ('INPUT_DIR', 'input'), ('OUTPUT_DIR', 'output')]:
        setattr(cfg, clave, root / nombre)
        (root / nombre).mkdir(parents=True, exist_ok=True)


def hash_carpeta(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob('*') if p.is_file()}


def preparar(dataset, root, hasta):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import config as cfg
    from src import datos
    inicio = time.monotonic()
    raw, fuente = root / 'raw_2019', root / 'archivos_profesor'
    raw.mkdir(); fuente.mkdir()
    writers, conteos = {}, {}
    try:
        for n, chunk in enumerate(pd.read_csv(dataset, chunksize=100_000, low_memory=False), 1):
            chunk = chunk.loc[chunk[cfg.MES_COL].between(201901, hasta)].drop(columns=[cfg.CLASE_COL], errors='ignore')
            if not chunk.empty:
                chunk = datos._limpiar_tipos(chunk)
                for mes, df in chunk.groupby(cfg.MES_COL):
                    mes = int(mes)
                    anterior = conteos.get(mes, 0)
                    if mes <= 201912:
                        tabla = pa.Table.from_pandas(df, preserve_index=False)
                        if mes not in writers:
                            writers[mes] = pq.ParquetWriter(raw / f'{mes}.parquet', tabla.schema)
                        writers[mes].write_table(tabla)
                    else:
                        df.to_csv(fuente / f'{mes}.csv', index=False, mode='a' if anterior else 'w', header=not anterior)
                    conteos[mes] = anterior + len(df)
            if n % 10 == 0:
                print(f'[Preparación] {n * 100_000:,} filas revisadas.', flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    esperado = set(datos.rango_meses(201901, hasta))
    if set(conteos) != esperado:
        raise ValueError(f'Meses faltantes: {sorted(esperado - set(conteos))}')
    resultado = dict(segundos=round(time.monotonic() - inicio, 3), filas=conteos,
                     universo='Todos los clientes de cada mes; sin muestreo de IDs.',
                     origen_sha256=hashlib.file_digest(open(dataset, 'rb'), 'sha256').hexdigest())
    guardar(root / 'preparacion.json', resultado)
    return resultado


def worker(root, fase, mes=None):
    import config as cfg
    import main
    rutas(root)
    if fase == 'inicializar':
        inicio = time.monotonic()
        main.cmd_entrenar_base(str(root / 'raw_2019'))
        resumen = dict(segundos=round(time.monotonic() - inicio, 3), hilos=cfg.NUM_HILOS,
                       alcance='Inicialización única; fuera del límite mensual.')
        guardar(root / 'inicializacion.json', resumen)
    else:
        inicio = time.monotonic()
        registro = main.cmd_recibir(str(root / 'archivos_profesor' / f'{mes}.csv'), mes, modo='recalibrar')
        total = round(time.monotonic() - inicio, 3)
        if registro is None:
            raise RuntimeError('El mes ya estaba procesado; no registrar un tiempo nuevo.')
        resumen = dict(mes=mes, n_clientes=registro['n_clientes'], n_envios=registro['n_envios'],
                       decision=registro['decision'], recuperaciones=registro['recuperaciones'],
                       tiempo=registro['tiempo_total_publicacion'], tiempo_llamada_completa_s=total,
                       salida_validada=registro['salida_validada'], train_hasta=registro['train_hasta'],
                       nivel1_train_hasta=registro['nivel1_train_hasta'], meses_train=registro['meses_train'],
                       n_rotas=registro['calidad']['n_rotas'],
                       excluido_de_train=registro['calidad']['excluir_de_train'])
        guardar(root / 'mediciones' / f'{mes}.json', resumen)
    print(json.dumps(resumen, ensure_ascii=False), flush=True)


def ejecutar(dataset, root, hasta):
    from src import datos
    import config as cfg
    if root.exists():
        raise ValueError('El destino debe ser nuevo para preservar las corridas anteriores.')
    if hasta < 202001:
        raise ValueError('El último mes debe ser enero de 2020 o posterior.')
    root.mkdir(parents=True)
    inicio = time.monotonic()
    guardar(root / 'entorno.json', dict(python=sys.version, plataforma=platform.platform(),
            hilos=cfg.NUM_HILOS, inicio_local=time.strftime('%Y-%m-%d %H:%M:%S'),
            fuentes={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [REPO/'main.py', REPO/'config.py', *sorted((REPO/'src').glob('*.py')), REPO/'src/reporte.html']}))
    prep = preparar(dataset, root, hasta)
    comando = [sys.executable, '-u', str(Path(__file__).resolve()), '--destino', str(root)]
    print('[Inicialización] Entrenando la base completa de 2019.', flush=True)
    subprocess.run([*comando, '--worker', 'inicializar'], check=True, cwd=REPO)
    congelado = hash_carpeta(root / 'estado/congelado')
    for mes in datos.rango_meses(202001, hasta):
        print(f'[Mes {mes}] Iniciando recepción en un proceso nuevo.', flush=True)
        subprocess.run([*comando, '--worker', 'mes', '--mes', str(mes)], check=True, cwd=REPO)
        assert congelado == hash_carpeta(root / 'estado/congelado'), 'Se modificó el comparador congelado.'
        mediciones = [json.loads(p.read_text()) for p in sorted((root/'mediciones').glob('*.json'))]
        resumen = dict(universo=prep['universo'], preparacion_s=prep['segundos'],
                       inicializacion_s=json.loads((root/'inicializacion.json').read_text())['segundos'],
                       meses=mediciones, maximo_mes_s=max(x['tiempo_llamada_completa_s'] for x in mediciones),
                       todos_dentro_15_min=all(x['tiempo_llamada_completa_s'] <= cfg.LIMITE_TIEMPO_SEG for x in mediciones),
                       todos_recalibrados_sin_respaldo=all(x['decision']=='recalibrar' and not x['recuperaciones'] for x in mediciones),
                       segundos_totales_incluye_preparacion=round(time.monotonic()-inicio,3),
                       congelado_intacto=True, ultimo_mes_completado=mes, ultimo_mes_objetivo=hasta)
        guardar(root/'benchmark.json',resumen)
        print(f'[Resumen] {mes}: {mediciones[-1]["tiempo_llamada_completa_s"]:.1f} s. Máximo: {resumen["maximo_mes_s"]:.1f} s.', flush=True)
    print(json.dumps(resumen, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--destino', type=Path, required=True)
    parser.add_argument('--hasta', type=int, default=202006)
    parser.add_argument('--worker', choices=['inicializar','mes'], help=argparse.SUPPRESS)
    parser.add_argument('--mes', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.destino.resolve(), args.worker, args.mes)
    else:
        if not args.dataset:
            parser.error('--dataset es obligatorio')
        ejecutar(args.dataset.resolve(), args.destino.resolve(), args.hasta)
