"""Copia un checkpoint completo de junio a un entorno independiente para clase."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.interfaz import bloqueo, guardar, leer, ocupado

MESES_PREVIOS = list(range(202001, 202007))
FOTOS = list(range(201901, 201913)) + MESES_PREVIOS


def validar_checkpoint(root):
    estado = root / 'estado'
    if leer(estado / 'procesados.json', []) != MESES_PREVIOS:
        raise ValueError('Se necesita un checkpoint con enero–junio de 2020 confirmados, sin meses posteriores.')
    bundle = leer(estado / 'bundle.json', {})
    if bundle.get('version_estado') != 2 or bundle.get('demo') or bundle.get('validacion_muestra'):
        raise ValueError('El checkpoint debe ser productivo, completo y de versión 2; no una demo o muestra.')
    fotos = sorted(int(p.stem) for p in (estado / 'historia').glob('*.parquet') if p.stem.isdigit())
    if fotos != FOTOS:
        raise ValueError('La historia debe contener exactamente 201901–202006.')
    historial = leer(estado / 'historial.json', [])
    if [int(h['mes']) for h in historial] != MESES_PREVIOS:
        raise ValueError('El historial no coincide con los meses confirmados.')
    modelos = {
        'modelos': ('stack_v2', 'et_drift_pruned'),
        'nivel1_modelos': ('n1_largo', 'n1_corto'),
        'congelado': ('stack_v2', 'n1_largo', 'n1_corto'),
    }
    for carpeta, nombres in modelos.items():
        limite = 201910 if carpeta == 'congelado' else 202004
        for nombre in nombres:
            meta = leer(estado / carpeta / f'{nombre}.json', {})
            if not meta or meta.get('train_hasta', limite + 1) > limite or not meta.get('n_boosters'):
                raise ValueError(f'Modelo ausente o posterior al corte permitido: {carpeta}/{nombre}.')
            for i in range(meta['n_boosters']):
                if not (estado / carpeta / f'{nombre}_{i}.txt').is_file():
                    raise ValueError(f'Falta el booster {carpeta}/{nombre}_{i}.txt.')
    for mes in MESES_PREVIOS:
        if not (root / 'output' / f'churn_{mes}.csv').is_file():
            raise ValueError(f'Falta la campaña confirmada {mes}.')
    if any(p.stem.isdigit() and int(p.stem) > 202006 for p in (root / 'input').glob('*.csv')):
        raise ValueError('El checkpoint tiene CSV posteriores a junio; usar una copia anterior a la recepción de julio.')


def preparar(checkpoint, destino):
    checkpoint, destino = Path(checkpoint).resolve(), Path(destino).resolve()
    if destino.exists():
        raise ValueError(f'El destino ya existe: {destino}. No se reinicia ni sobrescribe un entorno.')
    if destino.is_relative_to(checkpoint) or checkpoint.is_relative_to(destino):
        raise ValueError('El destino debe estar separado del checkpoint de origen.')
    if not (checkpoint / 'estado/bundle.json').is_file():
        raise ValueError('No existe un checkpoint inicializado en el origen.')
    destino.parent.mkdir(parents=True, exist_ok=True)
    with bloqueo(checkpoint / '.pipeline.lock'):
        lock_web = checkpoint / '.interfaz/ejecucion.lock'
        if lock_web.exists() and ocupado(lock_web):
            raise ValueError('El checkpoint tiene una ejecución web activa. Esperar a que termine.')
        if (checkpoint / '.pipeline-transaccion').exists():
            raise ValueError('El checkpoint tiene una transacción pendiente; recuperar el origen antes de copiarlo.')
        validar_checkpoint(checkpoint)
        with tempfile.TemporaryDirectory(prefix='.preparar-clase-', dir=destino.parent) as temporal:
            copia = Path(temporal) / 'entorno'
            copia.mkdir()
            for carpeta in ('estado', 'input', 'output'):
                # Copias independientes: las modificaciones manuales tampoco
                # deben poder alterar el checkpoint mediante hardlinks.
                shutil.copytree(checkpoint / carpeta, copia / carpeta)
            validar_checkpoint(copia)
            guardar(copia / 'entorno.json', {
                'tipo': 'clase', 'nombre': 'Clase · julio–septiembre',
                'checkpoint_hasta': 202006, 'origen': str(checkpoint),
                'preparado_utc': datetime.now(timezone.utc).isoformat(),
            })
            if destino.exists():
                raise ValueError('El destino fue creado durante la copia; no se sobrescribe.')
            os.rename(copia, destino)
    return destino


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--destino', type=Path, default=Path('entorno_clase'))
    args = parser.parse_args()
    try:
        destino = preparar(args.checkpoint, args.destino)
    except (OSError, ValueError) as error:
        parser.exit(1, f'No se pudo preparar la clase: {error}\n')
    print(f'Entorno de clase preparado en {destino}. Último mes: 202006; próximo CSV: 202007.csv.')
