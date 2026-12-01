"""Recibe el siguiente CSV usando un entorno ya inicializado.

Ejemplo: PROD_HILOS=4 .venv/bin/python scripts/operar_csv.py \
  --entorno benchmark_completo --mes 202007 --archivo /ruta/202007.csv
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import main


def recibir(entorno, mes, archivo=None, modo='recalibrar', inicio_recepcion=None):
    entorno = Path(entorno).expanduser().resolve()
    if not (entorno / 'estado/bundle.json').is_file():
        raise ValueError('El entorno debe estar inicializado y conservar su historia y modelos.')
    for clave, nombre in [('ESTADO_DIR', 'estado'), ('OUTPUT_DIR', 'output'), ('INPUT_DIR', 'input')]:
        setattr(cfg, clave, entorno / nombre)
    if archivo is None:
        return main.cmd_procesar(mes, modo=modo)
    return main.cmd_recibir(str(Path(archivo).expanduser().resolve()), mes, modo, inicio_recepcion=inicio_recepcion)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--entorno', type=Path, required=True)
    p.add_argument('--mes', type=int, required=True)
    p.add_argument('--archivo', type=Path, help='CSV nuevo. Omitir para procesar el archivo ya recibido en este entorno.')
    p.add_argument('--modo', choices=['auto', 'recalibrar', 'score'], default='recalibrar')
    a = p.parse_args()
    recibir(a.entorno, a.mes, a.archivo, a.modo)
