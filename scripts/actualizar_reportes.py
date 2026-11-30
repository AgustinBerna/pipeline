"""Regenera HTML/CSV desde el estado guardado, sin entrenar ni alterar historial.

Uso: .venv/bin/python scripts/actualizar_reportes.py demo validacion_local
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from src.reporte import generar_reportes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entornos', nargs='+', type=Path)
    args = parser.parse_args()
    for root in args.entornos:
        root = root.resolve()
        estado = root / 'estado'
        if not (estado / 'historial.json').is_file():
            parser.error(f'No hay historial en {estado}; no se inicializa ni simula una corrida.')
        def leer(nombre, default):
            p = estado / nombre
            return json.loads(p.read_text()) if p.exists() else default
        cfg.ESTADO_DIR, cfg.OUTPUT_DIR = estado, root / 'output'
        _, html = generar_reportes(leer('historial.json', []), leer('meses_rotos.json', []), leer('bundle.json', {}))
        print(html)


if __name__ == '__main__':
    main()
