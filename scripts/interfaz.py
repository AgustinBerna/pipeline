"""Pantalla local para recibir un CSV y seguir el pipeline en vivo."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.interfaz import servir

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--entorno', type=Path, required=True, help='Carpeta con estado/, input/ y output/.')
    p.add_argument('--puerto', type=int, default=8767)
    p.add_argument('--abrir', action='store_true', help='Abrir la pantalla en el navegador predeterminado.')
    a = p.parse_args()
    try:
        servir(a.entorno, a.puerto, abrir=a.abrir)
    except (OSError, ValueError) as error:
        p.exit(1, f'No se pudo abrir la pantalla: {error}\nSi el puerto está ocupado, probá --puerto {a.puerto + 1}.\n')
