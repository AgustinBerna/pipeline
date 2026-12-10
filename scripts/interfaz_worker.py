"""Worker aislado. El descriptor heredado mantiene la exclusión hasta terminar."""
import argparse
from pathlib import Path
import shutil
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.interfaz import evento, guardar, leer
from src.operacion import tiempo_transcurrido


def ejecutar(entorno, carpeta):
    job = leer(carpeta / 'trabajo.json')
    try:
        # La importación y el arranque forman parte del tiempo completo.
        from scripts.operar_csv import recibir
        from src import progreso
        archivo = carpeta / 'entrada.csv'
        with progreso.escuchar(lambda e: evento(carpeta, **e)):
            registro = recibir(entorno, job['mes'], archivo if archivo.exists() else None,
                               'recalibrar', inicio_recepcion=job['inicio'])
        if registro is None:
            raise ValueError('El mes ya estaba confirmado. No se volvió a procesar.')
        # Congelar los entregables de esta corrida para no mostrar otro mes después.
        salida = carpeta / 'salidas'
        salida.mkdir()
        for nombre in ['reporte_produccion.html', 'tiempos.js', f"churn_{job['mes']}.csv"]:
            shutil.copyfile(entorno / 'output' / nombre, salida / nombre)
        total = round(tiempo_transcurrido(job['inicio_monotonic'], job['inicio']), 3)
        guardar(carpeta / 'resultado.json', dict(estado='completo', tiempo_total_s=total,
                dentro_del_limite=total <= 900, tiempo_pipeline=registro['tiempo_total_publicacion'],
                n_clientes=registro['n_clientes'], n_envios=registro['n_envios'],
                decision=registro['decision'], recuperaciones=registro['recuperaciones'],
                train_hasta=registro['train_hasta'], nivel1_train_hasta=registro['nivel1_train_hasta'],
                salida_validada=registro['salida_validada'], n_rotas=registro['calidad']['n_rotas'],
                enlace=f"/resultados/{job['id']}/"))
        # Input conserva el original. Eliminar solo la copia temporal de recepción.
        archivo.unlink(missing_ok=True)
    except Exception as e:
        traceback.print_exc()
        confirmado = job['mes'] in leer(entorno / 'estado/procesados.json', [])
        guardar(carpeta / 'resultado.json', dict(estado='error', error=f'{type(e).__name__}: {e}',
                confirmado=confirmado, tiempo_total_s=round(tiempo_transcurrido(job['inicio_monotonic'], job['inicio']), 3)))
        return 1
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--entorno', type=Path, required=True)
    p.add_argument('--trabajo', type=Path, required=True)
    a = p.parse_args()
    sys.exit(ejecutar(a.entorno, a.trabajo))
