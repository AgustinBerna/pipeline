"""Prueba un CSV mensual en una copia nueva de un entorno inicializado.

Mide cmd_recibir de principio a fin y preserva la corrida de origen.
No inicializa modelos, no cambia parámetros y no filtra clientes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import main
from src import operacion


def huellas(carpeta):
    return {str(p.relative_to(carpeta)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in carpeta.rglob('*') if p.is_file()}


def probar(origen, destino, archivo, mes):
    origen, destino, archivo = (Path(x).resolve() for x in (origen, destino, archivo))
    if not (origen/'estado/bundle.json').is_file():
        raise ValueError('El entorno de origen no está inicializado.')
    if not archivo.is_file():
        raise ValueError('No se encuentra el CSV de prueba.')
    if destino.exists():
        raise ValueError('Elegir un destino nuevo para conservar las corridas anteriores.')
    if origen==destino or origen in destino.parents:
        raise ValueError('El destino no puede estar dentro del entorno de origen.')
    procesados=json.loads((origen/'estado/procesados.json').read_text())
    operacion.validar_secuencia(int(mes),set(procesados))
    antes=huellas(origen/'estado')
    preparacion=time.monotonic()
    destino.mkdir(parents=True)
    shutil.copytree(origen/'estado',destino/'estado')
    shutil.copytree(origen/'output',destino/'output')
    (destino/'input').mkdir()
    copia_s=time.monotonic()-preparacion
    for key,nombre in [('ESTADO_DIR','estado'),('OUTPUT_DIR','output'),('INPUT_DIR','input')]:
        setattr(cfg,key,destino/nombre)
    congelado_antes=huellas(cfg.ESTADO_DIR/'congelado')
    reloj=time.monotonic()
    r=main.cmd_recibir(str(archivo),int(mes),modo='recalibrar')
    reloj_s=time.monotonic()-reloj
    assert r is not None and r['salida_validada'], 'No se confirmó una campaña validada.'
    assert antes==huellas(origen/'estado'), 'Cambió el estado de origen.'
    assert congelado_antes==huellas(cfg.ESTADO_DIR/'congelado'), 'Cambió el comparador congelado.'
    recibo=json.loads((cfg.OUTPUT_DIR/'tiempos.json').read_text())[str(mes)]
    bundle=json.loads((cfg.ESTADO_DIR/'bundle.json').read_text())
    resultado=dict(mes=int(mes),entorno_origen=str(origen),entorno_resultado=str(destino),
                   n_clientes=r['n_clientes'],n_envios=r['n_envios'],hilos=cfg.NUM_HILOS,
                   demo=bundle.get('demo',False),muestra=bundle.get('validacion_muestra'),
                   decision=r['decision'],recuperaciones=r['recuperaciones'],
                   train_hasta=r['train_hasta'],meses_train=r['meses_train'],
                   nivel1_train_hasta=r['nivel1_train_hasta'],
                   tiempo_recibo=recibo,tiempo_externo_cmd_recibir_s=round(reloj_s,3),
                   copia_entorno_previa_s=round(copia_s,3),
                   originales_intactos=True,congelado_intacto=True,
                   salida_validada=True,
                   alcance='Prueba de recepción con el universo del entorno original. La preparación del CSV y la copia del entorno se miden fuera del proceso mensual.')
    operacion.json_atomico(destino/'prueba_recepcion.json',resultado)
    print(json.dumps(resultado,ensure_ascii=False,indent=2))
    return resultado


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--origen',required=True,type=Path)
    p.add_argument('--destino',required=True,type=Path)
    p.add_argument('--archivo',required=True,type=Path)
    p.add_argument('--mes',required=True,type=int)
    a=p.parse_args()
    probar(a.origen,a.destino,a.archivo,a.mes)
