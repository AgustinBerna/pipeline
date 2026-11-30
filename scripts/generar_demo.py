"""Genera una demostración operativa SINTÉTICA con métricas y alertas reales del código."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from conftest import configurar,crear_fotos
import config as cfg
import main
from src import modelos


def ejecutar():
    root=Path(__file__).resolve().parents[1]/'demo'
    if root.exists():raise ValueError('La demo ya existe; elegir otra carpeta o conservarla antes de regenerar.')
    with pytest.MonkeyPatch.context() as patch:
        configurar(patch,root)
        raw=crear_fotos(root)
        main.cmd_entrenar_base(str(raw))
        bundle=main._cargar_bundle();bundle['demo']=True
        main._escribir_json(cfg.ESTADO_DIR/'bundle.json',bundle)
        for mes in [202001,202002,202003,202004]:main.cmd_procesar(mes)
        original=modelos.entrenar_lgb
        def fallo_demo(*args,**kwargs):raise TimeoutError('Ejemplo sintético de presupuesto agotado')
        patch.setattr(modelos,'entrenar_lgb',fallo_demo)
        main.cmd_procesar(202005)
        patch.setattr(modelos,'entrenar_lgb',original)
        main.cmd_procesar(202006)
    print(root/'output'/'reporte_produccion.html')

if __name__=='__main__':ejecutar()
