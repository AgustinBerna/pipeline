import hashlib,json
import numpy as np
import pandas as pd
import pytest
import config as cfg
import main
from src import modelos,features,operacion,alertas


def hashes(path):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in path.glob('*') if p.is_file()}


@pytest.mark.parametrize('wall,expected',[(2500.0,1500.0),(900.0,20.0)])
def test_reloj_incluye_reposo_y_no_retrocede(monkeypatch,wall,expected):
    monkeypatch.setattr(operacion.time,'monotonic',lambda:120.0)
    monkeypatch.setattr(operacion.time,'time',lambda:wall)
    assert operacion.tiempo_transcurrido(100.0,1000.0)==expected


def test_publicacion_usa_reloj_completo(base,monkeypatch):
    monkeypatch.setattr(operacion,'tiempo_transcurrido',lambda mono,epoch:1001.0)
    r=main.cmd_procesar(202001)
    assert r['tiempo_total_publicacion']['tiempo_s']>=1001
    assert not r['tiempo_total_publicacion']['dentro_del_limite']


def test_m4_fallido_conserva_su_esquema_y_avisa(base,monkeypatch):
    before={k:v for k,v in hashes(cfg.ESTADO_DIR/'modelos').items() if k.startswith('et_drift_pruned')}
    original_fit=modelos.entrenar_lgb
    original_predict=modelos.ModeloLGB.predecir
    matrices=[]
    def fail_m4(*args,**kwargs):
        name=kwargs.get('nombre',args[0] if args else None)
        if name=='et_drift_pruned':raise ValueError('fallo M4 controlado')
        return original_fit(*args,**kwargs)
    def capture(self,x):
        if self.nombre=='et_drift_pruned':matrices.append(list(x.columns))
        return original_predict(self,x)
    monkeypatch.setattr(modelos,'entrenar_lgb',fail_m4)
    monkeypatch.setattr(modelos.ModeloLGB,'predecir',capture)
    monkeypatch.setattr(features,'detectar_vars_drift_m2',lambda *a,**k:[('mcuentas_saldo',0.7)])
    r=main.cmd_procesar(202001)
    assert r['modelo_oficial'].startswith('M5_')
    assert r['m4_train_hasta']==201910
    assert r['drifted_vars_m2_usadas']==[]
    assert matrices and all('mcuentas_saldo' in cols for cols in matrices)
    assert before=={k:v for k,v in hashes(cfg.ESTADO_DIR/'modelos').items() if k.startswith('et_drift_pruned')}
    a=next(a for a in alertas.preparar_alertas([r],[]) if a['id']=='m4_error')
    assert 'último M4 válido' in a['automatico']
    assert not any('omitido' in text or 'M3 solo' in text for text in r['recuperaciones'])


@pytest.mark.parametrize('failure',['nan','exception'])
def test_validacion_m4_no_descarta_m3_valido(base,monkeypatch,failure):
    original=modelos.entrenar_lgb
    def fit(*args,**kwargs):
        mod=original(*args,**kwargs)
        if mod.nombre=='et_drift_pruned':
            def predict(x):
                if failure=='exception':raise ValueError('validación M4 falló')
                return np.full(len(x),np.nan)
            mod.predecir=predict
        return mod
    monkeypatch.setattr(modelos,'entrenar_lgb',fit)
    r=main.cmd_procesar(202001)
    assert r['train_hasta']==201911 and r['decision']=='recalibrar'
    assert r['m4_train_hasta']==201910
    assert any(x.startswith('M4:') for x in r['recuperaciones'])
    assert not any(x.startswith('M3:') for x in r['recuperaciones'])
    assert modelos.cargar_modelo('stack_v2',cfg.ESTADO_DIR/'modelos').train_hasta==201911
    assert modelos.cargar_modelo('et_drift_pruned',cfg.ESTADO_DIR/'modelos').train_hasta==201910


def test_error_al_guardar_modelos_revierte_toda_la_actualizacion(base,monkeypatch):
    before=hashes(cfg.ESTADO_DIR/'modelos')
    original=modelos.guardar_modelo
    def save(mod,path):
        if mod.nombre=='et_drift_pruned':raise ValueError('falló guardar M4')
        return original(mod,path)
    monkeypatch.setattr(modelos,'guardar_modelo',save)
    with pytest.raises(ValueError,match='guardar M4'):main.cmd_procesar(202001)
    assert hashes(cfg.ESTADO_DIR/'modelos')==before
    assert not (cfg.OUTPUT_DIR/'churn_202001.csv').exists()
    assert not (cfg.ESTADO_DIR/'procesados.json').exists()


def test_m4_sin_respaldo_publica_m3_y_comparador(base,monkeypatch):
    for archivo in (cfg.ESTADO_DIR/'modelos').glob('et_drift_pruned*'):
        archivo.unlink()
    original=modelos.entrenar_lgb
    def fit(*args,**kwargs):
        if kwargs.get('nombre')=='et_drift_pruned':
            raise ValueError('M4 no disponible')
        return original(*args,**kwargs)
    monkeypatch.setattr(modelos,'entrenar_lgb',fit)
    r=main.cmd_procesar(202001)
    assert r['modelo_oficial']=='stack_v2' and r['m4_train_hasta'] is None
    salida=pd.read_csv(cfg.OUTPUT_DIR/'churn_202001.csv')
    assert 'prob_congelado_2019' in salida
    assert 'prob_et_drift_pruned' not in salida
    a=next(a for a in alertas.preparar_alertas([r],[]) if a['id']=='m4_error')
    assert 'M3 solo' in a['automatico']


def test_worker_no_declara_cumplimiento_si_hubo_reposo(base,monkeypatch):
    import scripts.interfaz_worker as worker
    from src.interfaz import guardar
    import time
    carpeta=base/'.interfaz'/'reposo'
    guardar(carpeta/'trabajo.json',dict(id='reposo',mes=202001,
            inicio=time.time(),inicio_monotonic=time.monotonic()))
    monkeypatch.setattr(worker,'tiempo_transcurrido',lambda *args:1000.0)
    assert worker.ejecutar(base,carpeta)==0
    resultado=json.loads((carpeta/'resultado.json').read_text())
    assert resultado['tiempo_total_s']==1000.0
    assert not resultado['dentro_del_limite']
