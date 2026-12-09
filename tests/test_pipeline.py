import hashlib
import json
import pandas as pd
import pytest
import config as cfg
import main
from src import datos, modelos, reporte, stacking


def huellas(path):
    return {str(p.relative_to(path)):hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob('*') if p.is_file()}


def test_secuencia_completa_mismo_cupo_y_congelado_inmutable(base):
    frozen=huellas(cfg.ESTADO_DIR/'congelado')
    for m in [202001,202002,202003]:main.cmd_procesar(m)
    assert frozen==huellas(cfg.ESTADO_DIR/'congelado')
    historial=json.loads((cfg.ESTADO_DIR/'historial.json').read_text())
    enero=historial[0]
    assert {'oficial','congelado_2019'} <= set(enero['realizado'])
    if getattr(cfg, 'USAR_MODELO_2', False):
        assert {'stack_v2','et_drift_pruned'} <= set(enero['realizado'])
        bundle=json.loads((cfg.ESTADO_DIR/'bundle.json').read_text())
        cal={int(c['mes']):c for c in bundle.get('cortes_calibracion',[])}
        for m_ref in (201910, 201911, 201912):
            assert m_ref in cal and {'oficial','stack_v2','et_drift_pruned'} <= set(cal[m_ref]['realizado'])
            assert cal[m_ref]['realizado']['oficial'].get('curva_roc')
    assert all(r['n_envios']==enero['n_envios'] for r in enero['realizado'].values())
    assert historial[-1]['train_hasta']==202001
    assert historial[-1]['congelado_train_hasta']==201910
    assert main.cmd_procesar(202001) is None
    with pytest.raises(ValueError):main.cmd_procesar(202001,forzar=True)
    tiempos=json.loads((cfg.OUTPUT_DIR/'tiempos.json').read_text())
    assert tiempos['202003']['tiempo_s']>=historial[-1]['tiempo_s']
    assert (cfg.OUTPUT_DIR/'reporte_produccion.html').exists()


def test_foto_incompleta_no_cierra_ni_entrena(base):
    antes=(cfg.ESTADO_DIR/'bundle.json').read_bytes()
    ruta=cfg.INPUT_DIR/'202001.csv';df=pd.read_csv(ruta);df.head(20).to_csv(ruta,index=False)
    with pytest.raises(ValueError,match='incompleta'):main.cmd_procesar(202001)
    assert (cfg.ESTADO_DIR/'bundle.json').read_bytes()==antes
    assert not datos.ruta_historia(202001).exists()
    assert not (cfg.OUTPUT_DIR/'churn_202001.csv').exists()
    assert not (cfg.ESTADO_DIR/'procesados.json').exists()


def test_fallo_reporte_revierte_y_permita_reintentar(base,monkeypatch):
    antes=huellas(cfg.ESTADO_DIR)
    original=reporte.generar_reportes
    with monkeypatch.context() as m:
        def fallar(*a,**k):raise RuntimeError('reporte de prueba falla')
        m.setattr(reporte,'generar_reportes',fallar)
        with pytest.raises(RuntimeError,match='reporte de prueba'):main.cmd_procesar(202001)
    despues=huellas(cfg.ESTADO_DIR)
    assert despues.pop("eventos.json")
    assert despues==antes
    assert not (cfg.OUTPUT_DIR/'churn_202001.csv').exists()
    assert main.cmd_procesar(202001)['salida_validada']


def test_fallo_m3_usa_respaldo(base,monkeypatch):
    antes=huellas(cfg.ESTADO_DIR/'modelos')
    def fallar(*a,**k):raise ValueError('fallo simulado del entrenamiento')
    monkeypatch.setattr(modelos,'entrenar_lgb',fallar)
    r=main.cmd_procesar(202001)
    assert r['decision']=='respaldo' and r['recuperaciones']
    assert huellas(cfg.ESTADO_DIR/'modelos')==antes
    assert r['train_hasta']==201910


def test_fallo_auxiliar_recupera_par_completo(base,monkeypatch):
    antes=huellas(cfg.ESTADO_DIR/'nivel1_modelos')
    def fallar(*a,**k):raise ValueError('fallo simulado auxiliar')
    monkeypatch.setattr(stacking,'_fit_predict_n1',fallar)
    r=main.cmd_procesar(202001)
    assert any('Nivel 1' in x for x in r['recuperaciones'])
    assert huellas(cfg.ESTADO_DIR/'nivel1_modelos')==antes
    assert r['nivel1_train_hasta']==201910


def test_presupuesto_agotado_recupera_sin_reentrenar(base,monkeypatch):
    monkeypatch.setattr(cfg,'CORTAR_ENTRENAMIENTO_POR_TIEMPO',True)
    monkeypatch.setattr(cfg,'LIMITE_TIEMPO_SEG',0)
    r=main.cmd_procesar(202001)
    assert r['decision']=='respaldo'
    assert len(r['recuperaciones'])==2
    assert not r['tiempo_total_publicacion']['dentro_del_limite']


def test_csv_invalido_revierte_estado(base,monkeypatch):
    antes=huellas(cfg.ESTADO_DIR/'modelos')
    from src import comercial
    def fallar(*a,**k):raise ValueError('salida inválida simulada')
    monkeypatch.setattr(comercial,'validar_salida',fallar)
    with pytest.raises(ValueError,match='salida inválida'):main.cmd_procesar(202001)
    assert antes==huellas(cfg.ESTADO_DIR/'modelos')
    assert not datos.ruta_historia(202001).exists()
    assert not (cfg.ESTADO_DIR/'procesados.json').exists()


def test_recibir_mide_desde_copia(base):
    origen=base/'original.csv'
    (cfg.INPUT_DIR/'202001.csv').rename(origen)
    r=main.cmd_recibir(str(origen),202001)
    assert r['tiempo_total_publicacion']['recepcion_registrada']
    assert r['tiempo_total_publicacion']['origen']=='inicio de copia'
