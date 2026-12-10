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


def test_ffill_solo_estado_recupera_niveles_y_deja_variaciones_en_nan(base,monkeypatch):
    from src import calidad, features
    monkeypatch.setattr(cfg, 'FFILL_SOLO_ESTADO_MIN_ROTAS', 2)
    monkeypatch.setattr(cfg, 'MAX_ROTAS_PARA_TRAIN', 1)
    ruta = cfg.INPUT_DIR / '202001.csv'
    df = pd.read_csv(ruta)
    df['mcuentas_saldo'] = 0.0
    df['ctrx_quarter'] = 0.0
    df.to_csv(ruta, index=False)
    r = main.cmd_procesar(202001)
    assert r['calidad']['ffill_solo_estado'] is True
    assert r['calidad']['n_ffill_estado'] >= 2
    assert r['calidad']['excluir_de_train'] is True
    # Verificar invariante de solo-estado en features.construir_features_mes
    fuente = datos.cargar_historia([201911, 201912, 202001])
    spec = features.definir_spec(list(fuente[201912].columns))
    fuente_c = {m: dfm.copy() for m, dfm in fuente.items()}
    fuente_c[202001]['mcuentas_saldo'] = float('nan')
    fuente_c[202001]['ctrx_quarter'] = float('nan')
    df_est, cols_ff = calidad.aplicar_ffill_solo_estado(fuente_c[202001], fuente_c[201912], ['mcuentas_saldo', 'ctrx_quarter'])
    X_nan = features.construir_features_mes(fuente_c, spec, 202001)
    X_ff = features.construir_features_mes(fuente_c, spec, 202001, df_estado=df_est, cols_ffill=cols_ff)
    assert list(X_ff.columns) == list(X_nan.columns)
    assert X_ff['mcuentas_saldo'].notna().sum() > 0
    assert X_ff['pct_mcuentas_saldo'].notna().sum() > 0
    for col_var in ('mcuentas_saldo_delta1', 'mcuentas_saldo_delta2', 'mcuentas_saldo_ratiolag1', 'pctdelta1_mcuentas_saldo', 'ctrx_quarter_delta1'):
        assert X_ff[col_var].isna().all(), f'{col_var} debería quedar en NaN'
    assert X_ff['mpayroll_delta1'].notna().sum() > 0


def test_shap_aditivo_ensemble_m5_y_marketing(base):
    import numpy as np
    from src import features, marketing
    assert modelos._origen_directo('dpct_mcuentas_saldo_slope4', {'mcuentas_saldo'}) == 'mcuentas_saldo'
    assert modelos._origen_directo('dpct_ctrx_quarter', {'ctrx_quarter'}) == 'ctrx_quarter'

    main.cmd_procesar(202001)
    m3 = modelos.cargar_modelo('stack_v2', cfg.ESTADO_DIR / 'modelos')
    m4 = modelos.cargar_modelo('et_drift_pruned', cfg.ESTADO_DIR / 'modelos')
    fuente = datos.cargar_historia([201910, 201911, 201912, 202001])
    bundle = json.loads((cfg.ESTADO_DIR / 'bundle.json').read_text())
    spec = bundle['spec']
    X_fe = features.construir_features_mes(fuente, spec, 202001)
    X_stk = stacking.construir_features_stack(202001, X_fe.index)
    X_m3 = pd.concat([X_fe, X_stk], axis=1).head(25)
    X_m4 = features.preparar_matriz_m2(X_fe, fuente, 202001, m4.drifted_vars, set(spec['base'])).head(25)

    # Aditividad exacta en espacio de probabilidad calibrada: sum_j phi_prob_j == p_cal - p0_cal
    for mod, Xm in ((m3, X_m3), (m4, X_m4)):
        phi = mod.shap_prob_por_columna(Xm)
        Xa = modelos.alinear_columnas(Xm, mod.cols)
        esperado = np.zeros(len(Xm), dtype=np.float64)
        for b in mod.boosters:
            c = np.asarray(b.predict(Xa, pred_contrib=True, num_threads=cfg.NUM_HILOS), dtype=np.float64)
            p_raw = 1.0 / (1.0 + np.exp(-np.clip(c.sum(axis=1), -30.0, 30.0)))
            p0_raw = 1.0 / (1.0 + np.exp(-np.clip(c[:, -1], -30.0, 30.0)))
            esperado += modelos.corregir_probabilidad(p_raw, mod.frac_continua) - modelos.corregir_probabilidad(p0_raw, mod.frac_continua)
        esperado /= len(mod.boosters)
        assert np.allclose(phi.sum(axis=1), esperado, atol=1e-6)

    mot = m3.motivos_contacto(X_m3, spec['base'], m4=m4, X_m4=X_m4, peso_m4=0.40)
    assert mot['motivo_riesgo_1'].notna().any()
    assert (mot['aporte_riesgo_1'].dropna() > 0).all()

    mkt = json.loads((cfg.ESTADO_DIR / 'marketing' / '202001.json').read_text(encoding='utf-8'))
    assert mkt['version'] == marketing.VERSION_ANALISIS
    assert mkt['modelo_explicado'] == 'M5 (60% M3 + 40% M4)'
    assert mkt['clusters'] and mkt['clientes']


def test_corte_mensual_usa_calibracion_2019_sin_leak():
    from src import monitoreo
    cal19 = [
        {'mes': 201908, 'realizado': {'oficial': {'frac_opt': 0.030}}},
        {'mes': 201910, 'realizado': {'oficial': {'frac_opt': 0.031}}},
        {'mes': 201911, 'realizado': {'oficial': {'frac_opt': 0.053}}},
        {'mes': 201912, 'realizado': {'oficial': {'frac_opt': 0.030}}},
    ]
    hist = [
        {'mes': 202001, 'realizado': {'oficial': {'frac_opt': 0.020}}},
        {'mes': 202002, 'realizado': {'oficial': {'frac_opt': 0.014}}},
    ]
    # En 202001: solo maduros <= 201911 (201912 NO entra!)
    f1, c1 = monitoreo.elegir_corte_mensual(hist, 0.0328, mes_actual=202001, cortes_calibracion=cal19)
    assert list(c1) == ['201908', '201910', '201911']
    assert abs(f1 - 0.031) < 1e-9
    # En 202002: ahora sí entra 201912, pero NO 202001
    f2, c2 = monitoreo.elegir_corte_mensual(hist, 0.0328, mes_actual=202002, cortes_calibracion=cal19)
    assert list(c2) == ['201908', '201910', '201911', '201912']
    assert abs(f2 - 0.0305) < 1e-9
    # En 202003: entra 202001, pero NO 202002
    f3, c3 = monitoreo.elegir_corte_mensual(hist, 0.0328, mes_actual=202003, cortes_calibracion=cal19)
    assert list(c3) == ['201908', '201910', '201911', '201912', '202001']
    assert abs(f3 - 0.030) < 1e-9


