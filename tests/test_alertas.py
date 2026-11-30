import json
import re
import numpy as np
import pandas as pd
import config as cfg
from src.alertas import catalogo_alertas, preparar_alertas, TIPOS_CALIDAD
from src.monitoreo import construir_perfil_drift, calcular_drift
from src.reporte import generar_reportes


def test_timeout_entrenamiento_no_es_limite_total():
    h = dict(mes=202005, train_hasta=202002, recuperaciones=[
        'M3: se usó el último modelo válido. TimeoutError: Ejemplo sintético de presupuesto agotado'])
    a, = preparar_alertas([h], [], demo=True)
    assert a['id']=='m3_tiempo' and a['simulado']
    assert 'no implica' in a['que_paso'] and 'sí quedó generada' in a['impacto']
    assert '202002' in a['automatico']
    # Ni siquiera un TimeoutError genérico demuestra que se agotó este presupuesto.
    h['recuperaciones']=['M3: se usó el último modelo válido. TimeoutError: conexión interrumpida']
    a,=preparar_alertas([h],[])
    assert a['id']=='m3_error' and 'Se agotó' not in a['que_paso']


def test_auxiliares_y_error_desconocido_no_inventan_causa():
    h=dict(mes=202001, nivel1_train_hasta=201910, recuperaciones=[
        'Nivel 1: se usó el último par válido. ValueError: fallo de prueba'])
    a,=preparar_alertas([h],[])
    assert a['id']=='auxiliares_error' and 'par completo' in a['automatico']
    fallo=dict(mes=202002,detalle='RuntimeError: algo desconocido')
    a,=preparar_alertas([h],[fallo])[0:1]
    assert a['id']=='desconocido' and not a['resuelto']
    assert 'no permite precisar' in a['que_paso'] and 'no confirma' in a['impacto']
    assert 'tiempo reservado' not in a['que_paso']


def test_fallo_recuperado_y_concurrencia_no_dicen_mes_pendiente():
    e=dict(mes=202001,detalle='ValueError: Hay clientes duplicados; corregir el archivo.')
    pendiente,=preparar_alertas([], [e])
    recuperado,=preparar_alertas([dict(mes=202001)], [e])
    assert pendiente['resuelto'] is False and recuperado['resuelto'] is True
    assert 'posterior' in recuperado['impacto']
    a,=preparar_alertas([], [dict(mes=202002,detalle='RuntimeError: Hay otra ejecución del pipeline en curso.')])
    assert a['id']=='ocupado' and 'puede seguir' in a['impacto']


def test_agrupa_calidad_y_separa_catalogo_de_incidentes():
    def aviso(v):
        return dict(tipo='mes roto (todo ceros)',nivel='critica',variable=v,detalle='100% ceros',accion='Variable convertida a NaN')
    h=dict(mes=202006,calidad=dict(alertas=[aviso('a'),aviso('b')],n_rotas=20,excluir_de_train=True,motivos_exclusion=['cantidad']),
           alarma=dict(motivos=['Mes con 20 variables rotas (se excluira de futuros entrenamientos)']))
    a=preparar_alertas([h],[])
    assert len(a)==2 and {x['id'] for x in a}=={'ceros','exclusion'}
    assert 'a:' in a[0]['evidencia'] and 'b:' in a[0]['evidencia']
    assert preparar_alertas([],[])==[]
    cat=catalogo_alertas()
    assert len({c['id'] for c in cat})==len(cat)
    assert set(TIPOS_CALIDAD.values()) <= {c['id'] for c in cat}
    assert all(all(c.get(k) for k in ['que_paso','impacto','automatico','revisar','alcance','regla']) for c in cat)


def test_drift_guarda_todos_los_psi_medibles():
    df=pd.DataFrame({f'v{i}':np.arange(120,dtype=float)+i for i in range(20)})
    scores=np.linspace(.01,.9,120)
    perfil=construir_perfil_drift([df],list(df),scores)
    d=calcular_drift(df,scores,perfil,{v:1 for v in df})
    assert len(d['psi_por_variable'])==d['n_vars']==20
    assert len(d['top_psi'])==15
    assert set(d['psi_por_variable'])==set(df)
    assert all(v==0 for v in d['psi_por_variable'].values())


def test_reporte_no_mezcla_ejemplos_y_escapa_diagnostico(ambiente):
    texto='RuntimeError: </script><script>window.inyectado=true</script>'
    (cfg.ESTADO_DIR/'eventos.json').write_text(json.dumps([dict(mes=202001,detalle=texto)]))
    _,path=generar_reportes([],[],{})
    html=path.read_text()
    match=re.search(r'const D=(.*?);\nconst \$=',html,re.S)
    d=json.loads(match[1])
    assert len(d['alertas'])==1 and d['alertas'][0]['evidencia']==texto
    assert len(d['catalogo_alertas'])>30 and d['historial']==[]
    assert texto not in html
    assert d['alertas'][0]['resuelto'] is False
