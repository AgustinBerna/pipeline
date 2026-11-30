import io
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest
import main
from src import progreso
from src.interfaz import Controlador, ETAPAS, Servidor, bloqueo, evento, guardar


def test_eventos_reales_y_rollback(base):
    eventos=[]
    with progreso.escuchar(eventos.append):
        r=main.cmd_procesar(202001, modo='recalibrar')
    assert [e['etapa'] for e in eventos if e['tipo']=='etapa']==[e[0] for e in ETAPAS[1:]]
    assert r['tiempo_total_publicacion']['tiempo_s']>0
    assert (base/'output/churn_202001.csv').exists()
    # Un error de padrón no llega a los modelos ni confirma el siguiente mes.
    p=base/'input/202002.csv'
    p.write_text('numero_de_cliente,foto_mes\n1,202002\n1,202002\n')
    eventos=[]
    with progreso.escuchar(eventos.append), pytest.raises(ValueError):
        main.cmd_procesar(202002,modo='recalibrar')
    assert [e['etapa'] for e in eventos if e['tipo']=='etapa']==['validacion']
    assert json.loads((base/'estado/procesados.json').read_text())==[202001]


def test_evento_respaldo_m3_es_explicito(base, monkeypatch):
    def fallo(**kwargs):raise TimeoutError('Presupuesto de prueba agotado')
    monkeypatch.setattr(main.modelos, 'entrenar_lgb', fallo)
    ev=[]
    with progreso.escuchar(ev.append):
        r=main.cmd_procesar(202001,modo='recalibrar')
    assert r['decision']=='respaldo'
    assert any('último M3 válido' in e['detalle'] for e in ev if e['tipo']=='aviso')
    assert r['salida_validada']


@pytest.fixture
def control(tmp_path):
    guardar(tmp_path/'estado/bundle.json', {'version_estado':2})
    guardar(tmp_path/'estado/procesados.json',[202001,202002,202003,202004,202005,202006])
    return Controlador(tmp_path)


def test_no_acepta_saltos_ni_concurrencia(control):
    with pytest.raises(ValueError,match='esperaba'):
        control.iniciar(202008,io.BytesIO(b'csv'),3)
    with bloqueo(control.lock),pytest.raises(ValueError,match='curso'):
        control.iniciar(202007,io.BytesIO(b'csv'),3)
    assert not (control.raiz/'actual.json').exists()


def test_upload_incompleto_queda_fallido_y_reintentable(control):
    with pytest.raises(ValueError,match='incompleta'):
        control.iniciar(202007,io.BytesIO(b'abc'),10)
    estado=control.estado()
    assert not estado['ocupado'] and estado['trabajo']['estado']=='error'
    assert estado['esperado']==202007
    assert not (control.entorno/'input/202007.csv').exists()


def test_worker_real_falla_sin_publicar_y_libera_lock(control):
    # Proceso Python real; bundle incompleto a propósito: no debe dar éxito falso.
    payload=b'numero_de_cliente,foto_mes\n1,202007\n'
    control.iniciar(202007,io.BytesIO(payload),len(payload))
    fin=time.monotonic()+20
    while control.estado()['ocupado'] and time.monotonic()<fin:
        time.sleep(.05)
    estado=control.estado()
    assert not estado['ocupado']
    assert estado['trabajo']['estado']=='error'
    assert estado['esperado']==202007 and estado['pendiente']
    assert control.artefacto('/resultados/'+estado['trabajo']['id']+'/reporte_produccion.html') is None
    # Reiniciar el controlador conserva la falla y permite ver el CSV pendiente.
    nuevo=Controlador(control.entorno).estado()
    assert nuevo['trabajo']['id']==estado['trabajo']['id']
    assert nuevo['pendiente']


def test_http_limita_origen_rutas_y_archivos(control):
    with Servidor(('127.0.0.1',0),control) as server:
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        url=f'http://127.0.0.1:{server.server_port}'
        def pedir(path,headers=None,data=None):
            return urlopen(Request(url+path,headers=headers or {},data=data),timeout=5)
        try:
            assert b'Seleccionar CSV' in pedir('/').read()
            with pytest.raises(HTTPError) as err:pedir('/api/estado')
            assert err.value.code==403
            headers={'X-Pipeline-Token':server.token}
            assert json.load(pedir('/api/estado',headers))['esperado']==202007
            with pytest.raises(HTTPError) as err:
                pedir('/api/iniciar?mes=202007',{**headers,'Origin':'https://otro.example'},b'csv')
            assert err.value.code==403
            for path in ['/input/202007.csv','/estado/bundle.json','/../config.py','/resultados/xx/tecnico.log']:
                with pytest.raises(HTTPError) as err:pedir(path)
                assert err.value.code==404
        finally:
            server.shutdown();t.join()


def test_no_expone_reporte_antes_de_confirmacion(control):
    id_='a'*32;carpeta=control.raiz/id_
    guardar(carpeta/'trabajo.json',{'mes':202007})
    (carpeta/'salidas').mkdir()
    report=carpeta/'salidas/reporte_produccion.html';report.write_text('ok')
    ruta=f'/resultados/{id_}/reporte_produccion.html'
    assert control.artefacto(ruta) is None
    guardar(carpeta/'resultado.json',{'estado':'completo'})
    assert control.artefacto(ruta)==report
    assert control.artefacto(f'/resultados/{id_}/../../estado/bundle.json') is None


def test_worker_publica_snapshot_y_mide_desde_recepcion(base):
    from scripts.interfaz_worker import ejecutar
    import shutil
    carpeta=base/'.interfaz'/'prueba';carpeta.mkdir(parents=True)
    # Diez segundos de recepción previa también deben contar en el presupuesto.
    job=dict(id='prueba',mes=202001,inicio=time.time()-10,inicio_monotonic=time.monotonic()-10)
    guardar(carpeta/'trabajo.json',job)
    shutil.move(base/'input/202001.csv',carpeta/'entrada.csv')
    assert ejecutar(base,carpeta)==0
    fin=json.loads((carpeta/'resultado.json').read_text())
    assert fin['estado']=='completo' and fin['tiempo_total_s']>=10
    assert fin['tiempo_pipeline']['tiempo_s']>=10
    assert not (carpeta/'entrada.csv').exists()
    assert (carpeta/'salidas/churn_202001.csv').read_bytes()==(base/'output/churn_202001.csv').read_bytes()
    assert (carpeta/'salidas/reporte_produccion.html').is_file()


def test_reemplazo_explicito_archiva_entrada_anterior(control):
    entrada=control.entorno/'input/202007.csv';entrada.parent.mkdir()
    entrada.write_bytes(b'anterior')
    payload=b'numero_de_cliente,foto_mes\n1,202007\n'
    with pytest.raises(ValueError,match='pendiente'):
        control.iniciar(202007,io.BytesIO(payload),len(payload))
    assert entrada.read_bytes()==b'anterior'
    id_=control.iniciar(202007,io.BytesIO(payload),len(payload),reemplazar=True)['id']
    fin=time.monotonic()+20
    while control.estado()['ocupado'] and time.monotonic()<fin:time.sleep(.05)
    assert not control.estado()['ocupado']
    assert (control.raiz/id_/'entrada_reemplazada.csv').read_bytes()==b'anterior'
    assert entrada.read_bytes()==payload
    assert control.estado()['esperado']==202007
