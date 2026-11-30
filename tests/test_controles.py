import json
import numpy as np
import pandas as pd
import pytest
import config as cfg
from src import datos, calidad, comercial, modelos, operacion, reporte


@pytest.mark.parametrize('ids,meses', [([1,1],[202001,202001]), ([1.5,2],[202001,202001]), ([1,2],[202001,202002]), ([None,2],[202001,202001])])
def test_entrada_no_silencia_errores(ambiente, ids, meses):
    path=ambiente/'foto.csv'
    pd.DataFrame({'numero_de_cliente':ids,'foto_mes':meses}).to_csv(path,index=False)
    with pytest.raises(ValueError):datos.leer_csv_mes(path,202001)


def test_reemplazo_de_padron_mismo_volumen():
    with pytest.raises(ValueError,match='incompleta'):
        calidad.validar_padron(pd.DataFrame(index=range(100,200)),pd.DataFrame(index=range(100)))


def test_target_maduro_y_causal():
    fuente={201910:pd.DataFrame(index=[1,2,3]),201911:pd.DataFrame(index=[2,3]),201912:pd.DataFrame(index=[3]),202001:pd.DataFrame(index=[99])}
    clases=datos.calcular_clase_ternaria(fuente,201912)
    assert clases[201910].tolist()==['BAJA+1','BAJA+2','CONTINUA']
    assert clases[201911].isna().all() and clases[201912].isna().all()


def test_exclusion_no_reintroduce_meses_rotos():
    X=pd.DataFrame({'a':[1,2]},index=[1,2]); y=pd.Series(['CONTINUA','BAJA+2'],index=X.index)
    with pytest.raises(ValueError,match='sanos'):
        modelos.entrenar_lgb('test',{201910:X},{201910:y},['a'],201910,cfg.CFG_STACK_V2,[101],1,12,{201910})


def test_importancia_en_observacion_y_exclusion(monkeypatch):
    prev=pd.DataFrame({'a':[1,2,3],'b':[4,5,6]}); df=prev.copy();df['a']=np.nan
    ref=calidad.construir_referencia([prev],['a','b'])
    ch=calidad.chequear_mes(df,ref,['a','b'],202001,prev,{'a':.9,'b':.1})
    assert ch['importancia_rota']==.9 and not ch['excluir_de_train']
    monkeypatch.setattr(cfg,'MAX_IMPORTANCIA_ROTA_PARA_TRAIN',.5)
    assert calidad.chequear_mes(df,ref,['a','b'],202001,prev,{'a':.9,'b':.1})['excluir_de_train']


@pytest.mark.parametrize('mes,procesados',[(202002,[]),(202004,[202001,202002]),(202001,[202001]),(202013,[])])
def test_orden(mes,procesados):
    with pytest.raises(ValueError):operacion.validar_secuencia(mes,procesados)


@pytest.mark.parametrize('cambio', ['duplicado','score','cupo','enviar','faltante','top'])
def test_salida_invalida(cambio):
    df=pd.DataFrame({'numero_de_cliente':[1,2,3],'probabilidad':[.8,.5,.1],'enviar':[1,0,0]})
    if cambio=='duplicado':df.loc[1,'numero_de_cliente']=1
    if cambio=='score':df.loc[2,'probabilidad']=float('inf')
    if cambio=='cupo':df.loc[1,'enviar']=1
    if cambio=='enviar':df['enviar']=[1.,0.,.5]
    if cambio=='faltante':df=df.drop(index=2)
    if cambio=='top':df['enviar']=[0,1,0]
    with pytest.raises(ValueError):comercial.validar_salida(df,[1,2,3],1)


def test_transaccion_revierte_hardlinks(ambiente):
    original=cfg.ESTADO_DIR/'dato.json';original.write_text('anterior')
    with pytest.raises(RuntimeError):
        with operacion.transaccion():
            operacion.escribir_atomico(cfg.ESTADO_DIR/'dato.json',lambda p:p.write_text('nuevo'))
            (cfg.OUTPUT_DIR/'nuevo.csv').write_text('incompleto')
            raise RuntimeError('fallo')
    assert original.read_text()=='anterior'
    assert not (cfg.OUTPUT_DIR/'nuevo.csv').exists()


def test_recuperacion_tras_interrupcion_entre_renames(ambiente):
    root=ambiente/'.pipeline-transaccion';root.mkdir()
    anterior=root/'estado.anterior';anterior.mkdir();(anterior/'dato').write_text('previo')
    (cfg.ESTADO_DIR/'dato').write_text('parcial')
    operacion.json_atomico(root/'journal.json',{'fase':'publicando','rutas':[{'destino':str(cfg.ESTADO_DIR),'backup':'estado.anterior','existia':True},{'destino':str(cfg.OUTPUT_DIR),'backup':'output.anterior','existia':True}]})
    with operacion.transaccion():assert (cfg.ESTADO_DIR/'dato').read_text()=='previo'
    assert (cfg.ESTADO_DIR/'dato').read_text()=='previo'


def test_reporte_vacio_escapa_script_y_no_inventa_auditoria(ambiente):
    operacion.json_atomico(cfg.ESTADO_DIR/'eventos.json',[dict(mes=202001,detalle='</script><script>alert(1)</script>',accion='revisar',nivel='critica')])
    _,html=reporte.generar_reportes([],[],{'train_inicial':None})
    texto=html.read_text()
    assert '</script><script>alert' not in texto
    assert '\\u003c/script' in texto
    assert '"causal_ok": null' in texto


def test_no_publica_si_falla_confirmacion_final(ambiente):
    (cfg.ESTADO_DIR/'dato').write_text('antes')
    (cfg.OUTPUT_DIR/'campana.csv').write_text('antes')
    def fallo():raise OSError('disco simulado')
    with pytest.raises(OSError):
        with operacion.transaccion(finalizar=fallo):
            operacion.escribir_atomico(cfg.ESTADO_DIR/'dato',lambda p:p.write_text('despues'))
            operacion.escribir_atomico(cfg.OUTPUT_DIR/'campana.csv',lambda p:p.write_text('despues'))
    assert (cfg.ESTADO_DIR/'dato').read_text()=='antes'
    assert (cfg.OUTPUT_DIR/'campana.csv').read_text()=='antes'


def test_meses_excluidos_se_omiten_del_train(ambiente):
    X=pd.DataFrame({'a':range(20)})
    y=pd.Series(['CONTINUA','BAJA+2']*10)
    m=modelos.entrenar_lgb('test',{201909:X,201910:X},{201909:y,201910:y},['a'],201910,cfg.CFG_STACK_V2,[101],1,12,{201910})
    assert m.meses_train==[201909]


def test_drift_score_constante_no_rompe():
    from src.monitoreo import construir_perfil_drift,calcular_drift
    df=pd.DataFrame({'a':range(100)})
    perfil=construir_perfil_drift([df],['a'],np.ones(100)*.1)
    d=calcular_drift(df,np.ones(100)*.1,perfil,{'a':1})
    assert d['psi_score']==0
