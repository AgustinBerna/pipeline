"""Dashboard local, sin dependencias web y sin datos personales en el HTML."""
import datetime
import json
import math
from pathlib import Path
import pandas as pd
import config as cfg
from src.monitoreo import FR_GRID
from src.operacion import escribir_atomico
from src.alertas import catalogo_alertas, preparar_alertas


def _seguro(obj):
    if isinstance(obj, dict):
        return {str(k): _seguro(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_seguro(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def generar_reportes(historial, meses_excluidos, bundle=None):
    bundle = bundle or {}
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hist = sorted(historial, key=lambda h: h['mes'])
    filas = []
    for h in hist:
        of = (h.get('realizado') or {}).get('oficial') or {}
        cg = (h.get('realizado') or {}).get('congelado_2019') or {}
        filas.append(dict(mes=h['mes'], decision=h.get('decision'), train_hasta=h.get('train_hasta'),
                          n_clientes=h.get('n_clientes'), n_envios=h.get('n_envios'),
                          tiempo_hasta_reportes_s=h.get('tiempo_s'),
                          n_rotas=h.get('calidad', {}).get('n_rotas'),
                          gan_oficial_M=of.get('gan_entregada_M'), gan_congelado_M=cg.get('gan_entregada_M'),
                          auc_oficial=of.get('auc'), auc_congelado=cg.get('auc'),
                          baja2_oficial=of.get('n_baja2_contactados'), baja2_congelado=cg.get('n_baja2_contactados')))
    csv = cfg.OUTPUT_DIR / 'reporte_acumulado.csv'
    escribir_atomico(csv, lambda p: pd.DataFrame(filas, columns=list(filas[0]) if filas else ['mes','n_clientes','n_envios']).to_csv(p, index=False))
    eventos_path = cfg.ESTADO_DIR / 'eventos.json'
    eventos = json.loads(eventos_path.read_text()) if eventos_path.exists() else []
    payload = _seguro(dict(historial=hist, eventos=eventos, excluidos=sorted(set(meses_excluidos)),
                          generado=datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                          fr_grid=FR_GRID.tolist(), train_inicial=bundle.get('train_inicial'),
                          causal_ok=bundle.get('causal_ok'), demo=bundle.get('demo', False),
                          validacion_muestra=bundle.get('validacion_muestra'),
                          politica=cfg.POLITICA_RECALIBRACION, limite=cfg.LIMITE_TIEMPO_SEG,
                          max_rotas_train=cfg.MAX_ROTAS_PARA_TRAIN,
                          alertas=preparar_alertas(hist, eventos, demo=bundle.get('demo', False)),
                          catalogo_alertas=catalogo_alertas(),
                          imp_base=bundle.get('imp_base', {}),
                          umbrales=dict(psi_score=cfg.ALARMA_PSI_SCORE,
                                        psi_ponderado=cfg.ALARMA_PSI_PONDERADO,
                                        top_movidas=cfg.ALARMA_TOP_MOVIDAS)))
    # Los nombres de variables / errores pueden contener HTML. Se escapan tanto
    # en el JSON embebido como al renderizar cada celda en el navegador.
    js = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    template = Path(__file__).with_name('reporte.html').read_text(encoding='utf-8')
    html = cfg.OUTPUT_DIR / 'reporte_produccion.html'
    escribir_atomico(html, lambda p: p.write_text(template.replace('/*__DATA__*/', 'const D=' + js + ';'), encoding='utf-8'))
    # Permite abrir con file://; no usa fetch, servidores ni CDN.
    tiempos = cfg.OUTPUT_DIR / 'tiempos.json'
    contenido = tiempos.read_text() if tiempos.exists() else '{}'
    escribir_atomico(cfg.OUTPUT_DIR / 'tiempos.js', lambda p: p.write_text('window.TIEMPOS=' + contenido + ';', encoding='utf-8'))
    return csv, html
