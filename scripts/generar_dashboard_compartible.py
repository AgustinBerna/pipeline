"""Crea un HTML público con métricas agregadas y fichas individuales simuladas.

Uso: python scripts/generar_dashboard_compartible.py REPORTE_LOCAL docs/dashboard.html
No publica CSV, modelos, historias ni registros individuales de la corrida.
"""
import argparse
import json
import math
from pathlib import Path
import random
import re


def generar(origen: Path, destino: Path):
    original = origen.read_text(encoding='utf-8')
    match = re.search(r'const D=(.*?);\nconst \$=', original, re.S)
    if not match:
        raise ValueError('El HTML no contiene el payload esperado.')
    data = json.loads(match[1])
    mkt = data.get('marketing_clusters')
    if not mkt:
        raise ValueError('Se necesita un reporte con perfiles de Marketing.')
    ids_reales = {str(c[0]) for c in mkt['clientes']}
    mkt['clientes'] = []
    data['perfiles_marketing'] = None
    data['eventos'] = []
    rng = random.Random(20261209)
    variables = {v[0]: i for i, v in enumerate(mkt['vars'])}
    corte = mkt['corte_actual']
    for group in mkt['clusters']:
        group['ejemplos'] = []
        for _ in range(group['n']):
            score = round(min(.85, max(corte, rng.lognormvariate(math.log(max(corte, group['score_mediano'])), .45))), 4)
            recent = rng.random() < .25
            hist = [round(min(.9, max(.001, score * rng.uniform(.15 if recent else .65, .5 if recent else 1.15))), 4) for _ in mkt['meses'][:-1]] + [score]
            contacts = [int(v >= threshold) if threshold is not None else 0 for v, threshold in zip(hist, mkt['cortes'])]
            contacts[-1] = 1
            reasons = []
            for signal in group['senales'][:5]:
                idx = variables.get(signal['var'])
                if idx is None:
                    continue
                # Ejemplos generados desde cero; nunca se copia una ficha real.
                current = round(rng.uniform(-5000, 40000), 2) if signal['tipo'] == 'm' else rng.randint(0, 20)
                previous = round(current * rng.uniform(.7, 1.5), 2)
                reasons.append([idx, round(rng.uniform(4, 20), 1), current, previous, round(rng.uniform(1, 99), 1), 0])
            reasons.sort(key=lambda x: x[1], reverse=True)
            x, y = group['centroid']
            mkt['clientes'].append([0, 0, round(max(-.98, min(.98, rng.gauss(x,.065))),4), round(max(-.98,min(.98,rng.gauss(y,.065))),4), group['id'], score, 2 if recent else 0, 0, sum(contacts[-4:-1]), 1, hist, contacts, reasons])
    mkt['clientes'].sort(key=lambda c: -c[5])
    for rank, client in enumerate(mkt['clientes'], 1):
        client[0] = 900000000 + rank
        client[1] = rank
    mkt.update(silueta=None, estabilidad=None, trustworthiness=None, metodo_proyeccion='simulada')
    data['vista_compartida'] = True
    data['demo'] = False  # Las métricas agregadas corresponden a una corrida real.
    data['validacion_muestra'] = None
    # Logs de errores no son necesarios para una vista pública de ejemplo.
    for alert in data.get('alertas', []):
        alert.pop('evidencia', None)
    safe_json = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    rendered = original[:match.start(1)] + safe_json + original[match.end(1):]
    tiempos_path = origen.with_name('tiempos.js')
    tiempos = tiempos_path.read_text() if tiempos_path.exists() else 'window.TIEMPOS={};'
    rendered = rendered.replace('<script src="tiempos.js"></script>', '<script>'+tiempos.replace('</','<\\/')+'</script>')
    notice = '''
// Esta vista comparte resultados agregados, no registros individuales.
$('demo').innerHTML='<div class="banner"><b>Vista compartida del dashboard.</b> Métricas agregadas de una corrida real. El mapa y las fichas individuales de Marketing son ejemplos simulados.</div>';
$('csv_link').hidden=true;
$('mkt_calidad').innerHTML='<li>El mapa y las fichas están simulados para mostrar la interfaz. No se informa calidad del agrupamiento sobre estos puntos.</li>';
$('mkt_modelo_explicado').textContent='En esta vista, el mapa, los scores y las señales individuales están simulados.';
$('mkt_map_note').textContent='Mapa simulado para explorar la interfaz. Los tamaños de los perfiles corresponden a resultados agregados de la corrida.';
$('mkt_subtitulo').textContent+=' · fichas simuladas';
'''
    rendered = rendered.replace('</script></body>', notice+'</script></body>')
    if re.search(r'/Users/|/private/|file://', rendered):
        raise ValueError('Se detectaron rutas locales en el HTML compartible.')
    public_numbers = set(re.findall(r'\b\d{7,}\b', rendered))
    if ids_reales & public_numbers:
        raise ValueError('Se detectó un identificador original en el HTML compartible.')
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(rendered, encoding='utf-8')
    print(f'{destino}: {len(mkt["clientes"])} fichas simuladas; sin identificadores originales ni rutas locales.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('origen', type=Path)
    parser.add_argument('destino', type=Path)
    args = parser.parse_args()
    generar(args.origen, args.destino)
