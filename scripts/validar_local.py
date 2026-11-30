"""Corrida funcional sobre una muestra reproducible. NO es benchmark productivo.

python scripts/validar_local.py --dataset /ruta/competencia_02_crudo.csv.gz --destino validacion_local
La configuración de modelos es la de producción; solo se restringen los IDs.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config as cfg
import main


def ejecutar(dataset, destino, modulo):
    if modulo < 1:
        raise ValueError('El módulo de muestreo debe ser >= 1.')
    root=Path(destino).resolve()
    if root.exists():
        raise ValueError('Usar una carpeta nueva para no mezclar corridas.')
    root.mkdir(parents=True)
    for campo,nombre in [('INPUT_DIR','input'),('OUTPUT_DIR','output'),('ESTADO_DIR','estado')]:
        setattr(cfg,campo,root/nombre);(root/nombre).mkdir()
    raw=root/'raw';raw.mkdir()
    partes={}
    for ch in pd.read_csv(dataset,chunksize=100000,low_memory=False):
        muestra=ch.loc[ch[cfg.ID_COL].mod(modulo).eq(0)&ch[cfg.MES_COL].between(201901,202008)]
        for mes,df in muestra.groupby(cfg.MES_COL):partes.setdefault(int(mes),[]).append(df)
    conteos={}
    for mes,fs in sorted(partes.items()):
        df=pd.concat(fs,ignore_index=True).drop(columns=[cfg.CLASE_COL],errors='ignore')
        conteos[mes]=len(df)
        if mes<=201912:df.to_parquet(raw/f'{mes}.parquet',index=False)
        else:df.to_csv(cfg.INPUT_DIR/f'{mes}.csv',index=False)
    del partes
    inicio=time.monotonic()
    main.cmd_entrenar_base(str(raw))
    bundle=main._cargar_bundle();bundle['validacion_muestra']={'modulo':modulo}
    main._escribir_json(cfg.ESTADO_DIR/'bundle.json',bundle)
    for mes in range(202001,202009):main.cmd_procesar(mes)
    resumen=dict(tipo='Validación funcional con muestra por ID; no mide ganancia ni tiempo a escala completa',
                 modulo=modulo,filas=conteos,segundos=time.monotonic()-inicio)
    (root/'validacion.json').write_text(json.dumps(resumen,indent=2))
    print(json.dumps(resumen,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--destino',required=True);p.add_argument('--modulo',type=int,default=31)
    a=p.parse_args();ejecutar(a.dataset,a.destino,a.modulo)
