import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
import config as cfg
from src import datos


def configurar(monkeypatch, root):
    root.mkdir(parents=True, exist_ok=True)
    for key, nombre in [('ESTADO_DIR', 'estado'), ('OUTPUT_DIR', 'output'), ('INPUT_DIR', 'input')]:
        monkeypatch.setattr(cfg, key, root / nombre)
        (root / nombre).mkdir(exist_ok=True)
    monkeypatch.setattr(cfg, 'NUM_HILOS', 2)
    monkeypatch.setattr(cfg, 'SEMILLAS_OFICIAL', [101])
    monkeypatch.setattr(cfg, 'SEMILLAS_NIVEL1', [101])
    monkeypatch.setattr(cfg, 'RONDAS_NIVEL1', 4)
    params = copy.deepcopy(cfg.CFG_STACK_V2)
    params.update(rondas=5)
    params['params'].update(min_data_in_leaf=8, min_gain_to_split=0, lambda_l2=1, num_leaves=7)
    monkeypatch.setattr(cfg, 'CFG_STACK_V2', params)
    params_m4 = copy.deepcopy(cfg.CFG_ET_DRIFT)
    params_m4.update(rondas=5)
    params_m4['params'].update(min_data_in_leaf=8, min_gain_to_split=0, lambda_l2=1, num_leaves=7)
    monkeypatch.setattr(cfg, 'CFG_ET_DRIFT', params_m4)
    monkeypatch.setattr(cfg, 'SEMILLAS_MODELO_2', [101])
    monkeypatch.setattr(cfg, 'FRAC_CONTINUA_M2', 1.0)
    monkeypatch.setattr(cfg, 'PARAMS_NIVEL1', {**cfg.PARAMS_NIVEL1, 'min_data_in_leaf':8, 'num_leaves':7})
    monkeypatch.setattr(cfg, 'FRAC_CONTINUA_M3', 1.0)


def crear_fotos(root, hasta=202009):
    rng = np.random.default_rng(54)
    raw = root / 'raw';raw.mkdir(exist_ok=True)
    for i, m in enumerate(datos.rango_meses(201901, hasta)):
        ids = np.arange(1 + 10*i, 601 + 12*i)
        df = pd.DataFrame({cfg.ID_COL:ids, cfg.MES_COL:m,
            'mcuentas_saldo':(ids - 10*i) * 5. + rng.normal(0, 30, len(ids)),
            'ctrx_quarter':rng.integers(1, 60, len(ids)),
            'cproductos':rng.integers(1, 5, len(ids)),
            'cliente_antiguedad':rng.integers(5, 70, len(ids)),
            'mpayroll':rng.uniform(0, 3000, len(ids))})
        if m <= 201912:
            df.to_parquet(raw / f'{m}.parquet', index=False)
        else:
            df.to_csv(root / 'input' / f'{m}.csv', index=False)
    return raw


@pytest.fixture
def ambiente(tmp_path, monkeypatch):
    configurar(monkeypatch, tmp_path)
    return tmp_path


@pytest.fixture
def base(ambiente):
    import main
    raw = crear_fotos(ambiente)
    main.cmd_entrenar_base(str(raw))
    return ambiente
