import json
from pathlib import Path
import pytest
from scripts.preparar_clase import FOTOS, MESES_PREVIOS, preparar
from src.interfaz import Controlador, guardar


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / 'junio'
    estado = root / 'estado'
    guardar(estado / 'bundle.json', {'version_estado': 2})
    guardar(estado / 'procesados.json', MESES_PREVIOS)
    guardar(estado / 'historial.json', [{'mes': m} for m in MESES_PREVIOS])
    (estado / 'historia').mkdir()
    (root / 'input').mkdir()
    (root / 'output').mkdir()
    for mes in FOTOS:
        (estado / 'historia' / f'{mes}.parquet').write_bytes(b'foto')
    for mes in MESES_PREVIOS:
        (root / 'output' / f'churn_{mes}.csv').write_text('campaña')
    for carpeta, nombres in {
        'modelos': ['stack_v2', 'et_drift_pruned'],
        'nivel1_modelos': ['n1_largo', 'n1_corto'],
        'congelado': ['stack_v2', 'n1_largo', 'n1_corto'],
    }.items():
        for nombre in nombres:
            guardar(estado / carpeta / f'{nombre}.json', {'n_boosters': 1, 'train_hasta': 201910})
            (estado / carpeta / f'{nombre}_0.txt').write_text('modelo')
    return root


def test_copia_independiente_lista_para_julio(checkpoint):
    destino = preparar(checkpoint, checkpoint.parent / 'clase')
    estado = Controlador(destino).estado()
    assert estado['tipo_entorno'] == 'Clase'
    assert estado['ultimo'] == 202006 and estado['esperado'] == 202007
    assert not estado['pendiente'] and estado['trabajo'] is None
    archivo = Path('estado/modelos/stack_v2_0.txt')
    (destino / archivo).write_text('cambio local')
    assert (checkpoint / archivo).read_text() == 'modelo'
    with pytest.raises(ValueError, match='ya existe'):
        preparar(checkpoint, destino)
    assert (destino / archivo).read_text() == 'cambio local'


@pytest.mark.parametrize('defecto', ['adelantado', 'muestra', 'historia', 'modelo', 'input'])
def test_rechaza_checkpoint_incompleto_o_contaminado(checkpoint, defecto):
    if defecto == 'adelantado':
        guardar(checkpoint / 'estado/procesados.json', MESES_PREVIOS + [202007])
    elif defecto == 'muestra':
        guardar(checkpoint / 'estado/bundle.json', {'version_estado': 2, 'validacion_muestra': True})
    elif defecto == 'historia':
        (checkpoint / 'estado/historia/202006.parquet').unlink()
    elif defecto == 'modelo':
        guardar(checkpoint / 'estado/modelos/stack_v2.json', {'n_boosters': 1, 'train_hasta': 202005})
    else:
        (checkpoint / 'input/202007.csv').write_text('recibido')
    destino = checkpoint.parent / 'clase'
    with pytest.raises(ValueError):
        preparar(checkpoint, destino)
    assert not destino.exists()
