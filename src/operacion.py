"""Publicación recuperable y presupuesto de entrenamiento. Sin servicios externos."""
from contextlib import contextmanager
from contextvars import ContextVar
import errno
import functools
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import config as cfg

_DEADLINE = ContextVar('deadline', default=None)
_ACTIVA = ContextVar('transaccion', default=False)


def tiempo_transcurrido(inicio_monotonic, inicio_epoch):
    """Incluye suspensiones; el monotónico protege frente a atrasos del reloj civil.

    Un adelanto manual del reloj puede sobreestimar el tiempo, por lo que la
    medición debe interpretarse junto con el registro de ejecución.
    """
    return max(0.0, time.monotonic() - inicio_monotonic, time.time() - inicio_epoch)


def escribir_atomico(path, escribir):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, nombre = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    os.close(fd)
    tmp = Path(nombre)
    try:
        escribir(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def json_atomico(path, obj):
    escribir_atomico(path, lambda p: p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding='utf-8'))


def verificar_presupuesto(env=None):
    limite = _DEADLINE.get()
    if limite is not None and time.monotonic() >= limite:
        raise TimeoutError('Presupuesto de entrenamiento agotado; se reserva tiempo para scoring y reportes.')


@contextmanager
def presupuesto(inicio):
    if not getattr(cfg, 'CORTAR_ENTRENAMIENTO_POR_TIEMPO', True):
        yield
        return
    token = _DEADLINE.set(inicio + cfg.LIMITE_TIEMPO_SEG - cfg.RESERVA_SALIDA_SEG)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def _recuperar(root):
    journal = root / 'journal.json'
    if not journal.exists():
        if root.exists():
            shutil.rmtree(root)
        return
    j = json.loads(journal.read_text(encoding='utf-8'))
    if j['fase'] == 'publicando':
        for item in j['rutas']:
            dest, backup = Path(item['destino']), root / item['backup']
            if backup.exists():
                if dest.exists():
                    shutil.rmtree(dest)
                os.replace(backup, dest)
            elif not item['existia'] and dest.exists():
                shutil.rmtree(dest)
    shutil.rmtree(root)


def _copiar_enlace(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


@contextmanager
def transaccion(finalizar=None):
    """Snapshot con hardlinks: TODA escritura del pipeline debe usar replace.

    Un journal permite volver al estado anterior si el proceso muere entre
    los dos renames. La recuperación se ejecuta bajo el mismo lock al reiniciar.
    """
    if _ACTIVA.get():
        yield
        return
    estado, salida = cfg.ESTADO_DIR, cfg.OUTPUT_DIR
    estado.parent.mkdir(parents=True, exist_ok=True)
    root = estado.parent / '.pipeline-transaccion'
    with (estado.parent / '.pipeline.lock').open('a+b') as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError('Hay otra ejecución del pipeline en curso.') from e
        except OSError as e:
            if e.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES, errno.EDEADLK):
                raise
            raise RuntimeError('Hay otra ejecución del pipeline en curso.') from e
        _recuperar(root)
        root.mkdir()
        rutas = []
        for nombre, dest in [('estado', estado), ('output', salida)]:
            staged = root / nombre
            rutas.append(dict(destino=str(dest.resolve()), backup=f'{nombre}.anterior', existia=dest.exists()))
            if dest.exists():
                shutil.copytree(dest, staged, copy_function=_copiar_enlace)
            else:
                staged.mkdir()
        j = dict(fase='preparando', rutas=rutas)
        json_atomico(root / 'journal.json', j)
        token = _ACTIVA.set(True)
        cfg.ESTADO_DIR, cfg.OUTPUT_DIR = root / 'estado', root / 'output'
        try:
            yield
            cfg.ESTADO_DIR, cfg.OUTPUT_DIR = estado, salida
            j['fase'] = 'publicando'
            json_atomico(root / 'journal.json', j)
            for nombre, item in zip(('estado', 'output'), rutas):
                dest = Path(item['destino'])
                if dest.exists():
                    os.replace(dest, root / item['backup'])
                os.replace(root / nombre, dest)
            if finalizar is not None:
                finalizar()
            j['fase'] = 'completo'
            json_atomico(root / 'journal.json', j)
        finally:
            cfg.ESTADO_DIR, cfg.OUTPUT_DIR = estado, salida
            _ACTIVA.reset(token)
            _recuperar(root)


def transaccional(func):
    @functools.wraps(func)
    def ejecutar(*args, **kwargs):
        with transaccion():
            return func(*args, **kwargs)
    return ejecutar


def validar_secuencia(mes, procesados):
    from src.datos import mes_menos
    if mes % 100 not in range(1, 13):
        raise ValueError(f'Mes inválido: {mes}. Usar AAAAMM.')
    esperado = mes_menos(max(procesados, default=cfg.TRAIN_INICIAL_HASTA), -1)
    if mes != esperado:
        raise ValueError(f'Se esperaba {esperado}; llegó {mes}. Procesar sin saltos ni reprocesar meses confirmados.')
