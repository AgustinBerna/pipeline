"""Eventos opcionales del proceso real; sin dependencias de la interfaz."""
from contextlib import contextmanager
from contextvars import ContextVar

_RECEPTOR = ContextVar('receptor_progreso', default=None)


@contextmanager
def escuchar(receptor):
    token = _RECEPTOR.set(receptor)
    try:
        yield
    finally:
        _RECEPTOR.reset(token)


def emitir(tipo, **datos):
    receptor = _RECEPTOR.get()
    if receptor is not None:
        receptor(dict(tipo=tipo, **datos))


def etapa(nombre, detalle):
    emitir('etapa', etapa=nombre, detalle=detalle)


def aviso(detalle, tecnico=None):
    emitir('aviso', detalle=detalle, tecnico=tecnico)
