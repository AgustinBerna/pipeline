"""Servidor local de operación. Solo stdlib; un proceso aislado por ejecución."""
from contextlib import contextmanager
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

REPO = Path(__file__).resolve().parents[1]
ETAPAS = [
    ('recepcion', 'Recibir el CSV'), ('validacion', 'Validar archivo y clientes'),
    ('calidad', 'Controlar calidad y etiquetas'), ('auxiliares', 'Actualizar los auxiliares de M3'),
    ('features', 'Construir variables y medir cambios'), ('m3', 'Actualizar los modelos'),
    ('scores', 'Calcular scores y combinar modelos'), ('campana', 'Preparar la campaña'),
    ('publicacion', 'Publicar CSV y dashboard'),
]


def leer(path, defecto=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else defecto


def guardar(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, nombre = tempfile.mkstemp(dir=path.parent, prefix='.tmp-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(nombre, path)
    finally:
        Path(nombre).unlink(missing_ok=True)


def evento(carpeta, tipo, **datos):
    with (carpeta / 'eventos.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(tipo=tipo, fecha=time.time(), **datos), ensure_ascii=False) + '\n')


@contextmanager
def bloqueo(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open('a+b')
    try:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Ya hay una ejecución en curso. Esperá a que termine.') from None
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES, errno.EDEADLK):
                raise
            raise ValueError('Ya hay una ejecución en curso. Esperá a que termine.') from None
        yield f
    finally:
        worker = getattr(f, "worker_windows", None)
        if worker is None:
            f.close()
        else:
            def cerrar_al_terminar():
                try:
                    worker.wait()
                finally:
                    f.close()
            threading.Thread(target=cerrar_al_terminar, daemon=True).start()


def ocupado(path):
    try:
        with bloqueo(path):
            return False
    except ValueError:
        return True


def siguiente(mes):
    return (mes // 100 + 1) * 100 + 1 if mes % 100 == 12 else mes + 1


class Controlador:
    def __init__(self, entorno):
        self.entorno = Path(entorno).expanduser().resolve()
        if not (self.entorno / 'estado/bundle.json').is_file():
            raise ValueError('El entorno debe tener la historia y los modelos inicializados.')
        self.raiz = self.entorno / '.interfaz'
        self.raiz.mkdir(exist_ok=True)
        self.lock = self.raiz / 'ejecucion.lock'
        self.mutex = threading.RLock()

    def metadata(self):
        meses = leer(self.entorno / 'estado/procesados.json', [])
        ultimo = max(meses, default=201912)
        mes = siguiente(ultimo)
        etiqueta = leer(self.entorno / 'entorno.json', {})
        return dict(entorno=etiqueta.get('nombre', self.entorno.name),
                    tipo_entorno='Clase' if etiqueta.get('tipo') == 'clase' else 'Ensayo / entorno manual',
                    ruta=str(self.entorno), ultimo=ultimo,
                    esperado=mes, pendiente=(self.entorno / 'input' / f'{mes}.csv').is_file(),
                    reporte=(self.entorno / 'output/reporte_produccion.html').is_file())

    def estado(self):
        actual = leer(self.raiz / 'actual.json')
        busy = ocupado(self.lock)
        meta = self.metadata()
        job = None
        if actual:
            carpeta = self.raiz / actual['id']
            job = leer(carpeta / 'trabajo.json')
            evs = []
            if (carpeta / 'eventos.jsonl').exists():
                for linea in (carpeta / 'eventos.jsonl').read_text(encoding='utf-8').splitlines():
                    try:
                        evs.append(json.loads(linea))
                    except json.JSONDecodeError:
                        pass  # La última línea puede estar escribiéndose.
            fin = leer(carpeta / 'resultado.json')
            if not fin and not busy:
                fin = dict(estado='error', error='El proceso se interrumpió antes de informar el resultado. Revisá el último mes confirmado y el registro técnico. Si el mes ya está confirmado, no lo reproceses.')
            job = {**job, **(fin or {}), 'eventos': evs,
                   'transcurrido_s': (fin or {}).get('tiempo_total_s', max(0, time.time() - job['inicio']))}
        return dict(**meta, ocupado=busy, trabajo=job, etapas=ETAPAS, limite_s=900)

    def iniciar(self, mes, stream=None, tamano=0, reemplazar=False):
        if not re.fullmatch(r'\d{6}', str(mes)) or int(mes) % 100 not in range(1, 13):
            raise ValueError('El nombre del archivo debe ser AAAAMM.csv, por ejemplo 202007.csv.')
        mes = int(mes)
        with self.mutex:
            # El descriptor se hereda al worker: el bloqueo sobrevive al servidor.
            with bloqueo(self.lock) as lock:
                meta = self.metadata()
                if mes != meta['esperado']:
                    raise ValueError(f"Se esperaba {meta['esperado']}. No se pueden saltar ni repetir meses.")
                entrada = self.entorno / 'input' / f'{mes}.csv'
                if stream is None and not entrada.is_file():
                    raise ValueError('No hay un archivo recibido para reintentar. Seleccioná el CSV.')
                if stream is not None and entrada.exists() and not reemplazar:
                    raise ValueError('Ya hay un CSV pendiente: reintentá o elegí reemplazarlo por el archivo corregido.')
                # No permitir recibir mientras otro comando modifica este entorno.
                if ocupado(self.entorno / '.pipeline.lock'):
                    raise ValueError('El pipeline ya está corriendo por otro comando.')
                id_ = uuid.uuid4().hex
                carpeta = self.raiz / id_
                carpeta.mkdir()
                inicio = time.time()
                job = dict(id=id_, mes=mes, inicio=inicio, inicio_monotonic=time.monotonic(),
                           estado='recibiendo' if stream else 'ejecutando', reintento=stream is None,
                           archivo=f'{mes}.csv', modo='recalibrar')
                guardar(carpeta / 'trabajo.json', job)
                guardar(self.raiz / 'actual.json', {'id': id_})
                evento(carpeta, 'etapa', etapa='recepcion', detalle='Recibiendo el CSV en esta computadora.' if stream else 'Reintentando con el CSV que ya está en input.')
                try:
                    if stream is not None:
                        archivo = carpeta / 'entrada.csv'
                        restante = tamano
                        with archivo.open('xb') as f:
                            while restante:
                                bloque = stream.read(min(restante, 1024 * 1024))
                                if not bloque:
                                    raise ValueError('La carga quedó incompleta. Volvé a seleccionar el archivo y reintentá.')
                                f.write(bloque)
                                restante -= len(bloque)
                        # Se conserva la entrada anterior para poder auditar la corrección.
                        if entrada.exists():
                            with bloqueo(self.entorno / '.pipeline.lock'):
                                if self.metadata()['esperado'] != mes:
                                    raise ValueError('El mes cambió durante la carga. Actualizá la pantalla.')
                                os.replace(entrada, carpeta / 'entrada_reemplazada.csv')
                                recibo = entrada.with_suffix('.recepcion.json')
                                if recibo.exists():
                                    os.replace(recibo, carpeta / 'recepcion_reemplazada.json')
                    job['estado'] = 'ejecutando'
                    guardar(carpeta / 'trabajo.json', job)
                    cmd = [sys.executable, '-u', str(REPO / 'scripts/interfaz_worker.py'),
                           '--entorno', str(self.entorno), '--trabajo', str(carpeta)]
                    env = {**os.environ, 'PROD_HILOS': os.environ.get('PROD_HILOS', '8')}
                    with (carpeta / 'tecnico.log').open('w') as log:
                        opciones = (
                            {"creationflags": subprocess.CREATE_NO_WINDOW}
                            if os.name == "nt" else
                            {"pass_fds": (lock.fileno(),), "start_new_session": True}
                        )
                        proceso = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT, **opciones)
                    if os.name == "nt":
                        lock.worker_windows = proceso
                    else:
                        threading.Thread(target=proceso.wait, daemon=True).start()
                except Exception as e:
                    guardar(carpeta / 'resultado.json', dict(estado='error', error=str(e),
                            tiempo_total_s=round(time.time() - inicio, 3)))
                    raise
                return {'id': id_}

    def artefacto(self, ruta):
        partes = ruta.strip('/').split('/')
        if len(partes) == 3 and partes[0] == 'resultados' and re.fullmatch('[a-f0-9]{32}', partes[1]):
            carpeta = self.raiz / partes[1]
            fin = leer(carpeta / 'resultado.json', {})
            if fin.get('estado') != 'completo':
                return None
            mes = leer(carpeta / 'trabajo.json')['mes']
            permitidos = {'reporte_produccion.html', 'tiempos.js', f'churn_{mes}.csv'}
            if partes[2] in permitidos:
                return carpeta / 'salidas' / partes[2]
        if len(partes) == 2 and partes[0] == 'ultimo' and not ocupado(self.lock):
            mes = self.metadata()['ultimo']
            if partes[1] in {'reporte_produccion.html', 'tiempos.js', f'churn_{mes}.csv'}:
                return self.entorno / 'output' / partes[1]
        return None


class Servidor(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, direccion, controlador):
        self.controlador = controlador
        self.token = secrets.token_urlsafe(32)
        super().__init__(direccion, Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def permitido(self, escritura=False):
        host = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != host:
            return False
        if self.headers.get('Origin') not in (None, f'http://{host}'):
            return False
        if self.headers.get('Sec-Fetch-Site') == 'cross-site':
            return False
        return not escritura or secrets.compare_digest(self.headers.get('X-Pipeline-Token', ''), self.server.token)

    def responder(self, code, data, tipo='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', tipo)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.permitido():
            return self.responder(403, {'error': 'Acceso permitido solo desde esta pantalla local.'})
        ruta = urlsplit(self.path).path
        if ruta == '/':
            html = (REPO / 'src/interfaz.html').read_text(encoding='utf-8').replace('__TOKEN__', self.server.token)
            return self.responder(200, html.encode(), 'text/html; charset=utf-8')
        if ruta == '/api/estado':
            if not self.permitido(True):
                return self.responder(403, {'error': 'Actualizá la pantalla para renovar la conexión.'})
            return self.responder(200, self.server.controlador.estado())
        archivo = self.server.controlador.artefacto(ruta)
        if archivo and archivo.is_file():
            tipo = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.csv': 'text/csv; charset=utf-8'}[archivo.suffix]
            self.send_response(200)
            self.send_header('Content-Type', tipo)
            self.send_header('Content-Length', str(archivo.stat().st_size))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if archivo.suffix == '.csv':
                self.send_header('Content-Disposition', f'attachment; filename="{archivo.name}"')
            self.end_headers()
            with archivo.open('rb') as f:
                shutil.copyfileobj(f, self.wfile)
            return
        return self.responder(404, {'error': 'Archivo no disponible.'})

    def do_POST(self):
        if not self.permitido(True):
            return self.responder(403, {'error': 'Solicitud no autorizada. Volvé a abrir la pantalla local.'})
        url = urlsplit(self.path)
        if url.path not in ('/api/iniciar', '/api/reintentar'):
            return self.responder(404, {'error': 'Acción desconocida.'})
        qs = parse_qs(url.query)
        try:
            mes = qs.get('mes', [''])[0]
            if self.headers.get('Transfer-Encoding'):
                raise ValueError('La carga necesita informar el tamaño completo del archivo.')
            tamano = int(self.headers.get('Content-Length', '0'))
            if url.path == '/api/iniciar' and not 0 < tamano <= 2 * 1024 ** 3:
                raise ValueError('El CSV debe tener contenido y ocupar como máximo 2 GB.')
            self.connection.settimeout(60)
            result = self.server.controlador.iniciar(mes, self.rfile if url.path == '/api/iniciar' else None,
                        tamano, qs.get('reemplazar') == ['1'])
            return self.responder(202, result)
        except (ValueError, OSError) as e:
            return self.responder(409, {'error': str(e)})


def servir(entorno, puerto=8767, abrir=False):
    controlador = Controlador(entorno)
    with bloqueo(controlador.raiz / 'servidor.lock'):
        with Servidor(('127.0.0.1', puerto), controlador) as server:
            print(f'Pipeline local: http://127.0.0.1:{server.server_port}', flush=True)
            print(f'Entorno: {controlador.entorno}', flush=True)
            print('Dejá esta terminal abierta. Cerrar la pestaña no cancela una ejecución.', flush=True)
            if abrir:
                import webbrowser
                webbrowser.open(f'http://127.0.0.1:{server.server_port}')
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print('\nPantalla cerrada. Una ejecución ya iniciada continúa en segundo plano.')
