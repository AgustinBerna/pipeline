# Pipeline productivo — entrega de mejoras

**La pantalla de carga y seguimiento ya funciona.** Última prueba completa desde el navegador: **8 min 16 s** para julio, con reentrenamiento de M3 y auxiliares; cumple los 15 minutos. El benchmark previo por comando de nueve meses dio 3 min 27 s–3 min 59 s. La carpeta de junio sigue lista para recibir julio del profesor. Cambios de interfaz en la rama `codex/interfaz-pipeline`.

## Empezar por acá

- [Tiempos exactos y cómo repetirlos](docs/BENCHMARK.md).
- [Qué quedó hecho y qué falta](docs/ESTADO_ENTREGA.md).
- [Operación y recuperación ante errores](docs/OPERACION.md).
- [Pruebas realizadas](docs/VALIDACION.md).
- [Alertas y ejemplos](docs/ALERTAS.md).
- [Ejemplo del dashboard rehecho por público](docs/DASHBOARD.md).
- [Pantalla para cargar el CSV y ver el avance](docs/PROPUESTA_INTERFAZ.md).

## Resultados guardados en esta computadora

Estos enlaces funcionan en la copia local de la entrega. Los datos, modelos y reportes no se publican en GitHub; en un clon nuevo se generan con los comandos del benchmark.

- [Reporte real hasta junio, preparado para la clase](benchmark_completo/output/reporte_produccion.html).
- [Reporte real de la prueba hasta septiembre](benchmark_completo_clase/output/reporte_produccion.html): entorno independiente; no modifica el checkpoint de junio.
- [Demo sintética y ejemplos de recuperación](demo/output/reporte_produccion.html).

## Cargar el CSV del profesor

Hacer doble clic en **`Abrir pipeline.command`** para seleccionar el CSV y seguir el avance en el navegador. Usa el estado local hasta junio y mantiene los cuatro hilos. Dejar la terminal abierta.

También se puede operar por comando, desde esta carpeta:

```bash
PROD_HILOS=4 .venv/bin/python scripts/operar_csv.py \
  --entorno benchmark_completo --mes 202007 --archivo /ruta/202007.csv
```

Después continuar con agosto y septiembre, en orden. El resultado queda en `benchmark_completo/output/`. No usar los modelos de `demo/` ni de `validacion_local/` para la entrega.

## Dónde está cada cosa

| Carpeta | Contenido |
| --- | --- |
| `main.py`, `config.py`, `src/` | Pipeline, modelos, controles y dashboard. |
| `docs/` | Guías y evidencia agregada que se incluyen en GitHub. |
| `scripts/`, `tests/` | Comandos reproducibles y pruebas. |
| `datos/` | Dataset local, fuera de Git. |
| `benchmark_completo/` | Cartera completa, modelos e historia hasta junio; listo para julio. |
| `benchmark_completo_clase/` | Prueba independiente de julio–septiembre y capturas. |
| `benchmark_completo_interfaz/` | Prueba real desde la pantalla, julio completo en 8 min 16 s. |
| `demo/`, `validacion_local*/` | Pruebas sintéticas y con muestra, separadas. |
| `contexto/` | Comentarios, logs, mensaje para el equipo y notas para retomar; local. |

## Recrear el entorno de código

En macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
PROD_HILOS=4 .venv/bin/python -m pytest -q
```

El entorno local ya preparado usa `uv` y no incluye `pip`; no necesita reinstalarse. La nueva versión de estado requiere inicializar desde 2019 si se parte de un clon vacío. La preparación ya está hecha en `benchmark_completo/` en esta computadora.

La exclusión por importancia sigue en observación. Se incorporó el resultado de Optuna que respalda la procedencia del peso 1,3952. El equipo incorporó ablaciones de targets y del peso 3×. Sigue pendiente el contraste aislado 1× contra 1,3952×, además del código/corte de IPC; ver [decisiones de modelado](docs/EVIDENCIA.md). La interfaz de carga está implementada; ver su guía de uso.
