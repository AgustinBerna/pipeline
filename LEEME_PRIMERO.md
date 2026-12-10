# Operar en clase

Abrir **`Abrir pipeline.command`** en macOS. Usa `entorno_clase/`, ocho hilos y el puerto 8780. Antes del primer CSV, comprobar en pantalla **Clase · julio–septiembre**, último confirmado **202006** y mes esperado **202007**. Dejar la terminal abierta.

Recibir julio, agosto y septiembre en orden. Cada mes se confirma después de publicar la campaña y el reporte. La implementación necesita continuidad para historia, etiquetas y controles.

## Preparar la copia de clase

Los modelos y datos son locales y no vienen al clonar GitHub. Crear una copia independiente de un checkpoint completo con enero–junio procesados:

```bash
.venv/bin/python scripts/preparar_clase.py --checkpoint /ruta/checkpoint_junio --destino entorno_clase
```

Valida los seis meses confirmados, fotos 201901–202006, cortes y archivos de modelos y campañas. Rechaza demos, muestras, meses posteriores, CSV posteriores a junio y destinos existentes. No reinicia un entorno usado.

En esta computadora se preparó `entorno_clase/` desde `contexto/desde-julio/`. `contexto/ensayo-correcciones/` es una copia para probar julio; el entorno de clase conserva junio. El reporte operativo está en `entorno_clase/output/reporte_produccion.html`; conservar `tiempos.js` junto al HTML. `docs/dashboard.html` es un ejemplo con fichas individuales simuladas.

## Alternativa por comando

```bash
PROD_HILOS=8 .venv/bin/python scripts/interfaz.py --entorno entorno_clase --puerto 8780 --abrir

# O recibir directamente un CSV, sin otra ejecución sobre el mismo entorno:
PROD_HILOS=8 .venv/bin/python scripts/operar_csv.py --entorno entorno_clase --mes 202007 --archivo /ruta/202007.csv
```

El lanzador acepta una carpeta como primer argumento y las variables `PIPELINE_ENTORNO`, `PIPELINE_PUERTO` y `PROD_HILOS`.

## Recrear Python

Entorno verificado: Python 3.11, macOS y ocho hilos LightGBM. El lock incluye UMAP y sus dependencias.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
PROD_HILOS=8 .venv/bin/python -m pytest -q
```

Ver [tiempos y alcance](docs/BENCHMARK.md), [recuperación](docs/OPERACION.md) y [revisión basada en código](docs/REVISION_CODIGO.md).
