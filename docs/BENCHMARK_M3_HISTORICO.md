> Archivo histórico: pruebas de noviembre de 2026 con M3 y auxiliares. Sus tiempos y rutas no describen el M5 actual. Ver [benchmark vigente](BENCHMARK.md).

# Benchmark con cartera completa

Corrida local del 2026-11-29 en Apple M4 Pro, 48 GiB de RAM, macOS, Python 3.11.8 y **4 hilos LightGBM**. Dependencias exactas en `requirements-lock.txt`.

## Prueba desde la interfaz, 30 de noviembre de 2026

Se seleccionó el CSV completo de **julio de 2020** en el navegador y se pulsó **Iniciar pipeline**. Resultado: **496,153 s (8 min 16 s)** para 154.772 clientes y 4.279 contactos, incluidos recepción, arranque, reentrenamiento completo de M3 y ambos auxiliares, scoring, CSV y dashboard. No se recuperaron modelos anteriores por fallas. Margen frente al límite: **6 min 44 s**.

La recepción y el arranque sumaron menos de 2 s; M3 ocupó **423,871 s**. Se verificaron las mismas huellas de configuración, modelos, stacking y features del benchmark previo. El tiempo mayor se concentró en el entrenamiento local: no se identificó una causa aislada ni se midió un efecto causal de batería, memoria o interfaz. No se necesita internet durante este recorrido con el entorno ya preparado.

La prueba corrió en `benchmark_completo_interfaz/`, una copia independiente. Las huellas de **86 archivos de estado y salida** del entorno reservado para clase siguen iguales; conserva junio como último mes confirmado. Se verificaron recarga durante la ejecución, cuatro solapas del dashboard y descarga del CSV idéntica al archivo generado.

**Las dos mediciones cumplen los 15 minutos en esta Mac. No hace falta crear un entorno en la nube con la configuración probada.** No se promete que todos los meses tarden menos de cuatro minutos: usar 8 min 16 s como la medición más reciente y repetir si cambian equipo o configuración. [Evidencia de la interfaz](evidencia/interfaz.json) y [guía de uso](PROPUESTA_INTERFAZ.md).

## Benchmark previo por comando, 29 de noviembre de 2026

Se procesaron **enero–septiembre de 2020**, sin muestrear clientes. En los nueve meses se reentrenaron M3 y ambos auxiliares con sus parámetros de producción; no hubo recuperación de modelos por fallas o tiempo agotado. El comparador congelado se mantuvo intacto.

| Mes | Clientes | Contactos | Llamada completa | Tiempo redondeado |
| --- | ---: | ---: | ---: | ---: |
| 202001 | 142.929 | 4.689 | 207,403 s | 3 min 27 s |
| 202002 | 146.184 | 4.796 | 223,041 s | 3 min 43 s |
| 202003 | 148.313 | 4.100 | 225,634 s | 3 min 46 s |
| 202004 | 148.831 | 3.346 | 224,953 s | 3 min 45 s |
| 202005 | 150.267 | 3.001 | 230,965 s | 3 min 51 s |
| 202006 | 152.712 | 3.433 | 231,893 s | 3 min 52 s |
| 202007 | 154.772 | 4.279 | 235,935 s | 3 min 56 s |
| 202008 | 156.234 | 3.537 | 235,407 s | 3 min 55 s |
| 202009 | 157.519 | 3.554 | 239,181 s | 3 min 59 s |

Máximo de esa corrida por comando: **3 min 59 s**; margen frente a 15 minutos: **11 min 01 s**. El rango observado fue 3 min 27 s–3 min 59 s. En esta Mac y con la configuración probada, no hace falta crear un entorno en la nube para cumplir el límite. Conservar el entorno preparado y los cuatro hilos. La medición corresponde a este equipo y a estos CSV; otro hardware requiere su propia prueba.

El reloj externo cubre toda la llamada a `cmd_recibir`, desde antes de copiar el archivo hasta que retorna con CSV y HTML publicados, validaciones y limpieza de la transacción incluidas. Los recibos del pipeline parten del inicio de copia y difieren solo por los últimos milisegundos de confirmación. Cada mes se ejecutó en un proceso Python nuevo. No se redujeron rondas, semillas, features ni parámetros para esta prueba. El submuestreo de negativos es el de producción: 20% en M3 y 15%/30% en los auxiliares.

## Preparación y checkpoint para la clase

- Inicialización única de 2019: **14 min 15 s** (855,371 s).
- Extracción inicial de los archivos: 51,167 s; fuera del recorrido mensual.
- Total de las dos ejecuciones de prueba, incluyendo sus preparativos: 50 min 16 s. No es el límite por CSV ni incluye la espera manual entre comandos.
- `benchmark_completo/` conserva el estado confirmado hasta **202006**, listo para recibir julio.
- `benchmark_completo_clase/` es una copia independiente que probó julio–septiembre. Se comprobaron las huellas del estado y las salidas originales: quedaron intactos.

No se vuelve a entrenar la base de 2019 al recibir cada CSV. Sí se reentrenan los modelos mensuales con etiquetas que ya pueden reconstruirse, conservando los hiperparámetros; no se ejecuta Optuna.

## Controles comprobados a escala completa

Todos los CSV y reportes se publicaron y pasaron la validación de clientes, scores, ranking y cupo. Junio detectó **47 variables rotas**, las corrigió para scoring y quedó excluido de entrenamiento. En agosto se verificó que junio no aparece en los meses de M3 ni de ninguno de los dos auxiliares. El código de modelos, controles y reporte conserva las mismas huellas durante toda la corrida.

Se evaluaron las campañas ya observables en la secuencia, con el mismo mes y cupo para oficial y congelado. No se usaron estos resultados para cambiar estrategias ni hiperparámetros. La última campaña evaluable es 202007; agosto y septiembre aún necesitan fotos posteriores para completar su evaluación.

## Repetir la prueba

Ejecutar en macOS/Linux, con el dataset disponible y destinos nuevos:

```bash
PROD_HILOS=4 .venv/bin/python scripts/benchmark_completo.py \
  --dataset datos/competencia_02_crudo.csv.gz --destino benchmark_completo

PROD_HILOS=4 .venv/bin/python scripts/benchmark_clase.py \
  --dataset datos/competencia_02_crudo.csv.gz --origen benchmark_completo \
  --destino benchmark_completo_clase --hasta 202009
```

Para el CSV del profesor, conservar el checkpoint de junio y usar:

```bash
PROD_HILOS=4 .venv/bin/python scripts/operar_csv.py \
  --entorno benchmark_completo --mes 202007 --archivo /ruta/202007.csv
```

Después continuar con agosto y septiembre, en orden. Los artefactos locales no se descargan al clonar GitHub: la copia local de esta entrega ya los conserva; otro equipo debe prepararlos. Ver [operación y recuperación](OPERACION.md).

La [evidencia agregada](evidencia/benchmark_completo.json) incluye tiempos exactos, cortes, hashes y métricas, sin IDs de clientes, datos crudos ni rutas personales. Los logs y modelos completos se mantienen localmente.
