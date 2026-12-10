# Validación de la entrega

## Correcciones del 10 de diciembre de 2026

**65 pruebas aprobadas** sobre main 2a20561 más las correcciones operativas. Las nuevas regresiones cubren reposo y retroceso del reloj, publicación fuera del límite, M4 fallido con drift nuevo, scores inválidos, continuidad de M3, ausencia de respaldo M4, rollback al guardar y copia de clase independiente. La prueba HTTP se ejecutó con permiso para abrir un puerto local.

Se verificaron las cuatro solapas del dashboard y la pantalla con junio confirmado y julio esperado. En un reporte sintético se comprobó que, al fallar M4 con drift nuevo en `mcuentas_saldo`, el panel distingue la variable detectada del esquema anterior conservado y la alerta identifica el corte 201910. Marzo muestra 3.355,2 s y una alerta crítica de exceso, conservando los registros originales. El lock coincide con el entorno instalado, incluido UMAP y sus dependencias. Julio completo se publicó en 691,758 s con ocho hilos y UMAP: 154.772 clientes, 4.803 contactos, probabilidades y contactos idénticos al ensayo con cuatro hilos, congelado intacto y ninguna recuperación. Ver [benchmark vigente](BENCHMARK.md) para condiciones y límites.

Lo siguiente conserva las verificaciones históricas y su alcance; sus tiempos no representan M5 actual.


## Pruebas automáticas

**47 pruebas aprobadas en 20,03 s** al cerrar la interfaz, con Python 3.11.8 y las dependencias de `requirements-lock.txt`. Se ejecutaron después de terminar la medición web para no competir con ella. La validación anterior tenía 38 pruebas aprobadas en 9,84 s.

Cubren entradas inválidas, reemplazo de clientes aun con igual número de filas, madurez causal del target, exclusión de meses dañados, regla de importancia en observación/activa, secuencia mensual, integridad del CSV, recuperación de publicación interrumpida, fallas de M3 o de un auxiliar, presupuesto agotado, comparación al mismo cupo, congelado inmutable, medición desde copia, agrupación de alertas, separación de ejemplos y escape de HTML.

Las pruebas de integración usan LightGBM real y datos sintéticos con parámetros reducidos. Verifican comportamiento y recuperación; los tiempos productivos se midieron por separado con cartera completa y parámetros originales.

El comando `operar_csv.py` también se verificó con llamadas simuladas: rechaza un entorno sin inicializar, usa las rutas del entorno elegido, recibe un CSV nuevo y permite reintentar una entrada ya recibida sin volver a copiarla.

## Cartera completa

Se preparó la base con las doce fotos de 2019, usando etiquetas iniciales hasta octubre. Luego se procesaron nueve CSV completos de enero–septiembre de 2020. No se muestrearon IDs ni se cambiaron parámetros para esta medición. Cada mes corrió en un proceso nuevo con cuatro hilos.

- Entre 142.929 y 157.519 clientes por mes.
- Reentrenamiento efectivo de M3 y ambos auxiliares en los nueve meses; ninguna recuperación por fallas.
- CSV y HTML publicados, cupos y scores validados, comparador congelado intacto.
- Máximo de la corrida anterior por comando: **3 min 59 s**. Prueba posterior desde la interfaz: **8 min 16 s**, detallada abajo. Inicialización única: 14 min 15 s.
- Junio: 47 variables rotas; corregido para scoring y excluido del entrenamiento de M3 y auxiliares en agosto.
- Checkpoint de junio preservado, listo para julio; julio–septiembre se probaron en una copia independiente.
- Código de modelos y pipeline verificado con las huellas de la corrida.

Los tiempos exactos, el equipo, los comandos y las métricas agregadas están en [el benchmark](BENCHMARK.md). Este benchmark ejecutó una configuración fija. El origen de las decisiones de selección se analiza por separado en [REVISION_CODIGO.md](REVISION_CODIGO.md).

## Dashboard en navegador

Se verificaron la demo sintética, la muestra real y el reporte final con cartera completa en Chrome, escritorio de 1365 px y móvil de 390 px. Cuatro solapas, filtros de alertas y ejemplos, selector de mes, detalle de drift, mapa de calor, métricas, navegación por teclado y estados sin historial, con falla y con exceso de tiempo. Sin errores de JavaScript, ejecución de HTML de diagnósticos ni desborde horizontal.

El HTML, CSS, JavaScript y SVG funcionan localmente. Conservar `tiempos.js` junto al HTML. El reporte contiene agregados; la cartera individual queda en los CSV locales. Las capturas de la corrida completa están en `benchmark_completo_clase/verificacion_visual/`, fuera de Git.

## Pruebas anteriores conservadas

`demo/` usa datos sintéticos, incluido un fallo simulado de entrenamiento. `validacion_local/` usa una muestra reproducible por ID (módulo 31), de enero–agosto, con 4.586–5.008 clientes/mes. `validacion_local_recepcion/` probó septiembre de esa muestra en 21,411 s desde recepción. Esos tiempos no se usan como evidencia de escala completa; se conservan separados para diagnóstico.

## Evidencia adicional, 30 de noviembre de 2026

Se incorporó `bo_resultados.json`, sin cambios respecto del archivo compartido. Sus nueve parámetros LightGBM para M3, rondas, decaimiento, peso BAJA+2 y fracción inicial coinciden exactamente con la configuración vigente. Se añadió una captura del dashboard de cartera completa, ya revisado en navegador. Esta actualización modifica documentación y evidencia; conserva el código y los modelos de la medición anterior.

## Pendientes

- Contraste aislado entre peso 1× y 1,3952×, resultado del target exclusivo en Nivel 1 y código/cortes de la búsqueda e IPC. Las ablaciones de M3 y peso 3× ya incorporadas se describen en [EVIDENCIA.md](EVIDENCIA.md).
- Validar en 2019 el umbral que activaría la exclusión por importancia; hoy permanece en observación.

AUC adversarial y calibración son ampliaciones opcionales. Los warnings de pandas observados al copiar frames fragmentados y leer columnas de motivos con valores vacíos no impidieron la validación ni la publicación; se conservan en los logs, sin ocultarlos.

## Guía visual del pipeline

Se verificó en navegador la nueva explicación de Detalle técnico: diagrama de seis pasos a 1365 px y tarjetas equivalentes a 390 px, sin desborde horizontal ni errores de JavaScript. Se comprobó la apertura del detalle de modelos y etiquetas. La prueba existente de generación y escape del reporte pasó (1 prueba, 1,33 s). Se regeneraron los reportes de los dos entornos reales y el HTML portátil, verificando que modelos, historial y estado permanecen intactos. El benchmark de tiempos anterior corresponde al código registrado en su evidencia; este cambio solo agrega contenido al reporte y no vuelve a medir el pipeline completo.

## Interfaz de ejecución, 30 de noviembre de 2026

Nueve pruebas nuevas cubren eventos de etapas reales, rollback, aviso de recuperación de M3, orden y concurrencia, carga interrumpida, fallo de un proceso hijo y liberación del bloqueo, recuperación del estado, acceso HTTP y rutas permitidas, publicación solo al confirmar, medición desde recepción y reemplazo explícito con archivo anterior conservado.

Se subió el CSV completo de julio con el selector del navegador, se pulsó Iniciar y se recargó la página durante el entrenamiento. Terminó en **496,153 s**, con 154.772 clientes, 4.279 contactos, M3 y auxiliares entrenados hasta mayo, sin recuperación por fallas. CSV y HTML validados; el CSV descargado tiene la misma huella que el generado. Se probaron las cuatro solapas del reporte embebido y no se observaron errores JavaScript.

La prueba usó una copia independiente del estado de junio. Los 86 archivos de estado y salida del entorno de clase mantienen su SHA-256; la pantalla de clase muestra junio confirmado y julio esperado. [Evidencia agregada](evidencia/interfaz.json). La variación respecto del benchmark anterior se documenta sin atribuirle una causa no medida.
