# Validación de la entrega

## Pruebas automáticas

**38 pruebas aprobadas en 9,84 s** en la verificación previa a la PR, con Python 3.11.8 y las dependencias de `requirements-lock.txt`. Se ejecutaron antes de las mediciones mensuales para no competir con el benchmark.

Cubren entradas inválidas, reemplazo de clientes aun con igual número de filas, madurez causal del target, exclusión de meses dañados, regla de importancia en observación/activa, secuencia mensual, integridad del CSV, recuperación de publicación interrumpida, fallas de M3 o de un auxiliar, presupuesto agotado, comparación al mismo cupo, congelado inmutable, medición desde copia, agrupación de alertas, separación de ejemplos y escape de HTML.

Las pruebas de integración usan LightGBM real y datos sintéticos con parámetros reducidos. Verifican comportamiento y recuperación; los tiempos productivos se midieron por separado con cartera completa y parámetros originales.

El comando `operar_csv.py` también se verificó con llamadas simuladas: rechaza un entorno sin inicializar, usa las rutas del entorno elegido, recibe un CSV nuevo y permite reintentar una entrada ya recibida sin volver a copiarla.

## Cartera completa

Se preparó la base con las doce fotos de 2019, usando etiquetas iniciales hasta octubre. Luego se procesaron nueve CSV completos de enero–septiembre de 2020. No se muestrearon IDs ni se cambiaron parámetros para esta medición. Cada mes corrió en un proceso nuevo con cuatro hilos.

- Entre 142.929 y 157.519 clientes por mes.
- Reentrenamiento efectivo de M3 y ambos auxiliares en los nueve meses; ninguna recuperación por fallas.
- CSV y HTML publicados, cupos y scores validados, comparador congelado intacto.
- Máximo de recepción completa: **3 min 59 s**. Inicialización única: 14 min 15 s.
- Junio: 47 variables rotas; corregido para scoring y excluido del entrenamiento de M3 y auxiliares en agosto.
- Checkpoint de junio preservado, listo para julio; julio–septiembre se probaron en una copia independiente.
- Código de modelos y pipeline verificado con las huellas de la corrida.

Los tiempos exactos, el equipo, los comandos y las métricas agregadas están en [el benchmark](BENCHMARK.md). No se usaron resultados de 2020 para elegir target, hiperparámetros ni cambiar la estrategia oficial.

## Dashboard en navegador

Se verificaron la demo sintética, la muestra real y el reporte final con cartera completa en Chrome, escritorio de 1365 px y móvil de 390 px. Cuatro solapas, filtros de alertas y ejemplos, selector de mes, detalle de drift, mapa de calor, métricas, navegación por teclado y estados sin historial, con falla y con exceso de tiempo. Sin errores de JavaScript, ejecución de HTML de diagnósticos ni desborde horizontal.

El HTML, CSS, JavaScript y SVG funcionan localmente. Conservar `tiempos.js` junto al HTML. El reporte contiene agregados; la cartera individual queda en los CSV locales. Las capturas de la corrida completa están en `benchmark_completo_clase/verificacion_visual/`, fuera de Git.

## Pruebas anteriores conservadas

`demo/` usa datos sintéticos, incluido un fallo simulado de entrenamiento. `validacion_local/` usa una muestra reproducible por ID (módulo 31), de enero–agosto, con 4.586–5.008 clientes/mes. `validacion_local_recepcion/` probó septiembre de esa muestra en 21,411 s desde recepción. Esos tiempos no se usan como evidencia de escala completa; se conservan separados para diagnóstico.

## Evidencia adicional, 30 de noviembre de 2026

Se incorporó `bo_resultados.json`, sin cambios respecto del archivo compartido. Sus nueve parámetros LightGBM para M3, rondas, decaimiento, peso BAJA+2 y fracción inicial coinciden exactamente con la configuración vigente. Se añadió una captura del dashboard de cartera completa, ya revisado en navegador. Esta actualización modifica documentación y evidencia; conserva el código y los modelos de la medición anterior.

## Pendientes

- Comparación controlada de targets y del efecto aislado del peso; el JSON de Optuna ya respalda la procedencia de 1,3952. Verificar el código/cortes de la búsqueda y del resumen IPC encontrado.
- Validar en 2019 el umbral que activaría la exclusión por importancia; hoy permanece en observación.
- La pantalla de carga y progreso es una propuesta, todavía sin implementar.

AUC adversarial y calibración son ampliaciones opcionales. Los warnings de pandas observados al copiar frames fragmentados y leer columnas de motivos con valores vacíos no impidieron la validación ni la publicación; se conservan en los logs, sin ocultarlos.

## Guía visual del pipeline

Se verificó en navegador la nueva explicación de Detalle técnico: diagrama de seis pasos a 1365 px y tarjetas equivalentes a 390 px, sin desborde horizontal ni errores de JavaScript. Se comprobó la apertura del detalle de modelos y etiquetas. La prueba existente de generación y escape del reporte pasó (1 prueba, 1,33 s). Se regeneraron los reportes de los dos entornos reales y el HTML portátil, verificando que modelos, historial y estado permanecen intactos. El benchmark de tiempos anterior corresponde al código registrado en su evidencia; este cambio solo agrega contenido al reporte y no vuelve a medir el pipeline completo.
