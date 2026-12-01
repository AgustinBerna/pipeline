# Pantalla local para operar el pipeline

Implementada: permite seleccionar el CSV, pulsar **Iniciar pipeline**, seguir las etapas reales y abrir el dashboard interactivo o descargar la campaña al terminar. No requiere servicios nuevos ni dependencias adicionales de Python.

## Abrir en esta computadora

Hacer doble clic en `Abrir pipeline.command`, en la carpeta del proyecto. Abre el navegador y usa el entorno `benchmark_completo/`, preparado hasta junio. Dejar la terminal abierta para mantener disponible la pantalla.

También se puede iniciar desde una terminal:

```bash
PROD_HILOS=4 .venv/bin/python scripts/interfaz.py \
  --entorno benchmark_completo --puerto 8767 --abrir
```

La dirección es `http://127.0.0.1:8767`. El entorno debe estar inicializado: un CSV y un clon vacío no alcanzan. En otro equipo se instala el proyecto y se prepara la historia siguiendo el README.

## Uso en clase

1. Verificar el **entorno activo**, el **último mes confirmado** y el **mes esperado**.
2. Seleccionar el archivo `AAAAMM.csv` del profesor, sin clase. La pantalla rechaza meses salteados o ya confirmados.
3. Pulsar **Iniciar pipeline**. Se procesa la cartera completa con la configuración de producción y cuatro hilos mediante el lanzador.
4. Seguir la carga, validación, calidad/etiquetas, auxiliares, features/drift, M3, scoring, campaña y publicación. Cada paso cambia cuando el código llega a esa etapa; no se simula un porcentaje de ejecución. El porcentaje de carga corresponde a los bytes del archivo.
5. Cuando el proceso confirma la publicación, abrir **Ver dashboard aquí**, **Abrir en otra pestaña** o **Descargar campaña CSV**. Las cuatro solapas del dashboard siguen funcionando.
6. Continuar con el siguiente mes, sin reinicializar los modelos.

El reloj incluye recepción HTTP, carga local, arranque de Python, procesamiento, publicación y preparación de los entregables web. El límite es 900 segundos; la pantalla informa si se supera, no fuerza un mensaje de éxito por estar dentro del tiempo. El reporte guarda además la medición del propio pipeline.

## Si algo falla

- Si la carga se interrumpe, no se inicia el pipeline con un CSV parcial. Seleccionar el archivo nuevamente.
- Si falla el mes, la pantalla identifica la etapa y muestra la causa. El mes no se presenta como completado; se conservan los modelos y las salidas anteriores mediante la transacción existente.
- **Reintentar CSV recibido** reutiliza la entrada pendiente después de resolver la causa. El reloj de la pantalla mide este intento; el pipeline también conserva el tiempo desde la recepción original, que incluye la espera y puede agotar el presupuesto de reentrenamiento.
- Si el CSV era incorrecto, seleccionar el corregido y pulsar **Reemplazar e iniciar**. Se archiva una copia del anterior antes de reemplazarlo; nunca se reemplaza un mes confirmado.
- Si no se puede actualizar un modelo, se explica qué modelo válido se recuperó y que la campaña puede continuar. Revisar la advertencia antes del próximo mes.
- Una vez recibida la carga, cerrar o recargar la pestaña no cancela el proceso. Si se reinicia el servidor, los eventos y resultados se leen del disco; el worker conserva su bloqueo mientras corre. Si un proceso muere sin registrar el resultado, se informa la interrupción y se indica revisar el último mes confirmado.
- Si la publicación del pipeline terminó pero falló preparar la copia para la web, la pantalla informa que el mes ya está confirmado. Abrir el último reporte; no reprocesar ese mes.

## Cómo está conectado

`src/progreso.py` emite eventos opcionales desde las etapas de `main.py`; la operación por comando sigue funcionando. `scripts/interfaz_worker.py` ejecuta el mismo flujo en un proceso Python independiente por mes. `src/interfaz.py` recibe el archivo en bloques de 1 MB, mantiene un bloqueo exclusivo y sirve la pantalla. La interfaz consulta el estado cada segundo.

El servidor escucha solo en `127.0.0.1`, verifica origen y token de las acciones y no lista carpetas del proyecto. Expone la pantalla, el estado y los entregables permitidos. Los eventos, logs, entradas reemplazadas y copias de los entregables quedan en `<entorno>/.interfaz/`, fuera de Git. No se suben datos a GitHub ni a la nube. Cada corrida guarda su propio reporte para que el enlace no cambie al procesar otro mes.

Compatible con el entorno local macOS/Linux del pipeline; no se declara soporte nativo para Windows. El tamaño de carga máximo es 2 GB. No correr el comando de procesamiento simultáneamente con la pantalla sobre el mismo entorno.

## Validación

La prueba de cartera completa usa `benchmark_completo_interfaz/`, una copia independiente del estado hasta junio. El entorno `benchmark_completo/` se conserva para recibir julio en clase. La evidencia agregada y el tiempo de la ejecución web están en `docs/evidencia/interfaz.json`.

Resultado medido: **8 min 16 s**, con 154.772 clientes, 4.279 contactos y reentrenamiento completo de los tres modelos, sin recuperación por fallas. Pasaron 47 pruebas. La descarga y las cuatro solapas del dashboard se verificaron en navegador. La carpeta reservada para clase conserva sus 86 archivos de estado y salida sin cambios.

Captura real del resultado y las nueve etapas completadas (recortada al panel de ejecución):

![Ejecución real de julio completada en 8 minutos 16 segundos](imagenes/interfaz-resultado.jpg)
