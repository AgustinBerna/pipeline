# Operación y recuperación

## Primera ejecución de esta versión

Esta versión agrega un comparador congelado completo y usa `version_estado=2`. Se debe inicializar en una carpeta nueva con las doce fotos de 2019. No convierte silenciosamente un estado anterior ni usa un M3 ya recalibrado como si estuviera congelado desde 2019.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
PROD_HILOS=8 python main.py entrenar_base --dataset /ruta/competencia_02_crudo.csv.gz
```

La inicialización no es la corrida mensual. No tiene el presupuesto de 900 segundos. Se rechaza reinicializar un estado existente. Conservar los checkpoints anteriores si se necesita repetir un experimento.

## Recibir y procesar

```bash
PROD_HILOS=8 python main.py recibir 202001 --archivo /ruta/202001.csv
```

`recibir` registra el inicio de copia, copia a un temporal, publica el input completo y ejecuta el mes. La medición final incluye copia, espera, lectura, controles, cierre de T−2, entrenamiento, scoring, explicaciones, CSV, HTML y publicación. Queda en `output/tiempos.json` y se carga en el dashboard con `tiempos.js`. Conservar ese archivo junto al HTML.

Para archivos que ya están en `input/`:

```bash
python main.py procesar 202001
python main.py procesar_pendientes
```

En ese caso se mide desde el inicio del comando, salvo que exista una recepción registrada válida. No se supone que el mtime del archivo sea su hora de llegada. El dashboard informa desde dónde se midió. `CORTAR_ENTRENAMIENTO_POR_TIEMPO=False` mantiene el entrenamiento sin interrupción por presupuesto. Solo si se activa esa opción se reservan 120 segundos para la salida. Ninguna de las dos configuraciones garantiza por sí sola terminar en 15 minutos. El tiempo final usa el máximo del reloj monotónico y el de pared para contar suspensiones; un adelanto manual del reloj puede sobreestimarlo.

## Controles y acciones

| Situación | Acción |
| --- | --- |
| ID nulo, fraccionario, duplicado o foto de otro mes | Rechaza el archivo sin omitir filas silenciosamente. |
| Desaparece más del 10% del padrón anterior | Bloquea antes de reconstruir bajas, incluso si entran otros IDs y el volumen total no cambia. Revisar la extracción. |
| Variables faltantes/rotas | Las pasa a NaN, indica la acción y conserva el esquema para scorear. |
| Más de 15 variables rotas | Excluye el mes del entrenamiento de M3 y ambos auxiliares. |
| Importancia directa afectada >20% | Alerta en observación. La exclusión por importancia se activa solo al configurar un umbral validado en 2019. |
| Mes fuera de secuencia | Indica cuál es el próximo mes esperado. No permite saltos. |
| Mes confirmado repetido | No vuelve a procesarlo. `--forzar` no permite utilizar modelos futuros sobre meses anteriores. |
| Falla o presupuesto agotado al entrenar M3 | Usa el último M3 válido y registra la recuperación. |
| Falla el entrenamiento o validación de M4 | Conserva el último M4 válido con sus propias variables; si no existe, usa M3. Registra el corte y esquema efectivos. |
| Falla al guardar un modelo | Revierte todo el intento, incluidos modelos ya escritos en el staging. No se trata como una recuperación de entrenamiento. |
| Falla una rama auxiliar | Recupera el último par de auxiliares válido; no mezcla una rama nueva con otra fallida. |
| Score, clientes o cupo inválidos en el CSV | Revierte el intento. Valida antes de escribir y después de leer el CSV generado. |
| Falla el CSV o el reporte | Conserva el estado anterior y permite repetir el comando. Registra el fallo por separado. |
| Entrada modificada durante la ejecución | Rechaza el intento. Se necesita una copia estable. |
| Tiempo total >900 s | Conserva las salidas válidas, registra el exceso y lo muestra como alerta. |

El umbral del 10% es un control operativo conservador, no una certificación de integridad de la extracción. Puede bloquear cambios legítimos grandes y no detecta todas las omisiones pequeñas. Verificar contra el padrón esperado del proveedor cuando exista esa información. No reemplazarlo por un permiso general para ignorar faltantes.

## Cómo se confirma una corrida

Se toma un lock de proceso en `.pipeline.lock`. El estado y las salidas se preparan en `.pipeline-transaccion/` con archivos compartidos mediante hardlinks; todas las escrituras sobre artefactos del pipeline reemplazan archivos completos. Eso evita copiar el histórico completo cada mes.

Solo después de validar campaña y reportes se publica el estado. Un journal permite restaurar los dos directorios anteriores si el proceso se interrumpe durante la publicación. La recuperación se hace automáticamente bajo el lock al iniciar el siguiente comando. No borrar el journal ni editar archivos dentro del staging. El código usa `fcntl` en macOS/Linux y `msvcrt` en Windows; intenta hardlinks y copia si no están disponibles. La verificación de esta entrega se hizo en macOS con disco local. No se certificaron Windows, carpetas sincronizadas ni filesystems remotos.

La publicación de dos directorios no es una operación indivisible para un lector externo. El lock serializa los comandos y el journal recupera interrupciones; consumir la campaña cuando el comando informa `COMPLETO`. El tiempo final se toma después de publicar CSV y HTML, antes de escribir la recepción de finalización.

Si se interrumpe el proceso después de recibir el CSV, reintentar con `procesar <mes>`; `recibir` no sobrescribe una entrada existente. Si el archivo era incorrecto, conservarlo para diagnóstico y corregir o retirar explícitamente la entrada antes de recibir el reemplazo. Si falla el reporte de error, `estado/eventos.json` conserva el evento y el HTML anterior se mantiene. Revisar también el mensaje de la terminal. No hay notificaciones por correo o Slack.

## Modelos y comparación

- **Oficial:** M5 combina 60% M3 actualizable y 40% M4. Los auxiliares de M3 de 6 y 3 meses también se actualizan. Se guardan las probabilidades de M3 y M4 para compararlas al mismo cupo. `--modo score` conserva M3/M4 en esa ejecución; no convierte la estrategia en el comparador congelado, porque los auxiliares siguen su flujo mensual.
- **Congelado 2019:** copia inmutable del M3 inicial y de las dos ramas auxiliares entrenadas al corte de diciembre de 2019, con targets hasta octubre. Sus nuevas señales se guardan en `nivel1_congelado/`. Recibe fotos nuevas, pero no reentrena ninguno de los tres modelos.

Las señales anteriores a producción son las mismas predicciones OOT guardadas en la inicialización. No se recalculan con un modelo posterior. Desde enero, cada estrategia tiene su propia trayectoria de señales. La comparación usa los mismos clientes y exactamente el cupo oficial de cada mes. Los auxiliares son componentes internos; el comparador congelado sí produce un ranking alternativo completo.

El score congelado no cambia la recomendación oficial. No se selecciona automáticamente el ganador con resultados futuros.

## Artefactos

- `output/churn_AAAAMM.csv`: campaña, una fila por cliente.
- `output/reporte_produccion.html` y `output/tiempos.js`: dashboard local.
- `output/reporte_acumulado.csv`: métricas acumuladas; tiempo hasta generación de reportes.
- `output/tiempos.json`: tiempo completo hasta publicación y origen de medición.
- `estado/historial.json`: controles, decisiones, cuotas y métricas por mes.
- `estado/eventos.json`: intentos fallidos, aun cuando no se confirma el mes.
- `estado/congelado/`: M3 y auxiliares iniciales inmutables.
- `estado/modelos/` y `estado/nivel1_modelos/`: últimos modelos oficiales válidos.

Las cifras de ganancia son la evaluación retrospectiva definida por la consigna. No son ingresos observados ni demuestran el efecto de contactar al cliente.

## Operar un entorno preparado en otra carpeta

El benchmark conserva un entorno independiente, con historia, modelos y salidas. Para recibir el siguiente CSV allí, sin cambiar `config.py`:

```bash
PROD_HILOS=8 .venv/bin/python scripts/operar_csv.py \
  --entorno entorno_clase --mes 202007 --archivo /ruta/202007.csv
```

Este comando recalibra por defecto y conserva los parámetros y semillas de producción. El CSV debe ser una foto completa del mes siguiente al último confirmado. `entorno_clase` es un artefacto local: no se descarga al clonar el repositorio; se genera con el benchmark o se prepara antes de clase.

Si el archivo ya se recibió y quedó pendiente tras una interrupción, omitir `--archivo`:

```bash
PROD_HILOS=8 .venv/bin/python scripts/operar_csv.py \
  --entorno entorno_clase --mes 202007
```

Las salidas quedan en `entorno_clase/output/`. Abrir `reporte_produccion.html` y conservarlo junto a `tiempos.js`; el archivo de campaña es `churn_202007.csv`. Un CSV nuevo no reemplaza la historia y los modelos iniciales: hay que conservar toda la carpeta del entorno.

## Operación desde el navegador

La pantalla local permite cargar el CSV y seguir el mismo proceso con eventos reales. Abrir `Abrir pipeline.command` o ejecutar `PROD_HILOS=8 .venv/bin/python scripts/interfaz.py --entorno entorno_clase --puerto 8780 --abrir`. Ver [guía de uso, reintentos y recuperación](PROPUESTA_INTERFAZ.md). La carpeta del entorno se elige al iniciar el servidor y se muestra en la pantalla.

Para preparar la clase desde un checkpoint de junio, usar `scripts/preparar_clase.py`; ver [guía de arranque](../LEEME_PRIMERO.md). El dashboard conserva los registros de tiempo anteriores: ante diferencias, muestra el mayor como mínimo observado y no reemplaza los originales.
