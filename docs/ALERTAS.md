# Alertas: ejemplos y acciones

El dashboard separa los avisos registrados de este catálogo de 39 ejemplos. Hay 35 controles implementados (uno se informa solo en terminal), una regla condicional de la política auto y tres propuestas todavía sin activar.

Los umbrales corresponden a la configuración con la que se generó esta guía. Las alertas de calidad que afectan variables importantes pueden subir de Atención a Crítica. Una alerta crítica no significa siempre que se haya detenido la campaña.

## El ejemplo de M3 de la demo

En mayo de 2020 se simuló que se agotaba el tiempo reservado al entrenamiento. M3 no pudo actualizarse y se usó el último M3 válido, con corte de entrenamiento 202002. La campaña sí quedó generada. Ese modelo anterior no es necesariamente el comparador congelado de 2019. El evento simulado no demuestra que la ejecución total superara los 15 minutos; el tiempo total se controla por separado.

## Cómo leer un aviso

Cada aviso explica qué pasó, su efecto en la campaña, qué hizo automáticamente el sistema y qué revisar. El error original queda en un desplegable técnico. Si un intento falló y luego el mismo mes se completó, se identifica como antecedente recuperado. Los problemas de causa desconocida no se atribuyen a tiempo o memoria sin evidencia.

Los controles de un mes confirmado se agrupan por problema y severidad; se conserva el detalle de cada variable. No se fabrican incidentes para mostrar todos los ejemplos. Un fallo del propio reporte o un proceso concurrente puede dejar el aviso solo en terminal.

## Datos

### Falta una variable en el archivo

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: no llegó la columna de saldo.
- **Efecto en la campaña:** El modelo pierde información de esa variable; la campaña puede completarse con esa limitación.
- **Qué hace el sistema:** Trata la variable como dato faltante (NaN) para calcular los scores. No inventa valores.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Columna del esquema del modelo ausente.

### Una variable llegó casi vacía

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: 99% de los saldos están vacíos; antes era 10%.
- **Efecto en la campaña:** El modelo pierde información de esa variable; la campaña puede completarse con esa limitación.
- **Qué hace el sistema:** Trata la variable como dato faltante (NaN) para calcular los scores. No inventa valores.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Al menos 99% nulos y menos de 50% en referencia.

### Faltan muchos más valores que el mes anterior

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: datos vacíos pasan de 5% a 70% en un mes.
- **Efecto en la campaña:** El modelo pierde información de esa variable; la campaña puede completarse con esa limitación.
- **Qué hace el sistema:** Trata la variable como dato faltante (NaN) para calcular los scores. No inventa valores.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Aumento mayor a 50 puntos porcentuales.

### Una variable llegó casi toda en cero

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: los consumos figuran en cero para casi todos los clientes.
- **Efecto en la campaña:** El modelo pierde información de esa variable; la campaña puede completarse con esa limitación.
- **Qué hace el sistema:** Trata la variable como dato faltante (NaN) para calcular los scores. No inventa valores.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Al menos 99% ceros y menos de 50% en referencia.

### Todos los clientes tienen el mismo valor

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: todos tienen exactamente el mismo saldo, aunque antes variaba.
- **Efecto en la campaña:** El modelo pierde información de esa variable; la campaña puede completarse con esa limitación.
- **Qué hace el sistema:** Trata la variable como dato faltante (NaN) para calcular los scores. No inventa valores.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Desvío cero en una variable que variaba en referencia.

### Aumentaron los datos vacíos

**Estado:** Implementado. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: valores vacíos pasan de 10% a 45% respecto de la referencia.
- **Efecto en la campaña:** Puede haber menor calidad de información; este aviso solo no detiene la campaña.
- **Qué hace el sistema:** Mantiene los valores recibidos. Si se activa otro control de rotura, aplica su corrección.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Aumento mayor a 30 puntos porcentuales frente a referencia.

### Aumentaron los valores en cero

**Estado:** Implementado. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: cuentas con saldo cero pasan de 10% a 45%.
- **Efecto en la campaña:** Puede ser un cambio real o un problema de extracción; hace falta revisar el origen.
- **Qué hace el sistema:** Mantiene los valores si no cumplen una regla de rotura.
- **Qué revisar:** Revisar la extracción con el responsable del dato antes del próximo mes.
- **Cuándo aplica:** Aumento mayor a 30 puntos porcentuales frente a referencia.

### Cambió mucho la cantidad de clientes

**Estado:** Implementado. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: la cartera pasa de 100.000 a 140.000 clientes.
- **Efecto en la campaña:** El tamaño de campaña puede cambiar. El aviso de volumen no demuestra que falten clientes.
- **Qué hace el sistema:** Registra el cambio; otro control verifica por separado los clientes ausentes.
- **Qué revisar:** Confirmar altas, cambios de alcance y completitud de la extracción.
- **Cuándo aplica:** Variación mayor a 30% frente al mes anterior; 50% frente a referencia si no hay mes anterior.

### Llegaron columnas nuevas

**Estado:** Implementado. **Nivel base:** info.

- **Qué pasó:** Ejemplo: el CSV incorpora una variable de uso de la app.
- **Efecto en la campaña:** El modelo actual no aprovecha esa información.
- **Qué hace el sistema:** Ignora las columnas que no pertenecen al esquema del modelo.
- **Qué revisar:** Evaluar su utilidad en un experimento antes de incorporarlas.
- **Cuándo aplica:** Columna nueva fuera del esquema.

### Los datos dañados pesan mucho en el modelo

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: las variables rotas concentran 25% de la importancia directa de las variables base.
- **Efecto en la campaña:** Pocas variables dañadas también pueden afectar mucho al score. No mide la pérdida de ganancia.
- **Qué hace el sistema:** Registra el impacto. La exclusión por importancia solo se aplica si su umbral está activado.
- **Qué revisar:** Revisar las variables importantes y validar en 2019 el umbral antes de activarlo.
- **Cuándo aplica:** Aviso por encima de 20%; umbral de exclusión actual: en observación.

### Este mes no se usará para entrenar

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: junio llega con 47 variables rotas.
- **Efecto en la campaña:** Se puede generar su campaña, pero ese mes no alimentará futuros entrenamientos.
- **Qué hace el sistema:** Corrige las variables rotas para puntuar y excluye el mes de M3 y de los dos auxiliares.
- **Qué revisar:** Revisar el origen y confirmar qué meses quedaron excluidos.
- **Cuándo aplica:** Más de 15 variables rotas, exclusión manual o regla de importancia activa.

## Cambios en los datos

### Cambió la distribución de los scores

**Estado:** Implementado. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: PSI del score de 0,34.
- **Efecto en la campaña:** Hay una señal de cambio, pero no prueba que haya bajado la calidad del modelo.
- **Qué hace el sistema:** Registra la alerta. La decisión de actualizar depende de la política configurada y de los datos disponibles.
- **Qué revisar:** Mirar las variables afectadas y, cuando estén las bajas, comparar las métricas del mes.
- **Cuándo aplica:** PSI del score mayor a 0.25.

### Cambiaron datos que pesan en el modelo

**Estado:** Implementado. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: PSI ponderado de 0,18.
- **Efecto en la campaña:** Hay una señal de cambio, pero no prueba que haya bajado la calidad del modelo.
- **Qué hace el sistema:** Registra la alerta. La decisión de actualizar depende de la política configurada y de los datos disponibles.
- **Qué revisar:** Mirar las variables afectadas y, cuando estén las bajas, comparar las métricas del mes.
- **Cuándo aplica:** PSI ponderado mayor a 0.1.

### Cambiaron varias variables importantes

**Estado:** Implementado. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: cuatro variables del grupo más importante superan PSI 0,25.
- **Efecto en la campaña:** Hay una señal de cambio, pero no prueba que haya bajado la calidad del modelo.
- **Qué hace el sistema:** Registra la alerta. La decisión de actualizar depende de la política configurada y de los datos disponibles.
- **Qué revisar:** Mirar las variables afectadas y, cuando estén las bajas, comparar las métricas del mes.
- **Cuándo aplica:** Al menos 3 de las top-15 con PSI > 0,25.

## Calidad del modelo

### Bajó la capacidad de ordenar el riesgo

**Estado:** Condicional: política auto. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo: AUC de una campaña evaluada baja de 0,90 a 0,87.
- **Efecto en la campaña:** El último resultado evaluable es peor que la referencia de 2019; no describe todavía la campaña nueva.
- **Qué hace el sistema:** En modo auto, puede decidir recalibrar si hay datos sanos nuevos y no tomó antes otra decisión.
- **Qué revisar:** Comparar AUC y ganancia en varios meses; revisar la calidad de los datos.
- **Cuándo aplica:** Caída de AUC mayor a 0.012. No es una alerta independiente en todos los modos.

## Entrenamiento

### Se agotó el tiempo para actualizar M3

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: se alcanzó el tiempo reservado al entrenamiento de M3, el modelo que decide el score final.
- **Efecto en la campaña:** Si los modelos anteriores son válidos y el resto del proceso termina, se genera la campaña con ellos.
- **Qué hace el sistema:** Descarta la actualización fallida y usa el último M3 válido.
- **Qué revisar:** Revisar duración y recursos antes del próximo mes.
- **Cuándo aplica:** Se reserva tiempo para generar scores y reportes; no equivale a exceder el límite total.

### Falló la actualización de M3

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: ocurrió un error al entrenar M3, el modelo que decide el score final.
- **Efecto en la campaña:** Si los modelos anteriores son válidos y el resto del proceso termina, se genera la campaña con ellos.
- **Qué hace el sistema:** Descarta la actualización fallida y usa el último M3 válido.
- **Qué revisar:** Revisar el error técnico y corregir su causa antes del próximo mes.
- **Cuándo aplica:** Error controlado de entrenamiento o validación; la causa exacta queda en el detalle técnico.

### Se agotó el tiempo para actualizar los auxiliares

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: se alcanzó el tiempo reservado al entrenamiento de los dos modelos auxiliares.
- **Efecto en la campaña:** Si los modelos anteriores son válidos y el resto del proceso termina, se genera la campaña con ellos.
- **Qué hace el sistema:** Descarta la actualización fallida y usa el último par completo de auxiliares válidos.
- **Qué revisar:** Revisar duración y recursos antes del próximo mes.
- **Cuándo aplica:** Se reserva tiempo para generar scores y reportes; no equivale a exceder el límite total.

### Falló la actualización de los auxiliares

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: ocurrió un error al entrenar los dos modelos auxiliares.
- **Efecto en la campaña:** Si los modelos anteriores son válidos y el resto del proceso termina, se genera la campaña con ellos.
- **Qué hace el sistema:** Descarta la actualización fallida y usa el último par completo de auxiliares válidos.
- **Qué revisar:** Revisar el error técnico y corregir su causa antes del próximo mes.
- **Cuándo aplica:** Error controlado de entrenamiento o validación; la causa exacta queda en el detalle técnico.

## Ejecución

### La ejecución completa superó el límite

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: desde la recepción hasta publicar las salidas pasaron 920 segundos.
- **Efecto en la campaña:** La campaña está confirmada, pero esa ejecución incumplió el límite de tiempo.
- **Qué hace el sistema:** Conserva las salidas y registra el tiempo total medido.
- **Qué revisar:** Revisar el origen del reloj, la duración por etapa y los recursos antes de la siguiente ejecución.
- **Cuándo aplica:** Recepción final mayor a 900 segundos.

### Un cliente aparece repetido

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: el mismo número de cliente figura en dos filas.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Corregir duplicados en la fuente; no elegir una fila arbitrariamente.
- **Cuándo aplica:** Validación o error de ejecución.

### Identificadores inválidos o ausentes

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: falta numero_de_cliente o hay IDs vacíos, negativos o decimales.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Corregir los identificadores antes de repetir la ejecución.
- **Cuándo aplica:** Validación o error de ejecución.

### El archivo tiene un mes incorrecto

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: se pide procesar junio, pero el CSV contiene filas de mayo.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Confirmar el mes de las filas y el comando utilizado.
- **Cuándo aplica:** Validación o error de ejecución.

### La entrada contiene la clase

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: el CSV mensual trae clase_ternaria.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Usar el archivo de producción sin la variable de resultado.
- **Cuándo aplica:** Validación o error de ejecución.

### El archivo no tiene clientes

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: llegó solo el encabezado.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Revisar la extracción y reemplazar el archivo vacío.
- **Cuándo aplica:** Validación o error de ejecución.

### Faltan demasiados clientes del mes anterior

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: desaparecen 20% de los IDs, incluso si llegaron otros nuevos.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Confirmar que la extracción esté completa antes de interpretar las ausencias como bajas.
- **Cuándo aplica:** Más de 10% de los IDs anteriores ausentes.

### Se intentó procesar fuera de secuencia

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: llega agosto cuando todavía falta confirmar julio.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Procesar el siguiente mes pendiente. No forzar meses ya confirmados.
- **Cuándo aplica:** Validación o error de ejecución.

### Falta un archivo necesario

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: no se encuentra el CSV mensual, una foto histórica o un modelo.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Consultar el archivo exacto en el detalle técnico y restaurarlo desde una copia válida.
- **Cuándo aplica:** Validación o error de ejecución.

### No hay un estado válido para continuar

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: falta inicializar, el estado es incompatible o no hay señales auxiliares.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Revisar la inicialización y los archivos del estado; conservar la copia anterior.
- **Cuándo aplica:** Validación o error de ejecución.

### Un control detectó información futura

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: un modelo usó targets que aún no estaban disponibles para ese mes.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Corregir los cortes temporales o restaurar un estado anterior válido.
- **Cuándo aplica:** Validación o error de ejecución.

### La campaña no pasó la validación

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: scores fuera de rango, IDs faltantes, cupo incorrecto o contactos fuera del ranking.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Corregir la generación de salida. No enviar un archivo que falló estos controles.
- **Cuándo aplica:** Validación o error de ejecución.

### El archivo cambió mientras se procesaba

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: se reemplazó el CSV durante la ejecución.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Esperar a que termine la copia y repetir con un archivo estable.
- **Cuándo aplica:** Validación o error de ejecución.

### No se pudieron completar las salidas

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: falla la escritura del reporte o de un archivo.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Consultar el error; revisar acceso, espacio y archivos antes de reintentar.
- **Cuándo aplica:** Validación o error de ejecución.

### La ejecución se interrumpió

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: ocurre una excepción que no tiene una explicación específica en el catálogo.
- **Efecto en la campaña:** El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.
- **Qué hace el sistema:** Interrumpe este intento y conserva el estado confirmado anterior.
- **Qué revisar:** Leer el detalle técnico y el log; no asumir una causa sin comprobarla.
- **Cuándo aplica:** Validación o error de ejecución.

### Ya hay otra ejecución en curso

**Estado:** Implementado. **Nivel base:** critica.

- **Qué pasó:** Ejemplo: se abre un segundo proceso mientras el primero sigue trabajando.
- **Efecto en la campaña:** El segundo intento no arranca. El primero puede seguir en curso; aún no se conoce su resultado.
- **Qué hace el sistema:** El bloqueo impide que dos procesos escriban al mismo tiempo.
- **Qué revisar:** Revisar la ejecución original y esperar su resultado.
- **Cuándo aplica:** Bloqueo de concurrencia. Puede informarse solo en terminal si el reporte está ocupado.

### El mes ya estaba procesado

**Estado:** Implementado: terminal. **Nivel base:** info.

- **Qué pasó:** Ejemplo: se vuelve a ejecutar un mes ya confirmado.
- **Efecto en la campaña:** Se conserva la campaña existente.
- **Qué hace el sistema:** Omite el procesamiento y avisa en terminal.
- **Qué revisar:** Abrir la salida existente; no forzar una nueva corrida sobre modelos futuros.
- **Cuándo aplica:** Aviso de terminal; no crea una alerta en el historial.

## Propuestas

### Caída sostenida de ganancia

**Estado:** Propuesta: no activa. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo propuesto: varias campañas evaluadas rinden peor que la referencia.
- **Efecto en la campaña:** Ayudaría a detectar problemas de negocio o de calidad.
- **Qué hace el sistema:** Todavía no genera alertas automáticas.
- **Qué revisar:** Definir umbral, ventana y evidencia en 2019 antes de activarla.
- **Cuándo aplica:** Pendiente de implementación y validación.

### Cambio brusco de contactos recomendados

**Estado:** Propuesta: no activa. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo propuesto: el cupo cambia mucho frente al mes anterior.
- **Efecto en la campaña:** Ayudaría a detectar problemas de negocio o de calidad.
- **Qué hace el sistema:** Todavía no genera alertas automáticas.
- **Qué revisar:** Definir umbral, ventana y evidencia en 2019 antes de activarla.
- **Cuándo aplica:** Pendiente de implementación y validación.

### Scores que sobreestiman o subestiman bajas

**Estado:** Propuesta: no activa. **Nivel base:** atencion.

- **Qué pasó:** Ejemplo propuesto: el score promedio se aleja sistemáticamente de la tasa observada.
- **Efecto en la campaña:** Ayudaría a detectar problemas de negocio o de calidad.
- **Qué hace el sistema:** Todavía no genera alertas automáticas.
- **Qué revisar:** Definir umbral, ventana y evidencia en 2019 antes de activarla.
- **Cuándo aplica:** Pendiente de implementación y validación.
