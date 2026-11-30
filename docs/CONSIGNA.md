# Requisitos de la consigna compartida

Resumen de la consigna pegada por Florencia en la conversación:

- Definir estrategias/modelos únicamente con datos `201901–201912`. Diciembre de 2019 no tiene target. Se permite reentrenar dentro del pipeline cada mes.
- Recibir `input/AAAAMM.csv`, separado por comas, con encabezado y sin clases. Procesar cada archivo una sola vez, con inicio manual permitido.
- Correr al menos dos modelos o estrategias y entregar una sola recomendación por cliente. Comparar las alternativas en el reporte.
- Tiempo máximo de 15 minutos por mes, desde copiar el archivo hasta contar con salida y reporte actualizado.
- Salida `output/churn_AAAAMM.csv`, con `numero_de_cliente`, `probabilidad` y `enviar` (0/1). Se permiten campos opcionales con valor comercial.
- Reporte acumulativo para seguir evolución, resultados y controles en producción.
- Antes de la clase: probar secuencia enero–junio de 2020. Durante la clase: procesar julio, agosto y septiembre uno por uno con el tutor.
- Evaluación: calidad y estabilidad de scores, exploración, calidad de medición, industrialización y capacidad de todo el equipo para operar el pipeline.

No se requiere Kubernetes ni nube: scripts locales son una opción si el equipo cumple el tiempo y la calidad. Esta mejora no agrega infraestructura externa.
