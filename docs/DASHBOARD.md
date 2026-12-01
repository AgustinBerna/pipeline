# Ejemplo del dashboard rehecho

El reporte se reorganizó por público para que cada persona encuentre lo que necesita:

| Solapa | Qué muestra |
| --- | --- |
| **Negocio** | Cartera y contactos del mes, resultados de campañas evaluables, ganancia y distribución por segmentos. |
| **Marketing** | Cupo de campaña, distribución de scores, prioridades y explicación de los campos del CSV. |
| **Alertas** | Qué pasó, qué efecto tuvo, qué hizo automáticamente el pipeline y qué debe revisar el operador. Los ejemplos están separados de los incidentes reales. |
| **Detalle técnico** | Explicación del pipeline con un diagrama de seis pasos y decisiones ante fallas. Evolución y comparación del recalibrado y el congelado al mismo cupo, curvas de ganancia, métricas, drift y tiempos. |

## Captura de la solapa Negocio

Esta captura proviene de la corrida real con cartera completa hasta **septiembre de 2020**, no de la demo sintética. Muestra **157.519 clientes y 3.554 contactos recomendados** para septiembre. Los resultados de bajas y ganancia llegan hasta **julio de 2020**, porque se necesitan las dos fotos siguientes para evaluarlos.

![Dashboard de Negocio con resultados reales y comparación de modelos](imagenes/dashboard-negocio.png)

La captura solo contiene agregados, sin datos individuales de clientes. Es un ejemplo estático; en el HTML local funcionan las cuatro solapas, los selectores y el detalle de alertas.

## Abrir el reporte interactivo

En la carpeta local entregada:

- `benchmark_completo/output/reporte_produccion.html`: reporte hasta junio y entorno preparado para recibir julio en clase.
- `benchmark_completo_clase/output/reporte_produccion.html`: resultado de la prueba independiente hasta septiembre, del que sale esta captura.

Conservar `tiempos.js` junto al HTML. Los reportes se generan localmente; clonar el repositorio no descarga los datos, modelos ni las salidas de la corrida.

La pantalla para cargar un CSV y seguir los pasos en vivo ya está implementada. Ver [guía de uso y prueba completa](PROPUESTA_INTERFAZ.md).

El diagrama aparece al comienzo de Detalle técnico. Explica validación, corrección de calidad, evaluación de T−2, modelos, selección de contactos y publicación. En pantallas pequeñas se adapta a una secuencia de tarjetas con el mismo contenido. Es una guía del funcionamiento. La interfaz de operación muestra además las etapas reales mientras se procesa cada CSV.
