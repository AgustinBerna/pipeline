# Ejemplo del dashboard rehecho

El reporte se reorganizó por público para que cada persona encuentre lo que necesita:

| Solapa | Qué muestra |
| --- | --- |
| **Negocio** | Cartera y contactos del mes, resultados de campañas evaluables, ganancia y distribución por segmentos. |
| **Marketing** | Segmentos de negocio, fichas por contacto, motivos de selección y evolución del score oficial de M3. |
| **Alertas** | Qué pasó, qué efecto tuvo, qué hizo automáticamente el pipeline y qué debe revisar el operador. Los ejemplos están separados de los incidentes reales. |
| **Detalle técnico** | Explicación del pipeline con un diagrama de seis pasos y decisiones ante fallas. Evolución y comparación del recalibrado y el congelado al mismo cupo, curvas de ganancia, métricas, drift y tiempos. |

## Cómo se explica la selección en Marketing

La campaña toma los scores oficiales de M3 más altos hasta completar el cupo. La ficha de cada contacto muestra hasta dos señales directas que elevaron su score y la evolución mensual del mismo cliente. Se puede buscar por orden de riesgo.

Para cada árbol, se sigue el camino del cliente y se atribuye a la variable de cada división la diferencia entre el valor del nodo hijo y el del nodo padre. El pipeline suma los cambios de las variables derivadas que reconoce bajo su variable original, promedia los aportes de las semillas y muestra los dos mayores aportes netos positivos. Los aportes se expresan en la escala interna de LightGBM. Las señales de stacking y las variables compuestas quedan fuera de esta explicación directa.

El percentil ubica el valor observado del mes en la cartera con dato. La comparación de segmentos distingue el cambio del cliente respecto de su historial de la comparación con la cartera fuera del cupo. Estas señales explican el riesgo estimado por M3. La respuesta a un estímulo se evalúa por separado.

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
