# Comparación con el dashboard compartido

Se revisó `Downloads/dashboard.html`, en particular su sección `#drift`. Se conserva una copia sin modificar en `contexto/dashboard_referencia.html`.

El archivo se identifica como corrida `gen_01`, generado el 26/11/2026 a las 23:28, con resultados hasta 202012 y estrategias A, B, C, D, W, W_R y W_T. Su lista `produccion` está vacía: esos resultados no son los de las campañas generadas por esta versión. Esto es información declarada por el HTML; no se verificó la corrida original.

La primera versión del reporte productivo priorizó campaña, comparación oficial/congelado y un resumen de PSI. Faltaba exponer diagnósticos que el pipeline ya guardaba. Se incorporaron sin copiar números de otra corrida.

| Información del archivo compartido | Decisión para nuestro reporte |
| --- | --- |
| PSI del score y ponderado | Ya estaban; ahora se explicitan referencia, umbrales y momento de medición. |
| PSI medio, cantidad de variables con PSI > 0,25, variables importantes afectadas | Agregados en Detalle técnico con selector de mes. |
| Variables con mayor cambio | Agregada tabla mensual con PSI e interpretación. |
| Mapa de calor de variables por mes | Agregado, desplegable. Los registros antiguos solo guardaban top PSI e importantes movidas: los huecos se muestran como sin registro, nunca como cero. Los próximos meses guardan todos los PSI medibles. |
| AUC a lo largo del tiempo | Agregado gráfico oficial/congelado. |
| PR-AUC, lift, tasa de bajas | Agregadas métricas ya calculadas, junto con captura de bajas al cupo real. |
| Drift frente a desempeño | Agregada tabla del mismo mes, sin atribuir causalidad. No se copia el texto del otro HTML que deduce daño al modelo de una correlación. |
| Reglas del punto de corte | Se muestran porcentaje actual, meses que lo justificaron y coincidencia de contactos con el congelado. |
| Importancia de variables | Se muestra la importancia agregada por variable o señal del M3 inicial. Los controles usan la parte aplicable a variables base. No representa el stack actualizado. |
| Calidad, alertas y correcciones | Se mejoró lenguaje, agrupación de variables y catálogo de ejemplos con estado activo/condicional/propuesto. |
| AUC adversarial | Pendiente: requiere entrenar y validar otro diagnóstico. No se calcula hoy ni se reemplaza por un número de otro modelo. |
| Calibración por decil y ratio score/tasa | Pendiente: no estaba calculada. Requiere validar score, target y submuestreo antes de interpretar probabilidades. |
| Comparación A/B/C/D, IPC, Optuna, features y auditoría original | Se conservan en el HTML de referencia, separados. No son resultados del stack actual ni prueba de que su corte temporal cumple la consigna. |
| W_T con nueva búsqueda de hiperparámetros | No es una estrategia ejecutada por nuestro pipeline mensual; no se presenta como tal. |
| Tiempos de generación offline | No sustituyen los tiempos mensuales productivos. Se conservan los recibos medidos de nuestra corrida. |
| Glosario | Agregadas explicaciones breves junto a los indicadores. |

## Por qué no sumar todo a Negocio

Negocio mantiene campaña, contactos, bajas capturadas y ganancia evaluable. Alertas explica acciones. Detalle técnico reúne diagnósticos, con tablas extensas desplegables. Así se pueden investigar problemas sin obligar a marketing a recorrer experimentos y métricas de modelado.

## Evidencia de IPC encontrada

Este archivo sí contiene un resumen de resultados de IPC (estrategia D) y comparaciones con B/C. Se encontró después del pedido de dejar los experimentos pendientes. Se conserva como material para revisar; siguen pendientes el código de esa corrida, la validación de sus cortes temporales y una comparación reproducible aplicable al pipeline actual. No se cambió la estrategia productiva con este HTML.
