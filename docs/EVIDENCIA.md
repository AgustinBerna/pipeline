# Decisiones de modelado y evidencia

## Corte temporal

La consigna permite definir estrategias con datos de `201901–201912`, aclara que diciembre no tiene target y permite reentrenar mes a mes. El GAP=2 es consecuencia de cómo este código reconstruye BAJA+2; la consigna pegada no lo expresa como una restricción adicional literal.

Para una foto `t`, BAJA+1 significa ausencia en `t+1`; BAJA+2 significa presencia en `t+1` y ausencia en `t+2`. Por eso, con fotos disponibles hasta diciembre de 2019, el último target maduro es octubre. Noviembre y diciembre se usan para completar etiquetas anteriores e historia, pero no como ejemplos con target en el entrenamiento inicial. Con enero de 2020 se completa noviembre y puede incorporarse al reentrenamiento.

Esta reconstrucción supone que cada archivo es una foto completa del universo esperado. El nuevo control de padrón se ejecuta antes de transformar ausencias en bajas.

## Target combinado y peso de BAJA+2

La implementación actual usa `BAJA+1 + BAJA+2` como positivos. M3 asigna peso `1.395211705451931` a BAJA+2 frente a 1 para BAJA+1 del mismo mes, además del decaimiento temporal. No se cambió esa estrategia en esta mejora. Los auxiliares también usan ambos positivos, sin ese peso adicional.

El equipo confirmó que `peso_b2` se incluyó como hiperparámetro de Optuna. El [archivo de resultados compartido](evidencia/bo_resultados.json), incorporado el 30 de noviembre de 2026, registra para `M3_stack_v2`:

| Dato del resumen de búsqueda | Valor |
| --- | ---: |
| Cantidad de trials reportada | 100 |
| Trial ganador | 67 |
| `peso_b2` elegido | 1.395211705451931 |
| Rondas | 475 |
| Decaimiento temporal | 0.9719384711523942 |
| Mejor AUC reportado (`best_auc_bo`) | 0.9205625978993657 |
| AUC de referencia reportado (`default_auc_bo`) | 0.9185943876206761 |

Se verificó la coincidencia exacta de los nueve hiperparámetros LightGBM incluidos, las rondas, el decaimiento y el peso con `CFG_STACK_V2` en `config.py`. La fracción inicial `frac_2019` también coincide con `FRAC_CORTE_DEFAULT`. Por tanto, **el peso aproximado de 1,40 proviene de la configuración ganadora de la búsqueda**, ya utilizada en producción; no se eligió en esta mejora.

La diferencia de AUC corresponde a la configuración completa: la búsqueda optimizó varios hiperparámetros a la vez. El JSON no identifica los parámetros de la referencia `default`, por lo que **no demuestra por separado la mejora atribuible al peso ni compara target combinado contra solo BAJA+2**.

El archivo contiene el ganador y los tres mejores trials de cada estrategia (`M1_basal_b12`, `M2_fe_b12` y `M3_stack_v2`), no los 100 trials completos ni el código de la búsqueda. M1/M2 son comparadores experimentales, no los dos auxiliares del stacking. Los meses de validación agosto/octubre de 2019 y el muestreo aproximado del 15% proceden de la documentación previa del equipo: el JSON no permite verificar esos cortes ni reproducir el experimento. No se volvió a ejecutar Optuna.

La copia se conserva sin modificaciones; SHA-256: `459dcad907f9f17810bf7e6cbc5efdc2e4de047bfcd161973b47ea6638cf4767`.

| Comparación necesaria | Estado |
| --- | --- |
| Solo BAJA+2 vs. BAJA+1+BAJA+2 con pesos iguales | Pendiente: faltan resultados comparables. |
| Combinado sin peso vs. combinado con peso 1,3952 | La procedencia del peso está respaldada por el JSON de Optuna. Sigue pendiente una comparación que cambie solo el peso para aislar su efecto. |
| Producción con 20% de negativos vs. referencia con 15% | Pendiente de experimento controlado; el benchmark operativo usa 20% y no compara ambas fracciones. |
| Recalibrado vs. stack totalmente congelado | Comparado con cartera completa, mismos meses y cupo. Ver benchmark y evidencia agregada; no se retocaron estrategias con 2020. |

Registrar para cada alternativa los mismos meses, semillas, presupuesto, cupo de contactos, BAJA+2 capturadas y ganancia. No elegir el target ni los hiperparámetros usando 2020 si las estrategias deben definirse solo con 2019.

## Inflación e IPC

La producción actual usa montos nominales y percentiles monetarios dentro de cada mes. No deflacta con IPC. En el HTML compartido (`contexto/dashboard_referencia.html`, copia local no publicada) se encontró un resumen de IPC, estrategia D, frente a B/C. Corresponde a otra corrida y no se verificaron su código ni sus cortes temporales. **La justificación reproducible del descarte de IPC sigue pendiente**, a pedido de Florencia. Ver [comparación de dashboards](COMPARACION_DASHBOARD.md); no se importaron esos resultados ni se usaron para ajustar este stack.

## Comparación de señales existente

La rama `experimento-senales`, commit `216414c7ed3cabbc545c33853a5e8fb51bf29328`, contiene `resultados/comparacion_senales_enero_junio.csv`. El agregado publicado para enero–junio de 2020 es:

| Estrategia | Ganancia acumulada M$ | BAJA+2 capturadas |
| --- | ---: | ---: |
| Stacking de referencia | 1.112,3475 | 1.572 |
| Señales nuevas | 1.095,8475 | 1.557 |
| Diferencia nuevas − referencia | −16,5 | −15 |

Son resultados reportados de una comparación de señales, con tres semillas y 15% de negativos; no prueban la elección de target ni el descarte de IPC. El protocolo `EXPERIMENTO_BO_SENALES.md` describe una búsqueda propuesta; no debe confundirse con resultados de trials ya ejecutados.

## Significado comercial del score

La columna obligatoria `probabilidad` contiene el score de M3 corregido por el muestreo de negativos. Con target combinado y ponderado, esa transformación no demuestra calibración respecto a BAJA+2. El dashboard lo explicita y los segmentos se definen por posición en el ranking.

La prioridad por saldo es un índice auxiliar `score × max(saldo, 0)`. No es una pérdida esperada. Los motivos del score son aportes parciales de variables originales y sus derivados directos por caminos de los árboles: no son SHAP, no cubren todo el stacking y no son causas de abandono.

## Comparación nueva con cartera completa

En esta entrega se compararon oficial y congelado en los mismos meses y con el mismo cupo. Para enero–junio de 2020:

| Estrategia | Ganancia acumulada M$ | BAJA+2 capturadas |
| --- | ---: | ---: |
| Recalibrado oficial | 1.127,36 | 1.609 |
| Stack congelado de 2019 | 1.067,95 | 1.555 |
| Diferencia oficial − congelado | +59,41 | +54 |

El recalibrado obtuvo más ganancia acumulada en esta corrida. El reporte permite revisar las diferencias de cada mes; se conserva el congelado como comparación. No se eligieron ni ajustaron estrategias con estos resultados. Esta prueba no aísla el efecto de cambiar el submuestreo del 15% al 20% frente a la rama experimental.

La [evidencia agregada](evidencia/benchmark_completo.json) incluye también julio, que pudo evaluarse al recibir septiembre. Ver [el benchmark](BENCHMARK.md) para el entorno y el procedimiento.
