# Muestreo de CONTINUA en M3 y M4

Síntesis del experimento local finalizado el 10 de diciembre de 2026. Código de referencia: `bf5c8ce46644e754fdde359cec0532aa3162bb3d` de `AgustinBerna/pipeline`. Fuente: informe `RESULTADOS.md`, `evaluacion_operativa.json` y `verificacion_independiente.json` del laboratorio `submuestreo_20261210`. Este documento publica resultados agregados, sin registros de clientes.

## Diseño

Se compararon 20%, 30% y 40% de CONTINUA en cada modelo: nueve combinaciones. Se conservaron todas las bajas, tres semillas, parámetros, variables, ventanas, auxiliares, mezcla M5 60/40 y cupos. Cada fracción usa su corrección de score correspondiente.

El criterio fijado antes de ver resultados exigía mayor ganancia acumulada, ningún mes con menor ganancia y AUC promedio no inferior al control. Entre elegibles se elegía mayor ganancia y, en caso de empate, menor fracción.

## Calidad: agosto–octubre de 2019

| CONTINUA M3 / M4 | Ganancia (M) | Cambio (M) | AUC promedio | Cumple calidad |
|---|---:|---:|---:|---|
| 20% / 20% | 760,38 | 0,00 | 0,920825 | Control |
| 20% / 30% | 760,38 | 0,00 | 0,920907 | No |
| **20% / 40%** | **762,58** | **+2,20** | **0,920860** | **Sí** |
| 30% / 20% | 757,08 | −3,30 | 0,920731 | No |
| 30% / 30% | 757,08 | −3,30 | 0,920806 | No |
| 30% / 40% | 755,98 | −4,40 | 0,920750 | No |
| 40% / 20% | 761,48 | +1,10 | 0,920774 | No |
| 40% / 30% | 761,48 | +1,10 | 0,920841 | No |
| 40% / 40% | 763,68 | +3,30 | 0,920774 | No |

La variante 20% / 40% ganó 1,10 M en agosto y 1,10 M en septiembre; empató en octubre. La variante 40% / 40% ganó más en total, pero no cumplió el criterio de AUC ni de ganancia por mes.

Agosto entrenó hasta junio; septiembre, hasta julio; octubre, hasta agosto. Las etiquetas de evaluación se cerraron con octubre, noviembre y diciembre, respectivamente. Los tres meses ya se habían usado para exploración en el proyecto: no son una prueba independiente.

## Tiempo mensual completo: julio de 2020

| Configuración | Tiempo hasta publicar salidas | Margen frente a 15 min |
|---|---:|---:|
| M3 20% / M4 20% | 10 min 50 s | 4 min 10 s |
| M3 20% / M4 40% | 14 min 50 s | Aproximadamente 10 s |

Se ejecutó el ciclo mensual completo de `main`, desde el inicio de copia hasta publicar CSV y HTML, con cuatro hilos en total. Incluyó calidad, cierre de etiquetas, auxiliares, M3/M4, scoring, motivos y clustering; no midió una carga por navegador. Se usaron copias del mismo estado inicial y no hubo recuperación con modelos anteriores. Una corrida por configuración no garantiza el tiempo de todos los meses.

## Decisión y alcance

Se mantiene **20% / 20%** por el balance entre una mejora exploratoria de **2,20 M (0,29%)** y el escaso margen de tiempo del candidato. La variante 20% / 40% **sí cumplió** el criterio de calidad y terminó dentro de 15 minutos; la decisión es operativa, no un rechazo del resultado.

La verificación final recalculó ganancia y AUC desde las predicciones de las 27 comparaciones mes/configuración y confirmó coincidencia con el informe. No se modificó la configuración productiva.
