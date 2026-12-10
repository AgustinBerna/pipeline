# Experimentos incluidos en la presentación

Revisión del 10 de diciembre de 2026. Las diferencias se expresan en millones de pesos de la métrica de la consigna, al mismo cupo dentro de cada comparación. Cada ensayo tiene su propio control: las diferencias entre ensayos no se suman. Una diferencia negativa significa ganar menos que el control, no necesariamente tener una pérdida total.

El registro experimental consultado es [`EXPERIMENTOS.md` en `ff4e7a6`](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md). Las cifras de Ridge y pesos M5 se cotejaron con los CSV de esa revisión; la definición de las variables de ausencia, con el código de la variante.

## Ridge y tratamiento de faltantes

Se probó `StandardScaler + IterativeImputer(BayesianRidge)` sobre las 1.554 variables de entrada de M3. El imputador estima valores faltantes usando relaciones entre columnas aprendidas en meses anteriores. Se mantuvieron Nivel 1, parámetros de M3, 20% de CONTINUA y tres semillas.

| Comparación | Diferencia de ganancia |
|---|---:|
| Ridge ajustado una vez, oct–dic 2019, frente a su control | +13,20 M |
| Ridge reajustado mensualmente, oct–dic 2019, frente a su control | +8,80 M |
| Ridge con estimaciones acotadas, ene–jun 2020, frente al control | −8,80 M |
| Ridge, ene–jun 2020, frente a forward fill solo de estado | −11,00 M |

La mejora inicial de 2019 no se sostuvo en 2020. La variante de 2020 no produjo infinitos después de limitar las estimaciones al rango del entrenamiento, pero aun así perdió ganancia. El costo adicional fue de unos 45–59 segundos **por matriz transformada**, no por ejecución mensual completa.

Decisión: no incorporar esa imputación Ridge a la matriz final de M3. Se conservan los faltantes nativos y la contingencia de copiar datos del mes anterior ante roturas numerosas.

En esta comparación directa, forward fill ganó **2,20 M** frente al control en el semestre y **5,50 M** en junio. No debe confundirse con los **12,10 M** y **8,80 M** de otra corrida histórica de forward fill.

Fuentes: [método y resultados](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md#L112), [resumen 2019](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/resultados/ridge_vs_ffill/oct_dic_2019_resumen.csv), [resultados mensuales 2020](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/resultados/ridge_vs_ffill/ene_jun_2020_resumen_ensemble.csv).

## Variables de ausencia

La variante `nulos_activas` reemplaza el contador de faltantes por:

1. La proporción de nulos del cliente en columnas que tienen algún dato en el mes. Una columna completamente vacía queda fuera del denominador.
2. El cambio frente al mes anterior, calculado sobre columnas con datos en ambos meses. Los clientes nuevos conservan ese cambio como desconocido.

Perdió **1,10 M en octubre de 2019** y **9,90 M en enero–junio de 2020** frente al control. Se conserva `dom_n_nulos_fila`, el contador actual de faltantes de la base después de la recuperación para scoring.

La prueba no evalúa una bandera de ausencia por cada variable ni una bandera de dato imputado. No permite concluir que todos los indicadores de ausencia sean inútiles.

Fuentes: [definición en la rama experimental](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/src/features.py#L92), [activación del ensayo](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/exp_senales.py#L314), [tabla de resultados](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md#L52).

## Stacking, targets y reparación

- Quitar Nivel 1 y las 39 variables de stacking perdió **52,80 M** en enero–junio de 2020. La repetición con diez semillas pareadas en enero–abril perdió **20,90 M**; el stacking ganó **29 de 40** pares semilla × mes.
- Convertir BAJA+1 en negativa en M3 perdió **35,20 M**; excluirla perdió **15,40 M**. Subir solo el peso de BAJA+2 de 1,3952× a 3× perdió **2,20 M** en enero–junio de 2020.
- Sumar BAJA+3 perdió **27,5 a 29,7 M** en enero–junio, según el ensayo compartido por Micaela. Su control fue **1.130,7 M**; no es el control de las otras ablaciones. La prueba mantuvo fijos los demás componentes y no optimizó conjuntamente los nuevos pesos. [Detalle](../EVIDENCIA.md#ablación-de-baja3-en-m3).
- Copiar niveles del mismo cliente desde el mes anterior ganó en **36 de 36 pares** con **20 o más variables rotas**, en simulaciones de septiembre y octubre de 2019. Es una contingencia para scoring. El umbral separado de exclusión del entrenamiento por **más de 15 rotas** todavía requiere validación específica.

Fuentes: [targets](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md#L31), [simulaciones](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md#L88), [stacking](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md#L181).

## Pesos M3 / M4

La prueba más reciente barre 14 pesos y dos formas de combinar los modelos: promedio de scores y promedio de posiciones en el ranking. La mezcla de scores 60/40 dio:

| Período | Cambio frente a M3 solo |
|---|---:|
| Ago–oct 2019, etiquetas contenidas en 2019 | −1,10 M |
| Oct–dic 2019 | +4,40 M |
| Ago–dic 2019 | +1,10 M |
| Ene–jun 2020 | +9,90 M |

Los períodos de 2019 se superponen. Las etiquetas de noviembre y diciembre usan enero y febrero de 2020. Solo agosto–octubre cierra completamente sus etiquetas dentro de 2019.

El 60/40 fue la mejor combinación de scores al cupo en el acumulado agosto–diciembre entre los pesos probados; **no** fue la mejor en todos los bloques. En octubre–diciembre, 50/50 tuvo mayor ganancia al cupo. El intervalo del 95% por remuestreo para la mejora de enero–junio fue **[−11,58; +33,00] M**, que incluye cero. La evidencia no demuestra un óptimo universal ni garantiza una mejora futura.

La configuración conserva los pesos fijos 60/40. Su justificación se limita a las comparaciones reportadas, con resultados distintos según el período y con incertidumbre sobre la mejora.

Fuentes: [script](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/exp_pesos_m5_2019.py), [informe](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/resultados/pesos_m5_m3_m4/RESUMEN_PESOS_M5.md), [CSV completo](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/resultados/pesos_m5_m3_m4/resumen_pesos_m5.csv).

## Muestreo, semillas y auxiliares

La prueba histórica de M3 al 40% de CONTINUA perdió **1,10 M** frente al 20% en enero–junio de 2020. Cambiar conjuntamente semillas y muestreo en Nivel 1 perdió **7,70 M**; no aísla el efecto individual de las semillas.

Agregar historia al auxiliar largo perdió **29,70 M**, y hacerlo multiclase perdió **4,40 M**, contra la referencia experimental `n1_semillas`. Esos controles difieren del M3 productivo.

La [comparación posterior de nueve combinaciones M3/M4](submuestreo_m3_m4_20261210.md) favoreció por calidad a M3 20% / M4 40%, pero dejó poco margen de tiempo. Es una prueba diferente del cambio histórico de muestreo en M3 solo.

## Diagnóstico compartido de febrero

En el análisis de M3 comunicado por Micaela al equipo, febrero tuvo AUC aproximado **0,953**, unos **4.800 contactos** y **25,4 M** de ganancia. El óptimo calculado después fue de alrededor de **1.750 contactos** y **62,1 M**. La baja cantidad de BAJA+2 y el exceso de contactos explican que un buen ordenamiento no produzca la misma ganancia de otros meses.

Estas cifras provienen del diagnóstico compartido en el chat, no de una reevaluación de M5. El óptimo es retrospectivo y no estaba disponible al emitir la campaña. La foto de febrero se etiqueta con marzo y abril. La postergación de cierres durante las restricciones se mantiene como hipótesis, sin atribuir causalidad a partir de este análisis.

En experimentos adicionales, reordenar por `internet=0` perdió **19,80 M** en enero–junio de 2020 y un modelo con varias señales perdió **18,70 M**, pese a mejoras de algunas variantes en 2019. Estas pruebas motivan monitorear cambios de contexto y conservar el target combinado. No son equivalentes al M4 actual. [Registro de esas variantes](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/EXPERIMENTOS.md#L223).

## Implementado y pendiente de medir

Los perfiles comerciales se implementaron para describir señales compartidas entre contactos. No hay evidencia aquí de un efecto causal sobre retención de campañas por perfil.

Siguen pendientes la comparación aislada de peso 1× frente a 1,3952×, una prueba controlada de IPC, la validación de umbrales de exclusión por cantidad e importancia de roturas, y el aporte separado de los componentes de M4. El código de experimentación compara variantes y pesos con enero–junio de 2020 y exporta resultados; no demuestra por sí solo que esos resultados hayan determinado la configuración final. No se reconstruyó la decisión manual ni la independencia de todas las comparaciones. Ver [revisión basada en código](../REVISION_CODIGO.md).
