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
| Solo BAJA+2 vs. target combinado | Hay ablaciones de M3 contra el control ponderado. Falta la comparación específica contra un combinado con pesos iguales y falta incorporar el resultado de BAJA+2 exclusiva en Nivel 1. |
| Combinado sin peso vs. combinado con peso 1,3952 | La procedencia del peso está respaldada por el JSON de Optuna. Se comparó 1,3952× contra 3× al mismo cupo. Sigue pendiente el contraste aislado entre 1× y 1,3952×. |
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

La columna obligatoria `probabilidad` contiene el score oficial M5: 60% M3 + 40% M4, después de corregir los scores de cada modelo por el muestreo de negativos. Si no hay M4 disponible, usa M3. Con target combinado y ponderado, esa transformación no demuestra calibración respecto a BAJA+2. Los segmentos se definen por posición en el ranking.

La prioridad por saldo es un índice auxiliar `score × max(saldo, 0)`. No es una pérdida esperada. En una campaña M5, los motivos combinan aportes TreeSHAP de M3 y M4 reexpresados en la escala del score, agrupando variables originales y sus derivados directos. El análisis de Marketing también combina ambos modelos; excluye stacking y fechas, conserva aportes positivos y agrupa perfiles similares. Son explicaciones parciales del comportamiento de los modelos, no causas de abandono ni una descomposición completa del score. Cuando la campaña usa M3 solo, `motivos_riesgo` conserva el método de caminos de árboles, mientras el análisis de Marketing usa TreeSHAP de M3.

## Comparación nueva con cartera completa

En esta entrega se compararon oficial y congelado en los mismos meses y con el mismo cupo. Para enero–junio de 2020:

| Estrategia | Ganancia acumulada M$ | BAJA+2 capturadas |
| --- | ---: | ---: |
| Recalibrado oficial | 1.127,36 | 1.609 |
| Stack congelado de 2019 | 1.067,95 | 1.555 |
| Diferencia oficial − congelado | +59,41 | +54 |

El recalibrado obtuvo más ganancia acumulada en esta corrida. El reporte permite revisar las diferencias de cada mes; se conserva el congelado como comparación. No se eligieron ni ajustaron estrategias con estos resultados. Esta prueba no aísla el efecto de cambiar el submuestreo del 15% al 20% frente a la rama experimental.

La [evidencia agregada](evidencia/benchmark_completo.json) incluye también julio, que pudo evaluarse al recibir septiembre. Ver [el benchmark](BENCHMARK.md) para el entorno y el procedimiento.

## Ablación de BAJA+3 en M3

En enero–junio de 2020 se comparó incorporar `BAJA+3` al target de M3 al **mismo cupo mensual**, con ganancia evaluada sobre **`BAJA+2`**. Se mantuvieron las features, el Nivel 1, los hiperparámetros, las semillas, la fracción de `CONTINUA` y el tamaño de la ventana. La variante que exige etiquetas `BAJA+3` maduras pierde el mes más reciente de entrenamiento.

| Variante | Ganancia acumulada (M$) | Δ vs. M3 actual (M$) |
| --- | ---: | ---: |
| M3 actual con `BAJA+1` y `BAJA+2` | **1.130,7** | — |
| Suma `BAJA+3` con peso 0,5 | 1.103,2 | −27,5 |
| Suma `BAJA+3` con peso 1 | 1.103,2 | −27,5 |
| `BAJA+3` con peso 0,5 y solo meses con etiqueta `BAJA+3` madura | 1.101,0 | −29,7 |
| Pesos del mejor trial de Targets (B+1 0,95 / B+2 1 / B+3 0,75) | 1.101,0 | −29,7 |

Las alternativas perdieron entre **2,4% y 2,6%** de ganancia. Cada una superó al M3 actual en solo **5 o 6 de 18** comparaciones mes–semilla (tres semillas por seis meses). También se reportaron una menor ganancia óptima retrospectiva y una leve caída de AUC. En junio, el mes con 47 variables rotas, las variantes con `BAJA+3` ganaron entre **9 y 12 M**. La evidencia acumulada de esta corrida favorece mantener el target actual de M3. Los agregados de esta ablación provienen del resumen compartido por el equipo y corresponden a un control propio de la corrida.

## Experimentos de señales y calidad

Resultados trasladados desde la rama experimental. Los controles dependen de cada corrida y sus ganancias no se suman entre comparaciones. [Registro de la rama experimental](https://github.com/AgustinBerna/pipeline/blob/experimento-senales/EXPERIMENTOS.md).

### Qué evalúa cada experimento

El **control 20%** usa tres semillas (101, 202 y 303) y retiene el 20% de `CONTINUA` en M3. En Nivel 1 usa dos semillas (101 y 202) por rama, con una muestra compartida entre ellas. Retiene 15% de `CONTINUA` en la rama de seis meses y 30% en la de tres. En las comparaciones al mismo cupo, ambos rankings seleccionan el mismo número de clientes por mes.

| Experimento | Referencia | Variante | Qué busca evaluar |
| --- | --- | --- | --- |
| `basal_b12` vs. `stack_b12` | Modelo basal sin stacking | Modelo con stacking. Ambos usan cinco semillas, con optimización y corte propios | Ganancia de las dos configuraciones completas en régimen congelado y reentrenado. |
| `n1_semillas` | Control 20%. **2 semillas por rama**, con retención de **15% / 30%** en ramas de **6 / 3 meses** | **3 semillas por rama** (101, 202 y 303), con retención de **30% / 45%** y una muestra independiente por semilla. M3 conserva sus tres semillas y retención del 20% | Efecto conjunto de cambiar semillas y muestreo en Nivel 1. |
| `n1_6m_lags` | `n1_semillas` con ambas ramas estáticas | Agrega lags solo a la rama larga. Conserva semillas y muestreo de la referencia | Aporte de la historia en la rama de seis meses. |
| `n1_multiclase` | `n1_semillas` con rama larga binaria y ambas bajas positivas | Rama larga con tres clases. La rama corta sigue siendo binaria | Aporte de distinguir `BAJA+1` de `BAJA+2` en Nivel 1. |
| `baja2` | Ambas bajas positivas en las dos ramas del Nivel 1 | Solo `BAJA+2` positiva en ambas ramas. `BAJA+1` queda como negativa. M3 conserva el target combinado | Efecto de enfocar los auxiliares en la baja a dos meses. Resultado pendiente. |
| `m3_b2_exacto` | M3 con ambas bajas positivas y peso de 1,3952× para `BAJA+2` | Solo `BAJA+2` positiva. `BAJA+1` queda como negativa con peso ajustado. Nivel 1 combinado | Efecto de tratar `BAJA+1` como negativa en M3. |
| `m3_b2_sin_b1` | M3 con ambas bajas positivas y peso de 1,3952× para `BAJA+2` | Solo `BAJA+2` positiva. Se excluye `BAJA+1` del entrenamiento de M3. Nivel 1 combinado | Efecto de excluir `BAJA+1` de M3. |
| `m3_b2_peso3` | M3 combinado con peso de 1,3952× para `BAJA+2` | Mismo target y Nivel 1. Peso de 3× para `BAJA+2` | Efecto de subir solo el peso de `BAJA+2`. |
| `m3_sampling_040` | Control con **20%** de `CONTINUA` en M3 | **40%** de `CONTINUA` en M3. Nivel 1 igual al control | Aporte de usar más negativos en M3. |
| `m3_nulos_activas` | Control 20% con las variables de nulos originales | Fracción de nulos sobre columnas activas y cambio respecto al mes previo sobre columnas activas en ambos | Aporte de ajustar el conteo de nulos por disponibilidad. |
| `m3_junio_ffill` | Control 20% con columnas rotas en `NaN` | Rellena desde el mes anterior solo en junio de 2020 | Ganancia recuperada en el mes con 47 rotas. |
| `m3_ffill_rotas_100` | Control 20% con columnas rotas en `NaN` | Rellena las columnas rotas totalmente ausentes, nulas o en cero con valores del mismo cliente en el mes anterior | Ganancia acumulada al aplicar esa reparación durante la corrida. |
| `m3_ffill_solo_estado` | Control 20% con columnas rotas en `NaN` | Rellena niveles de las mismas columnas elegibles y deja en `NaN` las variaciones afectadas | Si recuperar niveles mejora el ranking sin calcular variaciones sobre valores rellenados. |
| Simulaciones de septiembre y octubre | Columnas elegidas en `NaN` | Las mismas columnas con forward fill solo de estado. Modelo fijo y 4.386 contactos en ambos tratamientos | Cuánto depende la mejora de la cantidad y selección de columnas rotas. |
| `m3_sin_stack` | Control 20% con Nivel 1 y 39 variables de stacking | Omite el Nivel 1 y sus 39 variables. Conserva target, hiperparámetros, semillas y muestreo de M3 | Aporte de las señales al mismo cupo y tiempo necesario para generarlas. Quitar stacking perdió 52,80 M en enero–junio de 2020. |

### Evidencia detrás de los targets y los pesos

**Nivel 1.** Las dos ramas conservan el target binario combinado `BAJA+1 + BAJA+2` para construir una señal general de riesgo. En enero de 2020, la rama larga del control ordenó `BAJA+2` por encima de `CONTINUA` con AUC **0,9371**, y `BAJA+1` por encima de `CONTINUA` con AUC **0,9598**. La separación entre las dos bajas fue más débil (AUC **0,5844** con `BAJA+1` como positivo). La rama multiclase se probó para aportar esa distinción. Frente a `n1_semillas`, perdió **4,40 M** de enero a junio de 2020 al mismo cupo, pese a mejorar levemente el AUC global de octubre. La variante `baja2` aísla el target exclusivo en Nivel 1. Falta incorporar su CSV comparativo para cuantificar su efecto.

**Nivel 2 (M3).** El control entrena con ambas bajas como positivas y pondera más a `BAJA+2`. Las ablaciones siguientes mantienen las señales combinadas de Nivel 1. Cada fila compara la variante contra el control combinado en los seis meses de enero a junio de 2020.

| Variante de M3 | Cambio | Δ ganancia al mismo N | Δ ganancia con cupo propio de la variante | BAJA+1 evitadas al mismo N | AUC BAJA+2 vs. BAJA+1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Control combinado | Peso de `BAJA+2` de 1,3952× | — | — | — | 0,4105 |
| [`m3_b2_exacto`](https://github.com/AgustinBerna/pipeline/blob/experimento-senales/resultados/ablaciones_m3/m3_b2_exacto.csv) | Solo `BAJA+2` positiva. `BAJA+1` queda como negativa con peso ajustado por el muestreo | −35,20 M | −8,33 M | 62 | 0,4528 |
| [`m3_b2_sin_b1`](https://github.com/AgustinBerna/pipeline/blob/experimento-senales/resultados/ablaciones_m3/m3_b2_sin_b1.csv) | Excluye `BAJA+1` del entrenamiento | −15,40 M | −9,57 M | 44 | 0,4340 |
| [`m3_b2_peso3`](https://github.com/AgustinBerna/pipeline/blob/experimento-senales/resultados/ablaciones_m3/m3_b2_peso3.csv) | Conserva ambas bajas positivas y sube el peso de `BAJA+2` a 3× | −2,20 M | −1,57 M | 19 | 0,4162 |

El AUC de la última columna promedia los seis AUC mensuales calculados únicamente entre las dos bajas, con `BAJA+2` como positivo. Las tres alternativas mejoraron esa métrica y dejaron menos `BAJA+1` en el top N. Las tres perdieron ganancia, incluso con sus cupos operativos. Eso respalda mantener el target combinado y el peso vigente entre las configuraciones probadas.

**Origen del peso 1,3952×.** Salió del trial **67 de 100** de Optuna para `M3_stack_v2`, con valor exacto **1,395211705451931** y AUC medio **0,92056** para `BAJA+2`. El peso por fila se optimizó conjuntamente con rondas, regularización, decaimiento temporal y otros parámetros. Se fija para los reentrenamientos mensuales. La comparación con 3× mide un cambio aislado de peso. Agosto y octubre de 2019 participaron en la selección del trial, por lo que octubre es validación para esa BO original.

**Otras decisiones.** Se conserva el 20% de `CONTINUA` porque al subir a 40% la ganancia cayó **1,10 M** al mismo cupo en enero–junio. El pipeline usa percentiles monetarios mensuales junto con montos nominales. La evidencia reunida aquí no incluye una comparación controlada con deflactación por IPC. Los resultados de semillas, lags, nulos y forward fill están en [tabla de resultados](#resultados-al-mismo-cupo).

**Reparación de variables rotas.** El forward fill solo de estado ganó **12,10 M** al mismo cupo y **6,98 M** con su cupo operativo frente al control 20% entre enero y junio de 2020. En junio, con 47 rotas, sumó **8,80 M**. En las simulaciones de septiembre y octubre de 2019, ganó los **36 pares** con **20 o más rotas** al mismo cupo. Ese nivel queda como gatillo candidato de scoring. [Detalle](#simulación-de-roturas-en-septiembre-y-octubre-de-2019).

### Resultados al mismo cupo

| Variante | Cambio evaluado | Referencia | Δ octubre 2019 | Δ enero–junio 2020 |
| --- | --- | --- | ---: | ---: |
| `n1_semillas` | Tres semillas en Nivel 1, con retención de `CONTINUA` del 30% en la rama de seis meses y del 45% en la de tres | Control 20% | +2,20 | −7,70 |
| `n1_6m_lags` | Lags en la rama de seis meses del Nivel 1, con la rama de tres meses estática | `n1_semillas` | −2,20 | −29,70 |
| `m3_sampling_040` | Retención del 40% de `CONTINUA` en M3 | Control 20% | −3,30 | −1,10 |
| `n1_multiclase` | Rama de seis meses multiclase para distinguir `CONTINUA`, `BAJA+1` y `BAJA+2` | `n1_semillas` | −2,20 | −4,40 |
| `m3_nulos_activas` | Fracción de nulos en columnas activas y cambio mensual sobre columnas activas en ambos meses | Control 20% | −1,10 | −9,90 |
| `m3_junio_ffill` | Forward fill aplicado únicamente en junio de 2020 | Control 20% | 0,00 | +8,80 |
| `m3_ffill_rotas_100` | Forward fill en columnas detectadas como 100% rotas | Control 20% | +1,10 | −4,40 |
| `m3_ffill_solo_estado` | Recupera niveles y deja las variaciones afectadas en `NaN` | Control 20% | +3,30 | +12,10 |

### Decisiones

- **Mantener M3 con retención del 20% como referencia.** Subir al 40% o sumar semillas en Nivel 1 no mejoró la ganancia acumulada frente al control en este tramo.
- **Mantener sin lags la rama larga de Nivel 1.** Con lags se ganaron 7,70 M en enero–marzo y se perdieron 37,40 M en abril–junio. Al excluir junio se sigue perdiendo 16,50 M. Su óptimo retrospectivo de octubre fue 299,99 M. Al cupo fijo de 3.943 contactos, la ganancia fue 293,07 M frente a 295,27 M de `n1_semillas`.
- **Mantener el target combinado en Nivel 1.** El multiclase elevó el AUC de octubre de 0,92782 a 0,92808, pero capturó 365 BAJA+2 frente a 367 al mismo cupo. El acumulado de ganancia también favoreció a `n1_semillas`. La comparación directa del multiclase contra el control 20% requeriría un cupo común. Las diferencias frente a referencias distintas no se suman.
- **Mantener la exclusión de entrenamiento para meses con más de 15 variables rotas.** La reparación se evalúa para scoring. En junio, con 47 variables rotas y 3.355 contactos, el forward fill pasó de 246,54 M a 255,34 M y de 308 a 316 BAJA+2. En febrero, con seis variables rotas y 4.796 contactos, la regla general bajó de 28,71 M a 23,21 M. El umbral tentativo de más de 20 variables rotas habría activado la contingencia solo en junio entre enero y agosto. Esa observación sirve para formular la regla y hace falta otro mes afectado para validarla.
- **Mantener las variables de nulos actuales.** La variante de columnas activas perdió 9,90 M en estos seis meses.

### Forward fill solo de estado

Al mismo cupo sumó **12,10 M** de enero a junio. El delta fue +1,10 M en enero, 0,00 M en febrero, −1,10 M en marzo, +2,20 M en abril, +1,10 M en mayo y +8,80 M en junio. Con su cupo operativo ganó **6,98 M** frente al control. En junio capturó 316 BAJA+2 frente a 308 con 3.355 contactos.

En el cierre de 2019 ganó **3,30 M en octubre**, **4,40 M en noviembre** y **5,50 M en diciembre** al mismo cupo. En octubre había 14 rotas y capturó tres BAJA+2 adicionales con 4.386 contactos. La simulación siguiente evalúa posibles umbrales de activación.

En el semestre contactó 24 BAJA+1 adicionales al mismo cupo. El AUC medio entre las dos bajas pasó de 0,4105 a 0,4073. La ganancia respalda seguir evaluando esta reparación para scoring.

### Comparación histórica de basal con stacking

En enero–junio de 2020, `stack_b12` superó a `basal_b12` en ganancia R2 acumulada por **38,9 M** con el modelo congelado y **48,0 M** con reentrenamiento. Con reentrenamiento ganó en los seis meses. La corrida usó cinco semillas y optimizó cada modelo por separado con agosto y octubre de 2019 como validación. Cada configuración usó su propia regla de corte, por lo que esta comparación complementa la ablación `m3_sin_stack` al mismo cupo. [Resumen original](https://github.com/AgustinBerna/pipeline/blob/experimento-senales/resultados/basal_b12_vs_stack_b12/resumen_final.txt).

### Simulación de roturas en septiembre y octubre de 2019

Se comparó forward fill solo de estado contra dejar las mismas columnas en `NaN`, al mismo cupo de **4.386 contactos**, con modelos fijos dentro de cada mes. La referencia de septiembre entrenó hasta julio y rellenó desde agosto. La de octubre entrenó hasta agosto y rellenó desde septiembre. Septiembre partió de 0 rotas y 152 columnas elegibles. Octubre partió de 14 rotas reales y 138 columnas adicionales elegibles. Dentro de cada semilla, los conjuntos de columnas simuladas fueron anidados.

Cada celda muestra el delta medio en millones de pesos y los deltas de las semillas 101, 202 y 303 entre paréntesis.

| Rotas totales | Septiembre | Octubre |
| ---: | ---: | ---: |
| 3 | -0,73 (-2,20 / -6,60 / +6,60) | — |
| 7 | -3,67 (-6,60 / -5,50 / +1,10) | — |
| 14 | +10,27 (+22,00 / -7,70 / +16,50) | +7,70 (+7,70 / +7,70 / +7,70) |
| 20 | +19,80 (+25,30 / +16,50 / +17,60) | +11,73 (+5,50 / +5,50 / +24,20) |
| 21 | +20,17 (+27,50 / +17,60 / +15,40) | +12,10 (+5,50 / +4,40 / +26,40) |
| 30 | +17,97 (+29,70 / +6,60 / +17,60) | +13,93 (+12,10 / +7,70 / +22,00) |
| 47 | +31,90 (+45,10 / +15,40 / +35,20) | +13,93 (+15,40 / +11,00 / +15,40) |
| 60 | +30,07 (+45,10 / +11,00 / +34,10) | +30,43 (+40,70 / +11,00 / +39,60) |
| 80 | +59,77 (+92,40 / +30,80 / +56,10) | +34,10 (+44,00 / +20,90 / +37,40) |

Con **20 o más rotas**, forward fill ganó en los **36 pares evaluados** entre ambos meses. En septiembre perdió en promedio con 3 y 7 rotas y con 14 dio resultados mixtos. En octubre, las 14 roturas reales dieron **+7,70 M** (374 a 381 BAJA+2). Ese caso fue idéntico en las tres semillas. El **+3,30 M** de la tabla anterior corresponde a la corrida del pipeline con reparación aplicada en el histórico.

Septiembre sin roturas simuladas capturó **340 BAJA+2** y ganó **253,38 M**. Con 80 rotas, aun reparando, capturó entre **313 y 324**. El delta positivo mide daño recuperado frente a dejar las columnas en NaN. Las corridas tardaron una mediana de **44,4 s por par** en septiembre y **44,7 s** en octubre. Septiembre terminó en **25,8 min**, con **5,5 min** de preparación.

**Decisión respaldada.** El forward fill solo de estado es una contingencia de scoring para roturas numerosas. **20 o más** es un gatillo candidato, el menor nivel probado con mejoras en todas las selecciones de ambos meses. Entre 14 y 20 quedan niveles sin probar y el beneficio depende de qué columnas fallen. La evidencia cubre dos fotos de 2019, con roturas principalmente simuladas, y se complementa con junio de 2020, donde ganó **8,80 M** con 47 rotas reales. La exclusión del entrenamiento por más de 15 rotas se mantiene como decisión separada.

### Estado de las pruebas

- `m3_sin_stack` ya tiene resultado: quitar las 39 variables de stacking y el Nivel 1 perdió 52,80 M en enero–junio de 2020, al mismo cupo. La repetición con diez semillas pareadas en enero–abril perdió 20,90 M. [Diseño y fuentes](evidencia/experimentos_presentacion.md#stacking-targets-y-reparación).
- La variante `baja2` cambia el target de Nivel 1 y queda pendiente incorporar su CSV comparativo. Las tres ablaciones del target y peso de M3 están resumidas en el [apartado de targets y pesos](#evidencia-detrás-de-los-targets-y-los-pesos).

Enero–junio ya se usó para analizar y seleccionar variantes. Para confirmar una mejora, fijar la variante y la regla de cupo antes de evaluar meses posteriores que todavía no hayan influido en la elección.

### Exclusión de octubre de 2019 del entrenamiento

La variante excluyó `201910` del entrenamiento de M3 y de los auxiliares de Nivel 1, conservando octubre como foto histórica para construir variables. El control y la variante usaron M3 con 20% de `CONTINUA` y el mismo cupo por mes, determinado con la regla histórica del control.

| Mes | N | BAJA+2 control / sin octubre | BAJA+1 control / sin octubre | Ganancia control / sin octubre (M$) | Δ (M$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noviembre 2019 | 4.387 | 454 / 454 | 453 / 453 | 378,76 / 378,76 | 0,00 |
| Diciembre 2019 | 4.536 | 387 / 384 | 558 / 565 | 300,96 / 297,66 | −3,30 |

Noviembre empató, como se esperaba: en ambos casos el último mes elegible era septiembre. Diciembre fue el primer mes afectado. Excluir octubre capturó tres `BAJA+2` menos y el AUC pasó de 0,94177 a 0,94127. En esta corrida, la evidencia favorece conservar octubre con sus 14 roturas detectadas y el tratamiento habitual de calidad. La comparación mide la exclusión de la foto del entrenamiento. [CSV de la corrida local](evidencia/exclusion_octubre_cierre_2019.csv).

## Ampliación de evidencia para la presentación

El [resumen de experimentos](evidencia/experimentos_presentacion.md) incorpora Ridge, la definición de las variables de ausencia probadas, el barrido de pesos M3/M4, los aprendizajes de pandemia y sus límites. La [comparación posterior de muestreo M3/M4](evidencia/submuestreo_m3_m4_20261210.md) evalúa nueve combinaciones y mide el tiempo mensual completo. Las mejoras de corridas con controles distintos no se suman.
