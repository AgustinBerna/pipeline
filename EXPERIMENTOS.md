# Experimentos de señales y calidad

El control es M3 con stacking y retención del 20% de `CONTINUA` en el entrenamiento final. La evaluación sigue el orden mensual y usa etiquetas maduras hasta `t−2`. En cada comparación se usa el cupo mensual de la referencia para ambos rankings. Las diferencias están expresadas en millones de pesos.


## Qué evalúa cada experimento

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
| `ridge_oct_dic_2019` | Control 20% con `NaN` nativos en la entrada de M3 | `IterativeImputer(BayesianRidge)` congelado (ajustado en marzo–agosto 2019) y móvil (ventana de 6 meses), 3 semillas, mismo cupo causal | Si imputar toda la matriz final de M3 con Ridge mejora la ganancia en octubre–diciembre de 2019. |
| `ridge_vs_ffill_2020` | Control 20% con `NaN` nativos (paridad exacta con `main`) | `ffill_solo_estado` vs. `ridge_congelado` (ajustado en mayo–octubre 2019 con `clip` a `[min, max]` del train, `0 inf`), 3 semillas, mismo cupo causal | Comparación directa entre imputación con Ridge y forward fill solo de estado en enero–junio de 2020. |
| `m3_sin_stack` | Control 20% con Nivel 1 y 39 variables de stacking | Omite el Nivel 1 y sus 39 variables. Conserva target, hiperparámetros, semillas y muestreo de M3 (3 semillas en 2019–2020 y 10 semillas pareadas en enero–abril 2020) | Aporte aislado del stacking al mismo cupo, estabilidad entre semillas y tiempo necesario para generarlo. |
| `proxies_baja2` | Control 20% (`M3`, `1.127,36 M` en `202001–202006`) | 9 familias OOT diseñadas en `201908–201912` y evaluadas blind en `202001–202006`: re-ranker `internet=0`, Bayes `p_M3 × q(X)`, residual LightGBM (`init_score`), lags faltantes de tarjetas/canales, 3-clases Softmax, blend `B2_sin_B1`, ventana corta, ExtraTrees y acompañantes inmunes | Si se puede mejorar la ganancia explotando diferencias de prevalencia `BAJA+2` vs. `BAJA+1` (`internet=0`, tarjetas, mora) con un modelo adicional o features extra. |

## Evidencia detrás de los targets y los pesos

**Nivel 1.** Las dos ramas conservan el target binario combinado `BAJA+1 + BAJA+2` para construir una señal general de riesgo. En enero de 2020, la rama larga del control ordenó `BAJA+2` por encima de `CONTINUA` con AUC **0,9371**, y `BAJA+1` por encima de `CONTINUA` con AUC **0,9598**. La separación entre las dos bajas fue más débil (AUC **0,5844** con `BAJA+1` como positivo). La rama multiclase se probó para aportar esa distinción. Frente a `n1_semillas`, perdió **4,40 M** de enero a junio de 2020 al mismo cupo, pese a mejorar levemente el AUC global de octubre. La variante `baja2` aísla el target exclusivo en Nivel 1. Falta incorporar su CSV comparativo para cuantificar su efecto.

**Nivel 2 (M3).** El control entrena con ambas bajas como positivas y pondera más a `BAJA+2`. Las ablaciones siguientes mantienen las señales combinadas de Nivel 1. Cada fila compara la variante contra el control combinado en los seis meses de enero a junio de 2020.

| Variante de M3 | Cambio | Δ ganancia al mismo N | Δ ganancia con cupo propio de la variante | BAJA+1 evitadas al mismo N | AUC BAJA+2 vs. BAJA+1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Control combinado | Peso de `BAJA+2` de 1,3952× | — | — | — | 0,4105 |
| [`m3_b2_exacto`](resultados/ablaciones_m3/m3_b2_exacto.csv) | Solo `BAJA+2` positiva. `BAJA+1` queda como negativa con peso ajustado por el muestreo | −35,20 M | −8,33 M | 62 | 0,4528 |
| [`m3_b2_sin_b1`](resultados/ablaciones_m3/m3_b2_sin_b1.csv) | Excluye `BAJA+1` del entrenamiento | −15,40 M | −9,57 M | 44 | 0,4340 |
| [`m3_b2_peso3`](resultados/ablaciones_m3/m3_b2_peso3.csv) | Conserva ambas bajas positivas y sube el peso de `BAJA+2` a 3× | −2,20 M | −1,57 M | 19 | 0,4162 |

El AUC de la última columna promedia los seis AUC mensuales calculados únicamente entre las dos bajas, con `BAJA+2` como positivo. Las tres alternativas mejoraron esa métrica y dejaron menos `BAJA+1` en el top N. Las tres perdieron ganancia, incluso con sus cupos operativos. Eso respalda mantener el target combinado y el peso vigente entre las configuraciones probadas.

**Origen del peso 1,3952×.** Salió del trial **67 de 100** de Optuna para `M3_stack_v2`, con valor exacto **1,395211705451931** y AUC medio **0,92056** para `BAJA+2`. El peso por fila se optimizó conjuntamente con rondas, regularización, decaimiento temporal y otros parámetros. Se fija para los reentrenamientos mensuales. La comparación con 3× mide un cambio aislado de peso. Agosto y octubre de 2019 participaron en la selección del trial, por lo que octubre es validación para esa BO original.

**Otras decisiones.** Se conserva el 20% de `CONTINUA` porque al subir a 40% la ganancia cayó **1,10 M** al mismo cupo en enero–junio. El pipeline usa percentiles monetarios mensuales junto con montos nominales. La evidencia reunida aquí no incluye una comparación controlada con deflactación por IPC. Los resultados de semillas, lags, nulos y forward fill están en [tabla de resultados](#resultados-al-mismo-cupo).

**Reparación de variables rotas.** El forward fill solo de estado ganó **12,10 M** al mismo cupo y **6,98 M** con su cupo operativo frente al control 20% entre enero y junio de 2020. En junio, con 47 rotas, sumó **8,80 M**. En las simulaciones de septiembre y octubre de 2019, ganó los **36 pares** con **20 o más rotas** al mismo cupo. Ese nivel queda como gatillo candidato de scoring. [Detalle](#simulación-de-roturas-en-septiembre-y-octubre-de-2019).

## Resultados al mismo cupo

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
| `m3_sin_stack` | Omite el Nivel 1 y las 39 variables `stk_*` (1.515 cols) | Control 20% | +6,60 | −52,80 |

## Decisiones

- **Mantener M3 con retención del 20% como referencia.** Subir al 40% o sumar semillas en Nivel 1 no mejoró la ganancia acumulada frente al control en este tramo.
- **Mantener sin lags la rama larga de Nivel 1.** Con lags se ganaron 7,70 M en enero–marzo y se perdieron 37,40 M en abril–junio. Al excluir junio se sigue perdiendo 16,50 M. Su óptimo retrospectivo de octubre fue 299,99 M. Al cupo fijo de 3.943 contactos, la ganancia fue 293,07 M frente a 295,27 M de `n1_semillas`.
- **Mantener el target combinado en Nivel 1.** El multiclase elevó el AUC de octubre de 0,92782 a 0,92808, pero capturó 365 BAJA+2 frente a 367 al mismo cupo. El acumulado de ganancia también favoreció a `n1_semillas`. La comparación directa del multiclase contra el control 20% requeriría un cupo común. Las diferencias frente a referencias distintas no se suman.
- **Mantener la exclusión de entrenamiento para meses con más de 15 variables rotas.** La reparación se evalúa para scoring. En junio, con 47 variables rotas y 3.355 contactos, el forward fill pasó de 246,54 M a 255,34 M y de 308 a 316 BAJA+2. En febrero, con seis variables rotas y 4.796 contactos, la regla general bajó de 28,71 M a 23,21 M. El umbral tentativo de más de 20 variables rotas habría activado la contingencia solo en junio entre enero y agosto. Esa observación sirve para formular la regla y hace falta otro mes afectado para validarla.
- **Mantener las variables de nulos actuales.** La variante de columnas activas perdió 9,90 M en estos seis meses.
- **Mantener el stacking Nivel 1 → Nivel 2 en M3.** Sacar las 39 variables `stk_*` perdió **52,80 M** en enero–junio de 2020 (**52,11 M** con cupo propio) y **17,60 M** en el cierre de 2019, ahorrando apenas **18,3 s/mes** (~5%). Al subir a **10 semillas pareadas** en enero–abril de 2020, la brecha se amplió de **−14,30 M** (3 sem) a **−20,90 M** (10 sem), con el stacking ganando **29/40** pares semilla×mes (**10/10** en febrero y **10/10** en abril).
- **No agregar re-ranking externo por `internet=0` ni separadores agresivos `BAJA+2` vs. `BAJA+1`.** Aunque en los meses pre-pandemia (`201908–202001`) los modelos bayesianos, residuales y 3-clases sumaron entre **+15 M** y **+23 M**, todos perdieron en `202002–202005` (**−7,7 M** a **−64,9 M**) por el corrimiento temporal `BAJA+1 ↔ BAJA+2` durante ASPO y la inversión de `Visa_delinquency` por moratoria BCRA. El target combinado `BAJA+1 + BAJA+2` de M3 resultó inmune a ese corrimiento.

## Forward fill solo de estado

Al mismo cupo sumó **12,10 M** de enero a junio. El delta fue +1,10 M en enero, 0,00 M en febrero, −1,10 M en marzo, +2,20 M en abril, +1,10 M en mayo y +8,80 M en junio. Con su cupo operativo ganó **6,98 M** frente al control. En junio capturó 316 BAJA+2 frente a 308 con 3.355 contactos.

En el cierre de 2019 ganó **3,30 M en octubre**, **4,40 M en noviembre** y **5,50 M en diciembre** al mismo cupo. En octubre había 14 rotas y capturó tres BAJA+2 adicionales con 4.386 contactos. La simulación siguiente evalúa posibles umbrales de activación.

En el semestre contactó 24 BAJA+1 adicionales al mismo cupo. El AUC medio entre las dos bajas pasó de 0,4105 a 0,4073. La ganancia respalda seguir evaluando esta reparación para scoring.

## Comparación histórica de basal con stacking

En enero–junio de 2020, `stack_b12` superó a `basal_b12` en ganancia R2 acumulada por **38,9 M** con el modelo congelado y **48,0 M** con reentrenamiento. Con reentrenamiento ganó en los seis meses. La corrida usó cinco semillas y optimizó cada modelo por separado con agosto y octubre de 2019 como validación. Cada configuración usó su propia regla de corte, por lo que esta comparación complementa la ablación `m3_sin_stack` al mismo cupo. [Resumen original](resultados/basal_b12_vs_stack_b12/resumen_final.txt).

## Simulación de roturas en septiembre y octubre de 2019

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

## Imputación con Ridge vs. forward fill solo de estado

Se evaluó imputar la matriz final de M3 (1.554 columnas) con `StandardScaler + IterativeImputer(BayesianRidge)` (`15.000` filas, `max_iter=3`, `15` vecinos, `skip_complete=True`), manteniendo intactos Nivel 1, hiperparámetros de M3, 20% de `CONTINUA` y las tres semillas (`101, 202, 303`) al mismo cupo causal del control.

### 1. Cierre 2019 (`201910–201912`): `control` vs. `ridge_congelado` vs. `ridge_movil`

En esta corrida local se contrastó `ridge_congelado` (ajustado una vez en marzo–agosto de 2019) contra `ridge_movil` (reajustado con ventana de 6 meses) y `control`. Archivos: [`oct_dic_2019_resumen.csv`](resultados/ridge_vs_ffill/oct_dic_2019_resumen.csv), [`oct_dic_2019_resumen_mensual.csv`](resultados/ridge_vs_ffill/oct_dic_2019_resumen_mensual.csv), [`oct_dic_2019_pareados.csv`](resultados/ridge_vs_ffill/oct_dic_2019_pareados.csv) y [`oct_dic_2019_metricas.csv`](resultados/ridge_vs_ffill/oct_dic_2019_metricas.csv).

| Mes | `control` (ens) | `ridge_congelado` (ens) | `ridge_movil` (ens) | Δ `congelado − ctrl` | Δ `móvil − ctrl` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `201910` *(14 rotas)* | 286,22 M | **296,12 M** | **296,12 M** | +9,90 M | +9,90 M |
| `201911` *(sano)* | 386,10 M | **392,70 M** | 387,20 M | +6,60 M | +1,10 M |
| `201912` *(sano)* | **302,17 M** | 298,87 M | 299,97 M | −3,30 M | −2,20 M |
| **Total 3 meses** | **974,49 M** | **987,69 M** | **983,29 M** | **+13,20 M** | **+8,80 M** |
| **Gan. óptima 3m** | 1.002,71 M | **1.006,41 M** | 1.004,27 M | +3,70 M | +1,56 M |
| **AUC medio 3m** | **0,9332** | 0,9323 | 0,9325 | −0,0009 | −0,0007 |

**Hallazgo numérico en `ridge_movil`.** Sin acotar rangos, el ajuste móvil de `201911` produjo **`204.307` valores `inf`** por overflow al castear extrapolaciones a `float32`, lo que explicó su caída frente a `ridge_congelado` en ese mes (−5,13 M promedio entre semillas). En `201912`, ya sin infinitos, ambos Ridge perdieron frente al control (`−3,30 M` y `−2,20 M`).

### 2. Backtest `202001–202006`: `control` vs. `ffill_solo_estado` vs. `ridge_congelado` (con `clip`)

Para evaluar la generalización en 2020 sin riesgo de overflow, `ridge_congelado` se ajustó una sola vez en `201905–201910` acotando las imputaciones al rango `[min, max]` observado en train (**`0` infinitos** verificados en las 18 matrices `201901–202006`) y se comparó al mismo cupo causal de `main` contra `control` y `ffill_solo_estado`. El control reprodujo exactamente el benchmark de producción (`1.127,36 M` y `1.609 BAJA+2`). Archivos: [`ene_jun_2020_resumen_ensemble.csv`](resultados/ridge_vs_ffill/ene_jun_2020_resumen_ensemble.csv) y [`ene_jun_2020_metricas.csv`](resultados/ridge_vs_ffill/ene_jun_2020_metricas.csv).

| Mes | `control` | `ffill_solo_estado` | `ridge_congelado` | `FF − ctrl` | `Ridge − ctrl` | `Ridge − FF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `202001` | 261,55 M | **263,75 M** | 262,65 M | +2,20 M | +1,10 M | −1,10 M |
| `202002` *(6 rotas)* | **26,51 M** | 25,41 M | 21,01 M | −1,10 M | −5,50 M | −4,40 M |
| `202003` | 164,45 M | **165,55 M** | 161,15 M | +1,10 M | −3,30 M | −4,40 M |
| `202004` | **185,18 M** | 182,98 M | **185,18 M** | −2,20 M | 0,00 M | +2,20 M |
| `202005` | **241,97 M** | 238,67 M | 238,67 M | −3,30 M | −3,30 M | 0,00 M |
| `202006` *(47 rotas)* | 247,69 M | **253,19 M** | 249,89 M | **+5,50 M** | +2,20 M | **−3,30 M** |
| **Total 6 meses** | **1.127,36 M** | **1.129,56 M** | **1.118,56 M** | **+2,20 M** | **−8,80 M** | **−11,00 M** |
| **Gan. óptima 6m** | 1.201,56 M | **1.210,35 M** | 1.208,74 M | **+8,79 M** | +7,18 M | −1,61 M |
| **`BAJA+2` (6m)** | 1.609 | **1.611** | 1.601 | +2 | −8 | −10 |
| **AUC medio 6m** | 0,9382 | **0,9407** | 0,9383 | **+0,0025** | +0,0001 | **−0,0024** |

**Decisión respaldada.** Se descarta la imputación con Ridge sobre la matriz final de M3: la mejora observada en `201910–201911` no generalizó a `202001–202006`, donde perdió **8,80 M** frente al control y **11,00 M** frente a `ffill_solo_estado` (sumando además ~45–59 s por matriz transformada y riesgo de overflow sin acotación). En junio de 2020 (47 rotas), `ffill_solo_estado` superó a ambos (+5,50 M vs. control y AUC **0,9319** vs. 0,9142 del control y 0,9163 de Ridge) porque rescata también la foto estática de Nivel 1. En los cinco meses sanos o con pocas rotas (`202001–202005`), el control con `NaN` nativos rindió por encima de ambas imputaciones (`879,67 M` vs. `876,37 M` de `ffill` y `868,67 M` de Ridge), reforzando que `ffill_solo_estado` debe reservarse como contingencia de scoring ante roturas masivas (`>= 20` columnas rotas).

## Señal de actividad digital y re-ranking local

En enero de 2020, la tasa de `BAJA+2` fue 1,81% en `internet=0` y 0,22% en `internet=1`. La logística auxiliar usa internet, home banking, app, `ctrx_quarter` y cambios respecto del mes anterior. El score se generó para cada foto con etiquetas maduras hasta t−2.

**Agregar el score como feature de M3.** Se mantuvieron semillas 101, 202 y 303, cupo común y la configuración de M3. AP es *average precision* para `BAJA+2`.

| Mes | N | BAJA+2 control → variante | Δ ganancia | AP control → variante |
| --- | ---: | ---: | ---: | ---: |
| Octubre 2019 | 4.450 | 378 → 376 | −2,20 M | 0,14291 → 0,14691 |
| Diciembre 2019 | 4.579 | 389 → 391 | +2,20 M | 0,12430 → 0,12449 |
| Enero 2020 | 4.689 | 360 → 357 | −3,30 M | 0,14236 → 0,14138 |
| Febrero 2020 | 4.796 | 141 → 143 | +2,20 M | 0,04970 → 0,04952 |

El ensamble perdió **1,10 M** acumulados en los cuatro meses. La mejora de AP de octubre convivió con una pérdida al cupo de campaña.

**Re-ranking de los puestos 3.000–6.000.** En el ranking M3 de enero guardado por separado, recalculamos dentro de esa banda la prioridad como 75% percentil de M3 más 25% percentil de la logística entrenada hasta noviembre de 2019. El orden fuera de la banda se conservó. La AP se calculó sobre ambos órdenes con desempate determinista.

| N | BAJA+2 original → re-ranking | Nuevas / perdidas | Δ ganancia |
| ---: | ---: | ---: | ---: |
| 3.000 | 324 → 324 | 0 / 0 | 0,00 M |
| 3.500 | 332 → 334 | 3 / 1 | +2,20 M |
| 4.000 | 340 → 343 | 5 / 2 | +3,30 M |
| 4.500 | 351 → 350 | 1 / 2 | −1,10 M |
| 4.689 | 352 → 352 | 0 / 0 | 0,00 M |
| 4.870 (cupo del archivo) | 354 → 353 | 1 / 2 | −1,10 M |
| 5.000 | 356 → 357 | 3 / 2 | +1,10 M |
| 5.500 | 367 → 367 | 3 / 3 | 0,00 M |
| 6.000 | 372 → 372 | 0 / 0 | 0,00 M |

La AP pasó de **0,141239 a 0,141266**. La banda puede rescatar bajas cerca de ciertos cortes, pero este piloto perdió al cupo operativo. El ranking de base de este piloto corresponde a otra corrida y sus capturas difieren del control de la tabla anterior. Para seguir, fijar la banda relativa al cupo mensual y el peso en desarrollo. Evaluar la misma regla en otros meses y semillas, con ganancia al cupo como métrica principal y AP como diagnóstico. Mantener el ranking productivo con la evidencia actual.

## Ablación `m3_sin_stack` (3 semillas 2019–2020 y 10 semillas pareadas en enero–abril 2020)

Se evaluó apagar completamente el Nivel 1 y las 39 variables de trayectoria `stk_*` (`stacking.USAR_STACKING = False`, dejando las 1.515 columnas directas de M3), conservando intactos el target combinado (`peso_b2 = 1,3952×`), los hiperparámetros (`CFG_STACK_V2`), el 20% de `CONTINUA` y la política `siempre`.

### 1. Corrida completa con 3 semillas (`202001–202006` y cierre `201910–201912`)

Ejecutada con [`exp_senales.py`](exp_senales.py) en clones aislados (`control 0.20` vs. `m3_sin_stack 0.20`). El control reprodujo exactamente el benchmark de producción (`1.127,36 M` y `1.609 BAJA+2`). Archivos: [`m3_sin_stack_vs_control_020.csv`](resultados/m3_sin_stack/m3_sin_stack_vs_control_020.csv) y [`m3_sin_stack_vs_control_020_cierre_2019.csv`](resultados/m3_sin_stack/m3_sin_stack_vs_control_020_cierre_2019.csv).

| Mes | Cupo `N` | `BAJA+2` Control | `BAJA+2` Sin Stack | AUC Control | AUC Sin Stack | Gan. Control (M) | Gan. Sin Stack (M) | Δ Sin − Ctrl (M) | Δ Ópt. Retrosp. (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `202001` | 4.689 | 355 | 358 | 0,9402 | 0,9412 | 261,55 | 264,85 | +3,30 | −2,24 |
| `202002` | 4.796 | 144 | 137 | 0,9539 | 0,9532 | 26,51 | 18,81 | −7,70 | −5,02 |
| `202003` | 4.100 | 252 | 249 | 0,9461 | 0,9441 | 164,45 | 161,15 | −3,30 | +3,37 |
| `202004` | 3.346 | 252 | 246 | 0,9353 | 0,9325 | 185,19 | 178,59 | −6,60 | −18,69 |
| `202005` | 3.001 | 295 | 271 | 0,9391 | 0,9384 | 241,97 | 215,57 | −26,40 | −15,10 |
| `202006` | 3.433 | 311 | 300 | 0,9142 | 0,9155 | 247,69 | 235,59 | −12,10 | −9,92 |
| **Total 2020** | — | **1.609** | **1.561** | **0,9382** | **0,9375** | **1.127,36** | **1.074,56** | **−52,80 M** | **−47,60 M** |

- **Cupo operativo propio:** `m3_sin_stack` sumó **1.075,25 M** (**−52,11 M** vs. control).
- **Cierre 2019 (`201910–201912`, fuera del acumulado 2020):** `m3_sin_stack` perdió **17,60 M** acumulados (`+6,60 M` en `201910`, `−18,70 M` en `201911`, `−5,50 M` en `201912`), y el control con stacking ganó **3 de 3 meses en AUC** (`0,9274 / 0,9295 / 0,9426` vs. `0,9256 / 0,9249 / 0,9398`) y **3 de 3 meses en ganancia óptima retrospectiva** (`+16,78 M` acumulados).
- **Costo operativo del Nivel 1:** en esta máquina (12 hilos), `control` promedió **361,5 s/mes** (`máx 371,4 s`) frente a **343,2 s/mes** (`máx 351,5 s`) sin stacking: ahorrar apenas **18,3 s/mes (~5%)** cuesta **52,80 M** en enero–junio de 2020.

### 2. Verificación con 10 semillas pareadas en enero–abril 2020 (`202001–202004`)

Para verificar si la diferencia en los primeros cuatro meses (`−14,30 M` con 3 semillas, incluyendo el `+3,30 M` de enero) era ruido muestral, se corrieron **10 semillas pareadas** (`101, 202, …, 1010`) con idéntico muestreo `20% CONTINUA` por semilla y mismo cupo `N` del control. La corrida reprodujo bit a bit el ensamble de 3 semillas (`637,70 M` vs. `623,40 M`). Archivos: [`multiseed_ene_abr_ensambles.csv`](resultados/m3_sin_stack/multiseed_ene_abr_ensambles.csv) y [`multiseed_ene_abr_por_semilla.csv`](resultados/m3_sin_stack/multiseed_ene_abr_por_semilla.csv).

| Ensamble (`202001–202004`) | Con Stack (M / `B+2`) | Sin Stack (M / `B+2`) | Δ Sin − Con (M) | AUC Con vs. Sin | Ópt. Retrosp. Con vs. Sin (M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3 semillas** (`101..303`) | 637,70 (1.003) | 623,40 (990) | −14,30 | 0,9439 vs. 0,9427 | 701,10 vs. 678,52 (−22,58) |
| **5 semillas** (`101..505`) | 638,80 (1.004) | 623,40 (990) | −15,40 | 0,9439 vs. 0,9427 | 700,99 vs. 678,33 (−22,66) |
| **10 semillas** (`101..1010`) | **639,90 (1.005)** | 619,00 (986) | **−20,90** | **0,9438** vs. 0,9428 | **700,96** vs. 677,30 (**−23,66**) |

| Mes (`N`) | Δ 3 sem | Δ 5 sem | Δ 10 sem | Media por semilla (10 pares) | Victorias Con / Empate / Sin |
| --- | ---: | ---: | ---: | ---: | ---: |
| `202001` (4.689) | +3,30 M | +1,10 M | +2,20 M | −0,11 ± 2,29 M | 3 / 4 / 3 |
| `202002` (4.796) | −7,70 M | −6,60 M | −6,60 M | −8,47 ± 3,67 M | **10 / 0 / 0** |
| `202003` (4.100) | −3,30 M | −2,20 M | −5,50 M | −2,31 ± 3,68 M | 6 / 1 / 3 |
| `202004` (3.346) | −6,60 M | −7,70 M | −11,00 M | −8,80 ± 3,67 M | **10 / 0 / 0** |
| **Total 40 pares** | **−14,30 M** | **−15,40 M** | **−20,90 M** | **−4,92 M/mes** | **29 / 5 / 6** |

**Decisión respaldada.** Al aumentar de 3 a 5 y 10 semillas la ventaja del stacking se consolida y amplía (`−14,30 M → −15,40 M → −20,90 M` en enero–abril): en enero hubo tres victorias por variante y cuatro empates, con el óptimo retrospectivo a favor del stacking en los tres tamaños, mientras febrero y abril muestran superioridad del stacking en **10 de 10 semillas**. Se conserva el stacking Nivel 1 → Nivel 2 en M3.

## Proxies de `BAJA+2` vs. `BAJA+1` (`internet=0`, tarjetas, mora y modelos acompañantes)

Se investigó con protocolo estricto *out-of-time* (`GAP = 2`) si explotar diferencias de prevalencia entre `BAJA+1` y `BAJA+2` en `internet == 0` u otras variables proxy —mediante un modelo adicional sencillo o incorporando lags faltantes en `features.py`— mejora la ganancia de M3. Todo el diseño y selección se realizó exclusivamente sobre **2019 (`201903–201912`, 5 meses OOT `201908–201912`)**, y las estrategias ganadoras se evaluaron a ciegas sobre **`202001–202006`** al mismo cupo `N` del control (`1.127,36 M`, `1.609 BAJA+2`, `Opt = 1.201,56 M`). Archivos: [`eda_2019_b2_vs_b1_proxies.csv`](resultados/proxies_baja2/eda_2019_b2_vs_b1_proxies.csv), [`stage4_2020_blind_bayes_results.csv`](resultados/proxies_baja2/stage4_2020_blind_bayes_results.csv), [`stage5b_residual_2020_blind.csv`](resultados/proxies_baja2/stage5b_residual_2020_blind.csv) y [`resumen_2020_blind.csv`](resultados/proxies_baja2/resumen_2020_blind.csv).

### 1. Diagnóstico en 2019 y hallazgo de ruptura en pandemia (`202002–202005`)

- **`internet == 0`:** a nivel global multiplica la tasa de `BAJA+2`, pero M3 ya recibe `internet` cruda y su poder separador entre `BAJA+2` y `BAJA+1` en 2019 fue mínimo (`AUC = 0,512`; `internet_lag1 = 0,525`). En la **frontera del cupo (`Top 2%–3%`)**, `internet == 0` invirtió su signo en `202001–202005` (`2,15%` de `BAJA+2` frente a `3,04%` en `internet == 1`), cayó en prevalencia (`10,3%` en 2019 → `6,5%` en `202008`) y llegó **100% rota en `202006`**.
- **Proxies reales en 2019 (`201903–201910`):** al escanear las 152 variables base y las **54 columnas sin lags en `features.py`** (`Visa_*`, `Master_*`, `internet`, `active_quarter`, `cdescubierto_preacordado`, `tcallcenter`, `thomebanking`, `tmobile_app`), los discriminadores consistentes `8/8` meses de `BAJA+2` vs. `BAJA+1` fueron `stk_zlogit` (`0,401`), `Visa_status` (`0,403`), `Master_status` (`0,410`), `cproductos_delta2` (`0,595`), `ctarjeta_visa` (`0,592`), `cdescubierto_preacordado` (`0,586`) y `Visa_delinquency` / `Visa_delinquency_delta2` (principal señal residual dentro del Top 6% de M3 en 2019, `r = +0,102`, `5/5` meses).
- **Ruptura de `Visa_delinquency` y corrimiento `BAJA+1 ↔ BAJA+2` en pandemia:** en `201901–202001`, `Visa_delinquency > 0` tenía `10,5%–13,6%` de `BAJA+2`, pero con la moratoria BCRA colapsó a **`1,29%` (`202003`), `0,31%` (`202004`) y `0,34%` (`202005`)** (por debajo del promedio de la cartera), presentando además picos estacionales 5× sin alerta en `201903`, `201906`, `201909`, `202005` (`3,28%`) y **`202008` (`2,77%`)**. Simultáneamente, durante el ASPO las bajas se desplazaron un mes (`202002` cayó a `213` `BAJA+2`; `202003` a `213` `BAJA+1`): perfiles típicos de `BAJA+1` quedaron un mes más en cartera y se convirtieron en `BAJA+2`.

| Mes | `n(BAJA+2)` | `n(BAJA+1)` | `AUC(B2vB1) Visa_status` | `AUC(B2vB1) cproductos` | `AUC(B2vB1) internet` | `AUC(B2vB1) Visa_delinq` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `201908–202001` *(normal)* | 521–791 | 548–798 | 0,35–0,43 | 0,57–0,60 | 0,49–0,53 | 0,53–0,57 |
| `202002` *(ASPO en abr)* | **213** | 524 | 0,313 | 0,694 | 0,553 | 0,583 |
| `202003` *(ASPO en abr)* | 398 | **213** | 0,345 | **0,508** | **0,457** | 0,508 |
| `202004` *(cuarentena)* | 524 | 399 | **0,454** | 0,566 | 0,512 | **0,497** |
| `202005` *(cuarentena)* | 566 | 527 | **0,460** | 0,556 | **0,432** | **0,492** |
| `202006` *(47 rotas)* | 610 | 584 | 0,412 | 0,591 | `NaN` (rota) | 0,524 |

### 2. Resultados comparativos de las 9 familias (`201908–201912` diseño vs. `202001–202006` blind)

| # | Estrategia / Modelo adicional | Costo extra/mes | `201908–201912` (5m) ΔGan / ΔOpt / W | `202001–202006` (6m) ΔGan / ΔOpt / W | Lectura |
| --- | --- | --- | ---: | ---: | --- |
| 1 | Re-ranker logístico `internet=0` (Top 8%) | `< 0,2 s` | *(invierte signo en 2020)* | **−19,80 M** / — / `0/6` | Empeora la frontera en 2020 y se rompe en `202006`. |
| 2 | Bayes `p_M3 × q(X)` solo `internet` (`C1`) | `< 0,2 s` | +8,80 M / −6,71 M / `3/5` | **−20,90 M** / −8,46 M / `0/6` | Sin poder separador suficiente (`AUC_q = 0,517`). |
| 3 | Bayes `p_M3 × q(X)` multi-proxy (`F2d`, Logit + LGB d3, `AUC_q = 0,66–0,70`) | `~2,4 s` | **+23,10 M** / **+10,31 M** / **`5/5`** | **−18,70 M** / −14,51 M / `1/6` | Entrenado solo en `B1` vs. `B2` premia rasgos sanos y promueve `CONTINUA` en fronteras de baja tasa de churn. |
| 4 | Residual LightGBM `init_score = cal(logit_M3)` (`R2`, `y = BAJA+2` en Top 10%) | `~1 s` | **+15,40 M** / **+8,38 M** / **`3/3`** *(10–12)* | **−7,70 M** a **−11,00 M** / −6,01 M / `1–2/6` | Gana en `201910–202001` (`+18,7 M`), pero cae en `202003–202005` por ruptura de `Visa_delinquency`. |
| 5 | Lags faltantes tarjetas/canales (`H1`) e interacciones `internet=0` (`H6`) dentro de M3 | `+10 s` | `+2,20 M` (`H1`) / `0,00 M` (`H6`) · ΔOpt `−2,4` a `−3,3 M` | *(descartadas en 2019)* | M3 ya captura esa señal vía dominio + `stk_*`; no mejoró el óptimo en 2019. |
| 6 | Acompañantes `H3_corto (4m)` y `H4_extratrees` (blends con M3) | `~2 min` | `+4,4` a `+8,8 M` · ΔOpt `−0,2` a `−7,2 M` | *(descartadas en 2019)* | Menor AUC y menor ganancia óptima que M3. |
| 7 | 3-Clases Softmax `H2_mc`: `P(B2) + 0,35·P(B1)` (solo o blend 50% con M3) | `~4,5–7 min` | **+12,10 M** / **+19,50 M** / **`4/5`** | **−11,00 M** (5s) / +0,92 M opt / `2/6` | Mejor en meses normales (`+17,6 M` en `201908–202001`), pierde `−8,8 M` en `202005` al penalizar `B1`. |
| 8 | Blend `0,50·M3 + 0,50·H5_b2_sin_b1` (`solo B2`) | `~4,5 min` | **+13,20 M** / +2,56 M / `3/5` | **−7,70 M** (3s) / +2,09 M opt / `1/6` | Gana `+5,5 M` en `202001`, pierde `−7,7 M` en `202005`. |
| 9a | Blend inmune `0,75·M3 + 0,25·H2_mc(P(B2)+P(B1))` | `~4,5–7 min` | **+6,60 M** / −0,87 M / `3/5` | **0,00 M** / **+3,76 M** opt / `3/6` *(AUC +0,00015)* | Única variante que sumó en 2019 sin perder en 2020 al conservar la unión `BAJA+1 + BAJA+2`. |
| 9b | Acompañantes livianos inmunes (`S1_logit` y `S2_histgb`, 118 cols invariantes) | `3–22 s` | `+4,4` a `+5,5 M` · ΔOpt `−3,8` a `−5,0 M` | **−4,40 M** a **−9,90 M** / `0,0` a `−0,7 M` opt | Demasiado débiles frente a M3 (`AUC −0,004` a `−0,009`). |

**Decisión respaldada.** Se descarta incorporar proxies externos de `internet == 0` o re-rankers orientados a penalizar `BAJA+1`: aunque mejoran los meses estables (`201908–202001`), resultan frágiles ante corrimientos de calendario (`BAJA+1 ↔ BAJA+2`) y cambios regulatorios (`Visa_delinquency`). Se mantiene el target combinado `BAJA+1 + BAJA+2` de M3 como estrategia principal por su robustez frente a shocks de régimen.

## Selección causal de pesos del Ensemble M5 (`M3 + M4`) — `PROB` vs. `RANK`

Para validar la ponderación oficial **`M5 = 0,60 · M3 + 0,40 · M4`** sin fuga de 2020, se ejecutó un barrido completo (`w_M4 ∈ {0,00, …, 1,00}`, modos `PROB` y `RANK`, con bootstrap pareado `B=300`) mediante [`exp_pesos_m5_2019.py`](exp_pesos_m5_2019.py). El informe completo y el CSV están en [`resultados/pesos_m5_m3_m4/RESUMEN_PESOS_M5.md`](resultados/pesos_m5_m3_m4/RESUMEN_PESOS_M5.md) y [`resultados/pesos_m5_m3_m4/resumen_pesos_m5.csv`](resultados/pesos_m5_m3_m4/resumen_pesos_m5.csv).

| Bloque temporal | Modo | `M3 solo` (`1,0/0,0`) | `M4 solo` (`0,0/1,0`) | **`M5 (0,60/0,40)`** | Δ M5 vs M3 (Gan ópt) | AUC M3 → M5 | `P(Δ>0)` boot |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **A. Pre-2020 estricto** (`201908–201910`, 0 bytes 2020) | `PROB` | 759,28 M | 754,88 M | **758,17 M** | −1,1 M (−0,2 M opt) | 0,91898 → **0,92044** | 44,3% |
| **B1. Cierre Q4 2019** (`201910–201912`, train `≤ 201910`) | `PROB` | 979,52 M | 968,52 M | **983,92 M** | **+4,4 M (+3,51 M opt)** | 0,93256 → **0,93342** | 68,0% |
| **B2. Todo 2019** (`201908–201912`, 5m, train `≤ 201910`) | `PROB` | 1.445,37 M | 1.429,97 M | **1.446,47 M** | **+1,1 M (+1,59 M opt)** | 0,92554 → **0,92662** | 53,3% |
| **C. Validación ciega 2020** (`202001–202006`, 6m) | `PROB` | 1.122,33 M | 1.108,03 M | **1.132,23 M** | **+9,9 M (+22,53 M opt)** | 0,94101 → **0,94243** | **80,0%** |
| *(Referencia `RANK` en los mismos bloques)* | `RANK` | — | — | `754,88 / 983,92 / 1.444,27 / 1.132,23 M` | inferior a `PROB` en todo 2019; empate en 2020 | menor AUC en 2019 | — |

**Decisión respaldada.** En 2019 (sin ver 2020), ambos modelos por separado quedan debajo de la mezcla; `w_M4 ∈ [0,35 ; 0,50]` forma la meseta óptima con **`60% M3 + 40% M4` (`PROB`)** como único punto que vence a M3 en los 5 meses de 2019 (`1.446,47 M`) y maximiza `gan_opt` en Q4 2019 (`1.006,45 M`). `PROB` supera a `RANK` en todos los bloques de 2019 y preserva la aditividad lineal exacta de TreeSHAP (`0,60·φ_M3 + 0,40·φ_M4`). Al aplicarlo a ciegas en `202001–202006`, `60/40 (PROB)` vuelve a ser el máximo operativo de la grilla (`+9,9 M` al cupo real, `+22,53 M` en ganancia óptima, `P(Δ>0) = 80%`).

## Pruebas pendientes de resultados

- La variante `baja2` cambia el target de Nivel 1 y queda pendiente incorporar su CSV comparativo. Las tres ablaciones del target y peso de M3 están resumidas en el [apartado de targets y pesos](#evidencia-detrás-de-los-targets-y-los-pesos).

Enero–junio ya se usó para analizar y seleccionar variantes. Para confirmar una mejora, fijar la variante y la regla de cupo antes de evaluar meses posteriores que todavía no hayan influido en la elección.

## Evidencia de la corrida

La tabla transcribe las salidas compartidas de la VM. [`correr_experimentos_vm.sh`](correr_experimentos_vm.sh) ejecuta las comparaciones del cuadro. Escribe los CSV locales en `resumen_experimentos/` y publica copias en el bucket configurado. Los archivos `*_cierre_2019.csv` contienen octubre–diciembre por separado. Los CSV principales reúnen enero–junio de 2020.
