# Experimentos de señales y calidad

El control es M3 con stacking y retención del 20% de `CONTINUA` en el entrenamiento final. La evaluación sigue el orden mensual y usa etiquetas maduras hasta `t−2`. En cada comparación se usa el cupo mensual de la referencia para ambos rankings. Las diferencias están expresadas en millones de pesos.


## Qué evalúa cada experimento

| Experimento | Qué compara | Punto del pipeline y pregunta |
| --- | --- | --- |
| `basal_b12` vs. `stack_b12` | Basal vs. stacking, cada uno con su propia optimización y regla de corte | Arquitectura completa. ¿Qué configuración da más ganancia con el modelo congelado o reentrenado? |
| `n1_semillas` | Tres semillas y nuevas fracciones de muestreo en Nivel 1 vs. control 20% | Señales de riesgo. ¿Mejora la ganancia al cambiar cómo se generan los scores auxiliares? |
| `n1_6m_lags` | Rama de seis meses con lags vs. `n1_semillas` | Features de Nivel 1. ¿Agrega valor incorporar historia a la rama larga? |
| `n1_multiclase` | Rama larga multiclase vs. `n1_semillas` | Target de Nivel 1. ¿Separar las tres clases aporta una señal útil para el ranking de M3? |
| `baja2` | `BAJA+2` exclusiva vs. target combinado en Nivel 1 | Target de Nivel 1. ¿Conviene que los modelos auxiliares se enfoquen solo en la baja a dos meses? Resultado comparativo pendiente. |
| `m3_b2_exacto`, `m3_b2_sin_b1` | `BAJA+2` como única positiva, con `BAJA+1` negativa o excluida, vs. M3 combinado | Target de M3. ¿Mejora el ranking final al cambiar el tratamiento de `BAJA+1`? |
| `m3_b2_peso3` | Peso 3× vs. 1,3952× para `BAJA+2` | Pesos de M3. ¿Aumenta la ganancia al darle más peso a esa clase? |
| `m3_sampling_040` | Retener 40% vs. 20% de `CONTINUA` | Muestreo de M3. ¿Mejora la ganancia al usar más negativos? |
| `m3_nulos_activas` | Features de nulos sobre columnas activas vs. control 20% | Feature engineering. ¿Mejora el ranking al ajustar el conteo de nulos por disponibilidad de columnas? |
| `m3_junio_ffill`, `m3_ffill_rotas_100`, `m3_ffill_solo_estado` | Cada estrategia de reparación vs. control 20% | Calidad de datos en scoring. ¿Qué reparación recupera ganancia ante columnas rotas? |
| Simulaciones de septiembre y octubre | Forward fill solo de estado vs. dejar las mismas columnas en `NaN`, con modelo y cupo fijos | Contingencia de scoring. ¿A partir de cuántas roturas mejora la reparación en las selecciones probadas? |
| `m3_sin_stack` | M3 sin Nivel 1 ni variables de stacking vs. control 20% | Ablación de arquitectura. ¿Cuánto aportan las señales de stacking con los mismos hiperparámetros y al mismo cupo? Resultado comparativo pendiente. |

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

## Decisiones

- **Mantener M3 con retención del 20% como referencia.** Subir al 40% o sumar semillas en Nivel 1 no mejoró la ganancia acumulada frente al control en este tramo.
- **Mantener sin lags la rama larga de Nivel 1.** Con lags se ganaron 7,70 M en enero–marzo y se perdieron 37,40 M en abril–junio. Al excluir junio se sigue perdiendo 16,50 M. Su óptimo retrospectivo de octubre fue 299,99 M. Al cupo fijo de 3.943 contactos, la ganancia fue 293,07 M frente a 295,27 M de `n1_semillas`.
- **Mantener el target combinado en Nivel 1.** El multiclase elevó el AUC de octubre de 0,92782 a 0,92808, pero capturó 365 BAJA+2 frente a 367 al mismo cupo. El acumulado de ganancia también favoreció a `n1_semillas`. La comparación directa del multiclase contra el control 20% requeriría un cupo común. Las diferencias frente a referencias distintas no se suman.
- **Mantener la exclusión de entrenamiento para meses con más de 15 variables rotas.** La reparación se evalúa para scoring. En junio, con 47 variables rotas y 3.355 contactos, el forward fill pasó de 246,54 M a 255,34 M y de 308 a 316 BAJA+2. En febrero, con seis variables rotas y 4.796 contactos, la regla general bajó de 28,71 M a 23,21 M. El umbral tentativo de más de 20 variables rotas habría activado la contingencia solo en junio entre enero y agosto. Esa observación sirve para formular la regla y hace falta otro mes afectado para validarla.
- **Mantener las variables de nulos actuales.** La variante de columnas activas perdió 9,90 M en estos seis meses.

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

## Pruebas pendientes de resultados

- `m3_sin_stack` conserva el target, los hiperparámetros, el 20% de `CONTINUA` y las tres semillas de M3, y omite las 39 variables de stacking y el Nivel 1. Queda medir ganancia a igual cupo y tiempo. El resultado del ensamble se distingue de una comparación por semilla.
- La variante `baja2` cambia el target de Nivel 1 y queda pendiente incorporar su CSV comparativo. Las tres ablaciones del target y peso de M3 están resumidas en el [apartado de targets y pesos](#evidencia-detrás-de-los-targets-y-los-pesos).

Enero–junio ya se usó para analizar y seleccionar variantes. Para confirmar una mejora, fijar la variante y la regla de cupo antes de evaluar meses posteriores que todavía no hayan influido en la elección.

## Evidencia de la corrida

La tabla transcribe las salidas compartidas de la VM. [`correr_experimentos_vm.sh`](correr_experimentos_vm.sh) ejecuta las comparaciones del cuadro. Escribe los CSV locales en `resumen_experimentos/` y publica copias en el bucket configurado. Los archivos `*_cierre_2019.csv` contienen octubre–diciembre por separado. Los CSV principales reúnen enero–junio de 2020.
