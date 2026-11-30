# Experimentos de señales y calidad

El control es M3 con stacking y retención del 20% de `CONTINUA` en el entrenamiento final. La evaluación sigue el orden mensual y usa etiquetas maduras hasta `t−2`. En cada comparación se usa el cupo mensual de la referencia para ambos rankings. Las diferencias están expresadas en millones de pesos.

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

En el cierre de 2019 ganó **3,30 M en octubre**, **4,40 M en noviembre** y **5,50 M en diciembre** al mismo cupo. En octubre había 14 rotas y capturó tres BAJA+2 adicionales con 4.386 contactos. El posible gatillo de más de 20 rotas sigue sin validarse.

En el semestre contactó 24 BAJA+1 adicionales al mismo cupo. El AUC medio entre las dos bajas pasó de 0,4105 a 0,4073. La ganancia respalda seguir evaluando esta reparación para scoring.

## Comparación histórica de basal con stacking

En enero–junio de 2020, `stack_b12` superó a `basal_b12` en ganancia R2 acumulada por **38,9 M** con el modelo congelado y **48,0 M** con reentrenamiento. Con reentrenamiento ganó en los seis meses. La corrida usó cinco semillas y optimizó cada modelo por separado con agosto y octubre de 2019 como validación. Cada configuración usó su propia regla de corte, por lo que esta comparación complementa la ablación `m3_sin_stack` al mismo cupo. [Resumen original](resultados/basal_b12_vs_stack_b12/resumen_final.txt).

## Pruebas pendientes de resultados

- `m3_sin_stack` conserva el target, los hiperparámetros, el 20% de `CONTINUA` y las tres semillas de M3, y omite las 39 variables de stacking y el Nivel 1. Queda medir ganancia a igual cupo y tiempo. El resultado del ensamble se distingue de una comparación por semilla.
- La variante `baja2` cambia el target de Nivel 1 y queda pendiente incorporar su CSV comparativo. Las tres ablaciones del target y peso de M3 están resumidas en el [README](README.md#evidencia-detrás-de-los-targets-y-los-pesos).

Enero–junio ya se usó para analizar y seleccionar variantes. Para confirmar una mejora, fijar la variante y la regla de cupo antes de evaluar meses posteriores que todavía no hayan influido en la elección.

## Evidencia de la corrida

La tabla transcribe las salidas compartidas de la VM. [`correr_experimentos_vm.sh`](correr_experimentos_vm.sh) ejecuta las comparaciones del cuadro. Escribe los CSV locales en `resumen_experimentos/` y publica copias en el bucket configurado. Los archivos `*_cierre_2019.csv` contienen octubre–diciembre por separado. Los CSV principales reúnen enero–junio de 2020.
