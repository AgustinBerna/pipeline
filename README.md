# Pipeline Productivo de Churn (Competencia 2)

El modelo productivo es **M3 (`stack_v2`)**. Genera un ranking mensual de riesgo y marca el top `N` para la campaña. El entrenamiento base usa las fotos de enero a diciembre de 2019 y etiquetas maduras hasta octubre.

Resultados y decisiones de la rama experimental en [Experimentos de señales y calidad](EXPERIMENTOS.md).

## M3 sin stacking

La ablación quitó el Nivel 1 y sus 39 variables `stk_*`. Ambas variantes usaron el mismo target, hiperparámetros, muestreo del 20 % de `CONTINUA` y cupo mensual del control.

- **Octubre–diciembre de 2019, 3 semillas.** M3 sin stacking perdió 17,60 M de ganancia acumulada. [Resultados del cierre de 2019](resultados/m3_sin_stack/m3_sin_stack_vs_control_020_cierre_2019.csv)
- **Enero–junio de 2020, 3 semillas.** M3 sin stacking perdió 52,80 M y capturó 48 casos menos de `BAJA+2` al mismo cupo. El ahorro medido fue de 18,3 s por mes (alrededor del 5 %, con 12 hilos). [Comparación contra el control](resultados/m3_sin_stack/m3_sin_stack_vs_control_020.csv)
- **Enero–abril de 2020, 10 semillas pareadas.** El ensamble con stacking obtuvo 639,90 M y el ensamble sin stacking, 619,00 M. La diferencia a favor del stacking pasó de 14,30 M con 3 semillas a 20,90 M con 10. [Resultados por ensamble](resultados/m3_sin_stack/multiseed_ene_abr_ensambles.csv) · [Resultados por semilla](resultados/m3_sin_stack/multiseed_ene_abr_por_semilla.csv)

**Decisión.** Mantener el stacking de Nivel 1 en M3. En las ventanas evaluadas, quitarlo redujo la ganancia acumulada a cambio de un ahorro de tiempo cercano al 5 %.

## Cómo se construye el M3 actual

| Decisión | Implementación |
| --- | --- |
| **Target** | Las etiquetas se reconstruyen por presencia mensual. `BAJA+1` significa ausencia en `t+1`. `BAJA+2` significa presencia en `t+1` y ausencia en `t+2`. `CONTINUA` exige presencia en ambos. Si falta alguna foto necesaria, la etiqueta queda pendiente. LightGBM entrena con `BAJA+1 + BAJA+2` como positivos y da a cada `BAJA+2` un peso de **1,3952×** frente a `BAJA+1` del mismo mes. La evaluación de AUC y ganancia usa **solo `BAJA+2`** como positivo. |
| **Faltantes** | Se conservan como `NaN` para el manejo nativo de LightGBM. Esto incluye lags que no existen, columnas de entrada faltantes y razones con denominador cero. El esquema esperado se mantiene al puntuar. |
| **Variables rotas** | Se detectan, entre otros casos, cambios extremos en nulos o ceros, saltos de nulos y columnas que pasan a ser constantes. Las variables detectadas se convierten a `NaN` para ese mes. Con **más de 15** variables rotas, el mes queda excluido del entrenamiento. Durante la inicialización de 2019, el chequeo de cada foto usa la referencia de las fotos anteriores. La primera foto usa su propia referencia. |
| **Features históricas** | Al modelo final entran variables originales corregidas, lags y cambios de 3 meses, variables bancarias, percentiles del mes y resúmenes de 4 meses. El stacking agrega 39 variables derivadas de dos señales LightGBM, entrenadas con ventanas de **6 y 3 meses**, más sus trayectorias y su diferencia. Cada score histórico se genera respetando su propio corte de entrenamiento hasta `t−2`. |
| **PSI, drift e inflación** | El pipeline mide PSI por variable, PSI ponderado por importancia y PSI del score contra un perfil base de 2019. Reporta alarmas de deriva. Con la política actual `siempre`, el entrenamiento mensual no depende de que se dispare una alarma. Los percentiles monetarios dentro de cada foto aportan una señal relativa al mes. **No se deflactan los montos por IPC** y el modelo también recibe variables monetarias nominales. |
| **Sampling** | Se mantienen todos los positivos y el modelo final muestrea aproximadamente **25% de `CONTINUA` por semilla**. Promedia las predicciones de **cinco semillas**: `101, 202, 303, 404, 505`. El primer nivel usa dos semillas por rama y conserva aproximadamente **15%** de `CONTINUA` en la ventana de 6 meses y **30%** en la de 3 meses. El scoring incluye a toda la cartera del mes. |
| **Búsqueda de hiperparámetros** | La BO original del M3 final usó **100 trials de Optuna**, maximizó el AUC promedio de `BAJA+2` en agosto y octubre de 2019 y usó aproximadamente **15% de `CONTINUA`** en entrenamiento. Buscó, entre otros, complejidad, regularización, rondas, decaimiento temporal y el peso de `BAJA+2`. El M3 actual reutiliza los parámetros ganadores de esa búsqueda, con **475 rondas y hasta 12 meses elegibles**. **Optuna no se ejecuta en producción.** Las configuraciones de las dos ramas de nivel 1 son fijas. |

## Cómo se generan las señales de riesgo del stacking

M3 usa **dos LightGBM de primer nivel** para resumir la foto bancaria de cada cliente. Ambos reciben las variables originales corregidas, variables de negocio y percentiles del propio mes. Entrenan con `BAJA+1 + BAJA+2` como positivos y promedian dos semillas. La rama de **hasta 6 meses elegibles** aporta una referencia más larga y la de **hasta 3 meses elegibles** responde a cambios recientes.

1. **Entrenar y puntuar cada foto fuera de tiempo.** Para puntuar el mes `t`, ambas ramas entrenan solo con meses elegibles hasta `t−2`. Por ejemplo, si no hay meses excluidos, para **enero de 2020** la rama larga entrena con junio–noviembre de 2019 y la corta con septiembre–noviembre. Las dos puntúan con las variables de enero.
2. **Hacer comparables las señales dentro del mes.** Cada rama convierte sus predicciones en un **percentil de riesgo** y en un **logit estandarizado** entre los clientes de esa foto. El percentil dice dónde queda el cliente respecto del resto de la cartera. La diferencia entre el logit estandarizado de la rama corta y el de la larga se guarda como `shock`.
3. **Guardar el riesgo y construir su historia.** El pipeline guarda una foto de esas señales por cliente y mes en `estado/nivel1/<yyyymm>.parquet`. En enero, los lags vienen de los scores que se generaron para diciembre, noviembre y octubre con sus propios cortes. Con ellos construye 39 variables de stacking, entre ellas lags, deltas, aceleración y resúmenes recientes. Si falta la foto o el cliente para un lag, ese valor queda en `NaN`.
4. **Combinar las señales en M3.** El LightGBM final recibe las variables de stacking junto con las bancarias e históricas. Así puede aprender, por ejemplo, si un cliente con un percentil de riesgo alto y en ascenso merece más prioridad. **M1 y M2 eran modelos de comparación del benchmark.** Las entradas del stacking vienen de las ramas de 6 y 3 meses.

La columna `tendencia_riesgo` del CSV se explica con el cambio mensual del percentil de la rama larga. El ranking final y la decisión de contacto salen del score de M3 y del cupo operativo.

## Flujo mensual

Con la política por defecto `siempre`, M3 reentrena para el mes `t` con etiquetas maduras hasta `t−2`, omitiendo los meses bloqueados por calidad. Cuando llega una foto nueva, se evalúa el ranking guardado de `t−2`, si está disponible.

El cupo se fija con la **mediana del 3,281% inicial y las fracciones óptimas de todos los rankings operativos ya maduros**. M3 ordena a los clientes del mes actual y el CSV marca `enviar = 1` para los primeros `N`. El HTML muestra las curvas de ganancia y distingue el cupo del mes puntuado de las bajas capturadas del mes que se cierra.

## Estructura (módulos simples)

```text
pipeline_prod/
├── main.py            # Único script a ejecutar (entrenar_base | exportar_meses | procesar_pendientes | procesar | cerrar)
├── config.py          # TODA la configuración (hiperparámetros, política, umbrales y corte)
├── src/
│   ├── datos.py       # Lectura segura CSV/Parquet, historia mensual y clase_ternaria causal
│   ├── calidad.py     # Chequeos (rotas, faltantes, nuevas, duplicados), corrección a NaN y exclusión meses rotos
│   ├── features.py    # Features del mes y su historia (base + historia 3m + percentiles + dominio bancario + curadas 4m)
│   ├── stacking.py    # Nivel 1 OOT dual (6m + 3m corto + shock) -> trayectorias de 4m (stk_*)
│   ├── modelos.py     # Ensamble LightGBM por semillas y motivos del score
│   ├── monitoreo.py   # PSI, alarmas, decisión automática (recalibrar vs score), corte R2 y métricas reales
│   └── reporte.py     # Genera reporte_acumulado.csv + reporte_produccion.html
├── input/             # Copiar acá los <yyyymm>.csv mensuales sin clase
├── output/            # Salen churn_<yyyymm>.csv + reporte_acumulado.csv + reporte_produccion.html
└── requirements.txt   # Solo 6 librerías estándar de Data Science
```

## Cómo correrlo (paso a paso)

### 1. Clonar e instalar (una sola vez)
```bash
git clone https://github.com/AgustinBerna/pipeline.git pipeline_prod
cd pipeline_prod
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Entrenar la base con las 12 fotos de 2019
```bash
python3 main.py entrenar_base --dataset /ruta/a/competencia_02_pq
```

### 3. Correr la secuencia `202001 → 202006` (antes de la clase)
```bash
# Genera input/202001.csv .. input/202006.csv sin clase
python3 main.py exportar_meses --dataset /ruta/a/competencia_02_pq --desde 202001 --hasta 202006

# Procesa los 6 meses en orden (reentrena M3 y cierra T-2 con la política por defecto)
python3 main.py procesar_pendientes
```

### 4. En clase (`202007`, `202008`, `202009`)
Copiá el archivo que entrega la cátedra en `input/<yyyymm>.csv` y corré:
```bash
python3 main.py procesar 202007
```
*(Para forzar una acción puntual en un mes: `--modo recalibrar` o `--modo score`. Para reprocesar un mes ya corrido: `--forzar`.)*

## Qué tocar si hace falta ajustar algo rápido
- **Cambiar política de recalibración (`auto` / `siempre` / `nunca`):** `POLITICA_RECALIBRACION` en `config.py`.
- **Acelerar tiempo por mes:** ajustar `SEMILLAS_OFICIAL` en `config.py`.
- **Excluir un mes roto a mano:** agregarlo a `MESES_EXCLUIDOS_MANUAL` en `config.py`.
- **Si el CSV trae columnas faltantes o nuevas:** el pipeline alinea las columnas al esquema esperado.
