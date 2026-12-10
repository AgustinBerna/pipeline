# Pipeline Productivo de Churn (Competencia 2)

El modelo oficial es **M5 (`Ensemble 60% M3 + 40% M4`)**, que entrena en paralelo dos modelos heterogéneos compartiendo una sola copia de la matriz en RAM:
- **M3 (`stack_v2` · 60%):** LightGBM GBDT con stacking temporal Nivel 1 OOT (`1.554` features).
- **M4 (`ET_drift_pruned` · 40%):** LightGBM **ExtraTrees** **sin stacking** + reemplazo quirúrgico ante drift (`PSI > 0,50 → 9 dpct_*` en percentiles intracorte).
- **M5 (`0,60·p_M3 + 0,40·p_M4`):** combina probabilidades calibradas, genera el ranking oficial, aplica el cupo causal R2 y al cierre `T−2` evalúa siempre **Ganancia y AUC** (curvas interactivas + valores) de **M5, M3, M4 y Congelado 2019** desde `201910`.

El entrenamiento base usa las fotos de enero a diciembre de 2019 y etiquetas maduras hasta octubre (`201910`).

## Presentación interactiva

**[Abrir la presentación](https://agustinberna.github.io/pipeline/)** · [Archivo HTML](docs/index.html) · [Cómo abrirla y publicar en GitHub Pages](docs/PRESENTACION.md)

Recorrido de 10 diapositivas por los datos, modelos, campaña, monitoreo y experimentos, con diagramas y decisiones desplegables. La dirección pública requiere habilitar GitHub Pages desde `main` y `/docs`, según las instrucciones enlazadas. El HTML también puede descargarse y abrirse directamente en el navegador.

## Cómo funciona M4 (`ET_drift_pruned`) y el Ensemble M5

| Paso | Qué hace M4 (`ET_drift_pruned`) | Por qué aporta al Ensemble M5 |
| --- | --- | --- |
| **1. Detección causal de drift (solo X)** | Compara cada variable base de la foto `T` contra los últimos 6 meses sanos de train (`≤ T−2`) mediante PSI en 10 bins (cero target). | Detecta quiebres de distribución antes de puntuar `T`, sin fuga temporal. |
| **2. Reemplazo quirúrgico (`PSI > 0,50`)** | Elimina las columnas crudas/derivadas de escala de las variables con quiebre y genera 9 features en escala percentil intracorte `[-100, 100]` (`dpct_*`, `lag1..3`, `delta1..3`, `avg3`, `slope4`). | Conserva la trayectoria relativa del cliente sin romperse ante cambios de escala/estacionalidad. |
| **3. ExtraTrees sin stacking (`stk_*`)** | LightGBM con `extra_trees=True`, `feature_fraction=0,20`, `num_leaves=63`, `max_depth=10`, `500` rondas, 3 semillas (`101, 202, 303`) y `20%` `CONTINUA` (calibración Bayesiana). | Aporta señal ortogonal a M3 y no colapsa si el Nivel 1 estático sufre shocks (ej. `202006` o `202106`). |
| **4. Paralelismo + Ensemble M5** | M3 y M4 entrenan en paralelo (`ENTRENAR_EN_PARALELO = True`) compartiendo una sola copia de la matriz en RAM (~11 GB) y se combinan en `p_M5 = 0,60·p_M3 + 0,40·p_M4`. | En 10 meses (`201910–202007`) suma **+22,0M** sobre M3 solo (`+13,2M` en `202006` y `+3,3M @R2 / +5,6M opt` en `202007` ciego). |

## Cómo se construye el M3 actual

| Decisión | Implementación |
| --- | --- |
| **Target** | Las etiquetas se reconstruyen por presencia mensual. `BAJA+1` significa ausencia en `t+1`. `BAJA+2` significa presencia en `t+1` y ausencia en `t+2`. `CONTINUA` exige presencia en ambos. Si falta alguna foto necesaria, la etiqueta queda pendiente. LightGBM entrena con `BAJA+1 + BAJA+2` como positivos y da a cada `BAJA+2` un peso de **1,3952×** frente a `BAJA+1` del mismo mes. La evaluación de AUC y ganancia usa **solo `BAJA+2`** como positivo. |
| **Faltantes** | Se conservan como `NaN` para el manejo nativo de LightGBM. Esto incluye lags que no existen, columnas de entrada faltantes y razones con denominador cero. El esquema esperado se mantiene al puntuar. |
| **Variables rotas** | Se detectan, entre otros casos, cambios extremos en nulos o ceros, saltos de nulos y columnas que pasan a ser constantes. Las variables detectadas se convierten a `NaN` para ese mes. Con **más de 15** variables rotas (`MAX_ROTAS_PARA_TRAIN = 15`), el mes queda excluido de futuros entrenamientos. Si un mes alcanza **`≥ 20` variables rotas** (`FFILL_SOLO_ESTADO_MIN_ROTAS = 20`, ej. `202006` con 47), solo para **scoring** se activa la contingencia **forward fill solo de estado** (recupera los niveles del mismo cliente desde `T−1` en base, dominio, percentiles y Nivel 1, dejando en `NaN` todas las variaciones `delta`/`ratio`/`slope` afectadas, sin modificar la historia ni el entrenamiento; ver [evidencia](docs/EVIDENCIA.md#forward-fill-solo-de-estado)). |
| **Features históricas** | Al modelo final entran variables originales corregidas, lags y cambios de 3 meses, variables bancarias, percentiles del mes y resúmenes de 4 meses. El stacking agrega 39 variables derivadas de dos señales LightGBM, entrenadas con ventanas de **6 y 3 meses**, más sus trayectorias y su diferencia. Cada score histórico se genera respetando su propio corte de entrenamiento hasta `t−2`. |
| **PSI, drift e inflación** | El pipeline mide PSI por variable, PSI ponderado por importancia y PSI del score contra un perfil base de 2019. Reporta alarmas de deriva. Con la política actual `siempre`, el entrenamiento mensual no depende de que se dispare una alarma. Los percentiles monetarios dentro de cada foto aportan una señal relativa al mes. **No se deflactan los montos por IPC** y el modelo también recibe variables monetarias nominales. |
| **Sampling** | Se mantienen todos los positivos y el modelo final muestrea aproximadamente **20% de `CONTINUA` por semilla**. Promedia las predicciones de **tres semillas**: `101, 202, 303`. El primer nivel usa dos semillas por rama y conserva aproximadamente **15%** de `CONTINUA` en la ventana de 6 meses y **30%** en la de 3 meses. El scoring incluye a toda la cartera del mes. |
| **Búsqueda de hiperparámetros** | El [resumen original de Optuna](docs/evidencia/bo_resultados.json) reporta **100 trials** para M3; el ganador, **trial 67**, eligió `peso_b2 = 1.395211705451931` y **475 rondas**, junto con complejidad, regularización y decaimiento. Los parámetros guardados coinciden exactamente con el M3 actual, que usa hasta 12 meses elegibles. Según la documentación del equipo, se optimizó el AUC promedio de `BAJA+2` en agosto/octubre de 2019, con aproximadamente 15% de `CONTINUA`; el JSON no incluye el código ni los cortes para verificarlo. **Optuna no se ejecuta en producción.** Las dos ramas de nivel 1 tienen configuraciones fijas. El archivo conserva los tres mejores trials, no el historial completo; ver [alcance de la evidencia](docs/EVIDENCIA.md). |

## Cómo se generan las señales de riesgo del stacking

M3 usa **dos LightGBM de primer nivel** para resumir la foto bancaria de cada cliente. Ambos reciben las variables originales corregidas, variables de negocio y percentiles del propio mes. Entrenan con `BAJA+1 + BAJA+2` como positivos y promedian dos semillas. La rama de **hasta 6 meses elegibles** aporta una referencia más larga y la de **hasta 3 meses elegibles** responde a cambios recientes.

1. **Entrenar y puntuar cada foto fuera de tiempo.** Para puntuar el mes `t`, ambas ramas entrenan solo con meses elegibles hasta `t−2`. Por ejemplo, si no hay meses excluidos, para **enero de 2020** la rama larga entrena con junio–noviembre de 2019 y la corta con septiembre–noviembre. Las dos puntúan con las variables de enero.
2. **Hacer comparables las señales dentro del mes.** Cada rama convierte sus predicciones en un **percentil de riesgo** y en un **logit estandarizado** entre los clientes de esa foto. El percentil dice dónde queda el cliente respecto del resto de la cartera. La diferencia entre el logit estandarizado de la rama corta y el de la larga se guarda como `shock`.
3. **Guardar el riesgo y construir su historia.** El pipeline guarda una foto de esas señales por cliente y mes en `estado/nivel1/<yyyymm>.parquet`. En enero, los lags vienen de los scores que se generaron para diciembre, noviembre y octubre con sus propios cortes. Con ellos construye 39 variables de stacking, entre ellas lags, deltas, aceleración y resúmenes recientes. Si falta la foto o el cliente para un lag, ese valor queda en `NaN`.
4. **Combinar las señales en M3.** El LightGBM final recibe las variables de stacking junto con las bancarias e históricas. Así puede aprender, por ejemplo, si un cliente con un percentil de riesgo alto y en ascenso merece más prioridad. **M1 y M2 eran modelos de comparación del benchmark.** Las entradas del stacking vienen de las ramas de 6 y 3 meses.

La columna `tendencia_riesgo` del CSV se explica con el cambio mensual del percentil de la rama larga. El ranking final y la decisión de contacto salen de M5 y del cupo operativo; si M4 no está disponible, se usa M3 y se registra la recuperación.

![Arquitectura de dos niveles de M3](docs/imagenes/m3_arquitectura.svg)

<details>
<summary><b>Ver desglose exacto de las 1.554 features (Nivel 1 vs. Nivel 2)</b></summary>
<br>

![Composición de las 1.554 features de M3](docs/imagenes/m3_features_1554.svg)

</details>

<details>
<summary><b>Ver línea de tiempo causal (GAP = 2): scorear agosto (201908), test en octubre (201910) y reentrenamiento 202001–202006</b></summary>
<br>

![Corte temporal causal GAP=2](docs/imagenes/m3_corte_causal.svg)

</details>

## Evidencia experimental

La señal logística de actividad digital agregada a M3 perdió **1,10 M** acumulados en cuatro meses al mismo cupo. Un piloto de re-ranking de los puestos 3.000–6.000 en enero ganó **3,30 M** al top 4.000 y perdió **1,10 M** al cupo operativo de 4.870. La AP global apenas cambió. [Protocolo y resultados por cupo](https://github.com/AgustinBerna/pipeline/blob/experimento-senales/EXPERIMENTOS.md#se%C3%B1al-de-actividad-digital-y-re-ranking-local).

La comparación de señales está en [la rama experimental](https://github.com/AgustinBerna/pipeline/tree/experimento-senales), con su [CSV agregado](https://github.com/AgustinBerna/pipeline/blob/216414c7ed3cabbc545c33853a5e8fb51bf29328/resultados/comparacion_senales_enero_junio.csv). Al mismo cupo, el stacking de referencia ganó 1.112,35 millones entre enero y junio de 2020, frente a 1.095,85 millones de las señales nuevas. Ambos se midieron con tres semillas y 15% de `CONTINUA` en el modelo final. El benchmark operativo de esta entrega mantiene el 20% de producción. No constituye un experimento controlado de 15% frente a 20%; esa comparación sigue pendiente.

## Flujo mensual

Con la política por defecto `siempre`, M3 reentrena para el mes `t` con etiquetas maduras hasta `t−2`, omitiendo los meses bloqueados por calidad. Cuando llega una foto nueva, se evalúa el ranking guardado de `t−2`, si está disponible.

El cupo se fija con la **mediana de las fracciones óptimas de todos los rankings maduros disponibles hasta T−2**, incluidos los de calibración de 2019. Solo cuando no hay cortes maduros se usa el 3,281% inicial. M5 ordena a los clientes del mes actual y el CSV marca `enviar = 1` para los primeros `N`. El HTML muestra las curvas de ganancia y distingue el cupo del mes puntuado de las bajas capturadas del mes que se cierra.

## Estructura (módulos simples)

```text
pipeline_prod/
├── main.py            # Comandos del pipeline (entrenar_base | recibir | exportar_meses | procesar_pendientes | procesar | cerrar)
├── Abrir pipeline.command # Lanzador de la pantalla local en macOS
├── scripts/interfaz.py # Carga de CSV y seguimiento desde el navegador
├── config.py          # TODA la configuración (hiperparámetros, política, umbrales y corte)
├── src/
│   ├── datos.py       # Lectura segura CSV/Parquet, historia mensual y clase_ternaria causal
│   ├── calidad.py     # Chequeos (rotas, faltantes, nuevas, duplicados), corrección a NaN y exclusión meses rotos
│   ├── features.py    # Features del mes y su historia (base + historia 3m + percentiles + dominio bancario + curadas 4m)
│   ├── stacking.py    # Nivel 1 OOT dual (6m + 3m corto + shock) -> trayectorias de 4m (stk_*)
│   ├── modelos.py     # Ensamble LightGBM por semillas y motivos del score
│   ├── monitoreo.py   # PSI, alarmas, decisión automática (recalibrar vs score), corte R2 y métricas reales
│   ├── operacion.py   # Presupuesto, lock, escrituras atómicas y recuperación
│   ├── comercial.py   # Contrato del CSV y agregados comerciales
│   ├── alertas.py     # Incidentes comprensibles y catálogo de ejemplos
│   └── reporte.py     # Reportes acumulados desde la plantilla reporte.html
├── input/             # Copiar acá los <yyyymm>.csv mensuales sin clase
├── output/            # Salen churn_<yyyymm>.csv + reporte_acumulado.csv + reporte_produccion.html
└── requirements-lock.txt # Versiones exactas del entorno validado
```

## Operar desde una pantalla

Preparar una copia del checkpoint de junio con `scripts/preparar_clase.py --checkpoint /ruta/checkpoint_junio --destino entorno_clase`. La copia se valida y no sobrescribe destinos existentes. Después abrir `Abrir pipeline.command` o ejecutar:

```bash
PROD_HILOS=8 .venv/bin/python scripts/interfaz.py --entorno entorno_clase --puerto 8780 --abrir
```

Permite seleccionar el CSV, iniciar el proceso, ver las etapas y el tiempo real, abrir el dashboard y descargar la campaña. Reutiliza el pipeline y sus controles. Ver [uso y recuperación de la pantalla](docs/PROPUESTA_INTERFAZ.md).

## Cómo correrlo (paso a paso)

### 1. Clonar e instalar (una sola vez)
```bash
git clone https://github.com/AgustinBerna/pipeline.git pipeline_prod
cd pipeline_prod
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
pip install -r requirements-lock.txt
```

### 2. Entrenar la base con las 12 fotos de 2019 (genera M3, M4 y M5 desde `201910`)
```bash
# macOS / Linux (16 hilos recomendados; usar PROD_HILOS según tu equipo)
PROD_HILOS=16 python3 main.py entrenar_base --dataset /ruta/a/competencia_02_crudo.csv.gz
```

### 3. Correr la secuencia `202001 → 202006` (antes de la clase)
```bash
# Genera input/202001.csv .. input/202006.csv sin clase
python3 main.py exportar_meses --dataset /ruta/a/competencia_02_crudo.csv.gz --desde 202001 --hasta 202006

# Procesa los 6 meses en orden (entrena M3 + M4 en paralelo -> M5 y cierra T-2 desde 201911)
PROD_HILOS=16 python3 main.py procesar_pendientes
```

### 4. En clase (`202007`, `202008`, `202009`)
Recibí el archivo que entrega la cátedra con este comando, que mide desde el inicio de copia hasta las salidas publicadas:
```bash
PROD_HILOS=16 python3 main.py recibir 202007 --archivo /ruta/202007.csv --modo recalibrar
```
Si ya está en `input/`, usar `python3 main.py procesar 202007`; sin un recibo previo, ese comando mide desde su inicio. El entorno debe conservar el estado confirmado hasta junio.
*(Para forzar una acción puntual en un mes: `--modo recalibrar` o `--modo score`. Los meses confirmados no se reprocesan; los intentos fallidos pueden repetirse.)*

Esta versión está validada en macOS. Las transacciones requieren `fcntl` y hardlinks; no se declara soporte nativo para Windows ni para carpetas en red.

## Qué tocar si hace falta ajustar algo rápido
- **Cambiar política de recalibración (`auto` / `siempre` / `nunca`):** `POLITICA_RECALIBRACION` en `config.py`.
- **Acelerar tiempo por mes:** ajustar `SEMILLAS_OFICIAL` en `config.py`.
- **Excluir un mes roto a mano:** agregarlo a `MESES_EXCLUIDOS_MANUAL` en `config.py`.
- **Si el CSV trae columnas faltantes o nuevas:** el pipeline alinea las columnas al esquema esperado.

## Mejoras operativas y dashboard por público

Esta rama agrega un **stack congelado completo de 2019** como comparador del M3 recalibrado. Se mantienen fijos el M3 inicial y sus dos auxiliares; cada mes recibe datos nuevos y se evalúa al mismo cupo que la campaña oficial.

El dashboard se rehízo con cuatro solapas para distintos públicos: **Negocio**, **Marketing**, **Alertas** y **Detalle técnico**. Muestra el mes de la campaña separado del último mes evaluado, acciones tomadas ante errores, métricas comparables, curvas y tiempos. Ver [el ejemplo y la explicación de cada solapa](docs/DASHBOARD.md).

![Ejemplo real del dashboard: solapa Negocio](docs/imagenes/dashboard-negocio.png)

Se valida el padrón antes de calcular bajas, se exige el orden mensual, se valida la campaña antes y después de escribirla y se confirman estado y salidas con recuperación ante interrupciones. Si falla un entrenamiento, se conservan modelos anteriores válidos. Las alertas por importancia están en observación hasta validar el umbral en 2019.

**Esta versión requiere una inicialización nueva; no reutilizar un estado anterior sin comparador congelado.**

```bash
# Recepción y procesamiento con medición desde el inicio de copia
python main.py recibir 202001 --archivo /ruta/202001.csv

# Pruebas funcionales (no benchmark de ganancia)
pip install -r requirements-dev.txt
python -m pytest -q

# Demo sintética del dashboard y de recuperación
python scripts/generar_demo.py
```

- [Operación, recuperación y medición de tiempo](docs/OPERACION.md)
- [Diccionario de la campaña](docs/CAMPANA.md)
- [Evidencia y experimentos pendientes](docs/EVIDENCIA.md)
- [Requisitos de la consigna](docs/CONSIGNA.md)
- [Validaciones realizadas](docs/VALIDACION.md)

## Tiempo medido con cartera completa

**Prueba actual: julio completo en 691,758 s (11:32), ocho hilos y UMAP**, con 154.772 clientes, 4.803 contactos y sin recuperación de modelos. El lanzador usa esa configuración. Una primera corrida con cuatro hilos dentro del sandbox tardó 16:23; se conservan ambas mediciones y sus condiciones. No se garantiza el mismo tiempo en otro equipo o mes.

Las corridas M5 anteriores registran **10:50 para julio, 10:48 para agosto y 11:17 para septiembre**. Agosto y septiembre se ejecutaron desde la pantalla. Son antecedentes de la versión anterior al arreglo del reloj y al cambio del cupo R2; no certifican automáticamente la versión actual. Los 8:16 y 3:27–3:59 correspondían a una versión anterior con M3 y auxiliares.

El reloj actual toma el máximo del tiempo monotónico y el de pared, incluyendo suspensiones. El dashboard conserva la evidencia histórica y usa el mayor tiempo registrado si dos mediciones discrepan. `CORTAR_ENTRENAMIENTO_POR_TIEMPO=False`: se mide y alerta sobre el límite, pero no se interrumpe el entrenamiento para garantizarlo.

Ver [mediciones y alcance](docs/BENCHMARK.md), [arranque de clase](LEEME_PRIMERO.md), [revisión basada en código](docs/REVISION_CODIGO.md) y [estado de entrega](docs/ESTADO_ENTREGA.md).
