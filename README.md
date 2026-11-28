# Pipeline Productivo de Churn (Competencia 2)

Pipeline modular, simple y **auditado contra data leakage**, listo para entrenar solo con 2019, correr la secuencia `202001 → 202006` antes de clase y operar mes a mes en vivo (`< 15 min/mes`).

## Qué hace el pipeline

1. **Entrenamiento base sin leak (`201901–201912`):**
   - Solo lee datos de 2019. Como `201912` no tiene target y `BAJA+2` requiere `GAP = 2`, entrena estrictamente con targets hasta **`201910`** (`201911` y `201912` solo quedan como historia para lags).
   - Corre un **test automático de causalidad** (borra `201911` y `201912` y verifica que las features de `201910` sean idénticas).
2. **Flujo mensual (`input/<yyyymm>.csv` → `output/churn_<yyyymm>.csv`):**
   - Verifica que cada archivo se procese **una sola vez**.
   - **Cierra automáticamente `T-2`** cuando llega `T` (calcula AUC, Ganancia entregada y Ganancia óptima real del archivo ya entregado).
   - **Chequea calidad y corrige a `NaN`** (tolera columnas faltantes, columnas nuevas, variables rotas y duplicados sin romperse). Si un mes supera `15` variables rotas (ej. `202006` con 47), lo excluye automáticamente de futuros entrenamientos.
   - **Decide automáticamente si recalibrar o solo scorear (`POLITICA_RECALIBRACION = "auto"`):**
     - **Recalibra** los 3 modelos en paralelo (~6–8 min en 12 vCPU) si hay alarma de drift (PSI), caída de AUC en `T-2` o pasaron $\ge 2$ meses sanos nuevos.
     - **Solo scorea** (~25 seg) reutilizando los modelos vigentes si no hay drift ni caída y no hay meses sanos nuevos (ej. cuando el mes nuevo disponible es un mes roto como `202006`).
   - Corre **3 modelos reentrenables en paralelo** (`stack_v2`, `stack_corto`, `fe_recal`) + **`congelado_2019`** como benchmark de control, y entrega una sola recomendación oficial (`ensemble`) con columnas comerciales (`segmento_riesgo`, `tendencia_riesgo`, `prioridad_saldo_en_riesgo`).
   - Actualiza el reporte acumulativo: `output/reporte_acumulado.csv` (para Excel) y `output/reporte_produccion.html` (3 pestañas autocontenidas + auditoría de leak).

## Estructura (módulos simples)

```text
pipeline_prod/
├── main.py            # Único script a ejecutar (entrenar_base | exportar_meses | procesar_pendientes | procesar | cerrar)
├── config.py          # TODA la configuración (hiperparámetros, política auto, umbrales, corte)
├── src/
│   ├── datos.py       # Lectura segura CSV/Parquet, historia mensual y clase_ternaria causal
│   ├── calidad.py     # Chequeos (rotas, faltantes, nuevas, duplicados), corrección a NaN y exclusión meses rotos
│   ├── features.py    # FE 100% causal (base + historia 3m + percentiles + dominio bancario + curadas 4m)
│   ├── stacking.py    # Nivel 1 OOT dual (6m + 3m corto + shock) -> trayectorias de 4m (stk_*)
│   ├── modelos.py     # Semilleríos LightGBM con candados anti-leak + ensemble por ranking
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

### 2. Entrenar base con 2019 (una sola vez, sin leak)
```bash
python3 main.py entrenar_base --dataset /ruta/a/competencia_02_pq
```

### 3. Correr la secuencia `202001 → 202006` (antes de la clase)
```bash
# Genera input/202001.csv .. input/202006.csv sin clase
python3 main.py exportar_meses --dataset /ruta/a/competencia_02_pq --desde 202001 --hasta 202006

# Procesa los 6 meses en orden (decide auto si recalibrar o scorear y cierra T-2)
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
- **Cambiar el modelo oficial (`ensemble` / `stack_v2` / `stack_corto` / `fe_recal`):** `MODELO_OFICIAL` en `config.py`.
- **Acelerar tiempo por mes:** bajar `SEMILLAS_OFICIAL` o `SEMILLAS_ALT` en `config.py`.
- **Excluir un mes roto a mano:** agregarlo a `MESES_EXCLUIDOS_MANUAL` en `config.py`.
- **Si el CSV trae columnas faltantes o nuevas:** no hace falta tocar nada — el pipeline las maneja automáticamente sin fallar.
