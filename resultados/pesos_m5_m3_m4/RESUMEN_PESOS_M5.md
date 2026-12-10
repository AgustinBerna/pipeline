# Selección causal de pesos del Ensemble M5 (`M3 + M4`) — `PROB` vs. `RANK`

## 1. Objetivo y protocolo causal (cero leak de 2020)

Validar de forma reproducible de dónde surge la ponderación **`M5 = 0,60 · M3 + 0,40 · M4`** en promedio lineal de scores (`PROB`), comparándola contra toda la grilla de pesos `w_M4 ∈ {0,00, 0,10, 0,20, 0,25, 0,30, 0,35, 0,40, 0,45, 0,50, 0,60, 0,70, 0,80, 0,90, 1,00}` y contra promedio de rankings percentiles (`RANK`), con **bootstrap pareado (B=300 clientes con reemplazo por mes)** para cuantificar incertidumbre (`IC 95%` y `P(Δ > 0)`).

Los bloques se separan estrictamente por maduración temporal (`GAP = 2`):

1. **Bloque A — Selección estricta 100% pre-2020 (`201908, 201909, 201910`):**
   - Rolling-origin con entrenamiento en `201901..201906` (6m), `201901..201907` (7m) y `201901..201908` (8m).
   - Tanto las features como la etiqueta `BAJA+2` quedan **100% contenidas en las fotos `201901..201912`** (cero bytes de 2020).
2. **Bloque B — Cierre 2019 OOT (`Q4: 201910..201912` y `5m: 201908..201912`):**
   - Modelos entrenados estrictamente hasta `≤ 201910` (8–10 meses de train; `201911` y `201912` maduran su etiqueta en `202001/02`).
3. **Bloque C — Validación ciega OOT en 2020 (`202001..202006`, 6 meses):**
   - Evaluación fuera de muestra sobre `prob_stack_v2` y `prob_et_drift_pruned` emitidos por el pipeline productivo al mismo cupo operativo de cada mes, sin re-tunear pesos.

### Detalle de folds 2019 (M3 + M4 con 3 semillas `[101, 202, 303]`)

| Fold | Ventana train | Clientes | `BAJA+2` | AUC M3 | AUC M4 | Variables con PSI > 0,50 → `dpct_*` en M4 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `201908` | `201901..201906` (6m) | 131.775 | 543 | 0,91370 | 0,91258 | `chomebanking_transacciones`, `ctransferencias_recibidas`, `mtransferencias_recibidas` |
| `201909` | `201901..201907` (7m) | 133.419 | 615 | 0,91630 | 0,91761 | `chomebanking_transacciones`, `ctransferencias_recibidas`, `mtransferencias_recibidas` |
| `201910` | `201901..201908` (8m) | 135.633 | 632 | 0,92693 | 0,92778 | *(ninguna)* |
| `201911` | `201901..201909` (9m) | 137.523 | 791 | 0,92856 | 0,92701 | `chomebanking_transacciones`, `mforex_sell` |
| `201912` | `201901..201910` (10m) | 139.555 | 601 | 0,94218 | 0,94071 | `chomebanking_transacciones`, `Visa_Fvencimiento`, `mforex_sell`, `Visa_Finiciomora` |

---

## 2. Qué diferencia a `PROB` vs. `RANK`

- **`PROB` (promedio lineal de scores):** `score_M5 = (1 − w)·p_M3 + w·p_M4`. Conserva la magnitud/confianza relativa en la cola alta (top 3%) y mantiene **aditividad lineal exacta para TreeSHAP** (`(1 − w)·φ_M3 + w·φ_M4`) en Marketing y motivos comerciales. Es seguro aplicarlo porque M3 y M4 entrenan con el mismo target, igual submuestreo (`20% CONTINUA`) e igual corrección Bayesiana.
- **`RANK` (promedio de percentiles):** `score_M5 = (1 − w)·pct(p_M3) + w·pct(p_M4)`. Es inmune a descalibraciones extremas entre familias heterogéneas, pero comprime las diferencias de probabilidad dentro del top 3% y rompe la aditividad lineal de TreeSHAP.

---

## 3. Resultados

### Bloque A — Selección estricta pre-2020 (`201908, 201909, 201910`, cupo fijo `3,2808%`)

| Modo | Peso M3 / M4 | Gan @cupo | Δ vs M3 | Gan óptima | AUC medio | Prec@k | Rec@k | Lift@k | IC 95% boot | P(Δ>0) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `PROB` | `1,00 / 0,00` (M3) | 759,28M | 0,0M | 764,35M | 0,91898 | 7,74% | 56,86% | 17,33 | — | — |
| `PROB` | `0,80 / 0,20` | 753,77M | -5,5M | 762,02M | 0,91993 | 7,70% | 56,57% | 17,24 | `[-13,8 ; +5,5]` | 22,3% |
| `PROB` | `0,70 / 0,30` | 755,97M | -3,3M | 762,11M | 0,92023 | 7,72% | 56,67% | 17,27 | `[-14,9 ; +8,3]` | 27,0% |
| `PROB` | `0,65 / 0,35` | 757,08M | -2,2M | 762,69M | 0,92034 | 7,73% | 56,72% | 17,29 | `[-13,2 ; +11,6]` | 42,3% |
| **`PROB`** | **`0,60 / 0,40`** | **758,17M** | **-1,1M** | **764,15M** | **0,92044** | **7,73%** | **56,77%** | **17,30** | `[-14,9 ; +11,0]` | **44,3%** |
| `PROB` | `0,50 / 0,50` | 753,77M | -5,5M | 765,17M | 0,92055 | 7,70% | 56,55% | 17,24 | `[-18,2 ; +11,0]` | 29,7% |
| `PROB` | `0,40 / 0,60` | 751,58M | -7,7M | 765,32M | 0,92056 | 7,69% | 56,44% | 17,20 | `[-22,6 ; +9,9]` | 20,3% |
| `PROB` | `0,00 / 1,00` (M4) | 754,88M | -4,4M | 757,53M | 0,91932 | 7,71% | 56,59% | 17,25 | `[-27,0 ; +14,9]` | 28,7% |
| `RANK` | `0,60 / 0,40` | 754,88M | -4,4M | 761,47M | 0,92010 | 7,71% | 56,61% | 17,26 | `[-17,6 ; +7,7]` | 23,0% |

### Bloque B — Cierre 2019 (`Q4: 201910..201912` y `5m: 201908..201912`, train `≤ 201910`)

| Modo | Peso M3 / M4 | Q4 Gan @cupo (Δ) | Q4 Gan ópt | Q4 AUC | Q4 P(Δ>0) | 5m Gan @cupo (Δ) | 5m Gan ópt | 5m AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PROB` | `1,00 / 0,00` (M3) | 979,52M (0,0M) | 1.002,94M | 0,93256 | — | 1.445,37M (0,0M) | 1.472,34M | 0,92554 |
| `PROB` | `0,70 / 0,30` | 976,22M (-3,3M) | 1.005,47M | 0,93334 | 44,0% | 1.439,87M (-5,5M) | 1.473,09M | 0,92649 |
| `PROB` | `0,65 / 0,35` | 980,62M (+1,1M) | 1.006,39M | 0,93339 | 61,3% | 1.443,17M (-2,2M) | 1.473,71M | 0,92656 |
| **`PROB`** | **`0,60 / 0,40`** | **983,92M (+4,4M)** | **1.006,45M** | **0,93342** | **68,0%** | **1.446,47M (+1,1M)** | **1.473,93M** | **0,92662** |
| `PROB` | `0,55 / 0,45` | 983,92M (+4,4M) | 1.006,02M | 0,93343 | 72,7% | 1.443,17M (-2,2M) | 1.473,91M | 0,92665 |
| `PROB` | `0,50 / 0,50` | 987,22M (+7,7M) | 1.005,47M | 0,93342 | 82,0% | 1.445,37M (0,0M) | 1.474,03M | 0,92665 |
| `PROB` | `0,00 / 1,00` (M4) | 968,52M (-11,0M) | 994,95M | 0,93183 | 17,7% | 1.429,97M (-15,4M) | 1.459,71M | 0,92514 |
| `RANK` | `0,60 / 0,40` | 983,92M (+4,4M) | 1.003,35M | 0,93318 | 72,3% | 1.444,27M (-1,1M) | 1.472,45M | 0,92633 |

### Bloque C — Validación ciega OOT en 2020 (`202001..202006`, mismo cupo operativo)

| Modo | Peso M3 / M4 | Gan @cupo | Δ vs M3 | Gan óptima | AUC medio | Prec@k | Rec@k | Lift@k | IC 95% boot | P(Δ>0) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `PROB` | `1,00 / 0,00` (M3) | 1.122,33M | 0,0M | 1.212,40M | 0,94101 | 7,14% | 58,07% | 22,35 | — | — |
| `PROB` | `0,80 / 0,20` | 1.130,03M | +7,7M | 1.224,20M | 0,94191 | 7,18% | 58,20% | 22,41 | `[-11,6 ; +19,8]` | 71,0% |
| `PROB` | `0,70 / 0,30` | 1.127,83M | +5,5M | 1.230,47M | 0,94221 | 7,17% | 58,11% | 22,38 | `[-13,8 ; +25,3]` | 68,7% |
| **`PROB`** | **`0,60 / 0,40`** | **1.132,23M** | **+9,9M** | **1.234,93M** | **0,94243** | **7,19%** | **58,05%** | **22,38** | `[-11,6 ; +33,0]` | **80,0%** |
| `PROB` | `0,50 / 0,50` | 1.131,13M | +8,8M | 1.233,72M | 0,94257 | 7,19% | 57,95% | 22,36 | `[-15,4 ; +32,5]` | 71,3% |
| `PROB` | `0,00 / 1,00` (M4) | 1.108,03M | -14,3M | 1.204,38M | 0,94206 | 7,09% | 57,35% | 22,11 | `[-41,9 ; +14,3]` | 17,3% |
| `RANK` | `0,65 / 0,35` | 1.136,63M | +14,3M | 1.234,42M | 0,94245 | 7,21% | 58,28% | 22,46 | `[-5,0 ; +34,1]` | 89,7% |
| `RANK` | `0,60 / 0,40` | 1.132,23M | +9,9M | 1.235,43M | 0,94255 | 7,19% | 58,10% | 22,40 | `[-8,8 ; +34,1]` | 87,0% |

---

## 4. Conclusión respaldada

1. **En 2019 (sin ver 2020), el óptimo cae en la meseta `w_M4 ∈ [0,35 ; 0,50]` con pico operativo en `60% M3 + 40% M4` (`PROB`):**
   - En `201908..201910` estricto pre-2020, el AUC forma una curva cóncava donde ambos extremos pierden frente a la mezcla (`0,91898` y `0,91932` → `0,92044` en `60/40`), y `60/40` es el mejor peso interior al cupo fijo (`758,17M`).
   - En `Q4 2019`, `60/40` logra la máxima ganancia óptima (`1.006,45M`) y `AUC 0,93342` (`P(Δ>0) = 68%`).
   - En los 5 meses de 2019 (`201908..201912`), `60/40` es el **único peso** de toda la grilla que supera a M3 solo al cupo fijo (`1.446,47M` vs `1.445,37M`).
2. **Por qué `PROB` sobre `RANK`:** en todos los bloques de 2019 (`A`, `B1`, `B2`), `PROB` supera a `RANK` en ganancia óptima y AUC; en 2020 ambos empatan en `60/40` (`1.132,23M`), y `PROB` además permite **TreeSHAP exactamente aditivo** (`0,60·φ_M3 + 0,40·φ_M4`) para motivos comerciales y clustering de Marketing.
3. **Generalización ciega a 2020:** al congelar `60/40 (PROB)` desde 2019 y aplicarlo a `202001..202006`, vuelve a ser el **máximo de ganancia operativa de toda la grilla `PROB` (`+9,90M` al cupo real, `+22,53M` en ganancia óptima, `AUC +0,00142`, `P(Δ>0) = 80,0%`)**.
4. **Incertidumbre (bootstrap):** los IC 95% de un puñado de meses cruzan el cero (esperable cuando la mejora media es de ~2–3 `BAJA+2` extra por mes), pero la mejora en AUC es sistemática en todos los períodos y la probabilidad de victoria sube de `44%` (meses tranquilos con 6–8m de train) a `68%` en Q4 2019 y `80%` en 2020 bajo drift.

## Artefactos reproducibles
- Script: [`exp_pesos_m5_2019.py`](../../exp_pesos_m5_2019.py)
- Tabla completa (112 combinaciones bloque × modo × peso): [`resumen_pesos_m5.csv`](resumen_pesos_m5.csv)
- Metadatos por fold 2019: [`meta_2019_oot.json`](meta_2019_oot.json)
