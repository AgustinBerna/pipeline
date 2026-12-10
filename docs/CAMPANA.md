# Diccionario de la campaña

Una fila por cliente del mes. El archivo está ordenado por `rank_riesgo`; los empates de score se resuelven por ID. El puntaje oficial conserva precisión para que escribir y leer el CSV no altere el ranking.

| Campo | Significado |
| --- | --- |
| `numero_de_cliente` | Identificador único, entero y positivo. |
| `probabilidad` | Score oficial M5 = 60% M3 + 40% M4, en [0,1]. Si no hay M4 disponible, usa M3. La corrección por muestreo no demuestra calibración de BAJA+2. |
| `enviar` | 1 para los primeros N del ranking; 0 para el resto. Una sola recomendación oficial. |
| `rank_riesgo` | Posición 1 = mayor riesgo. |
| `segmento_riesgo` | Crítico: primera mitad del cupo. Alto: resto del cupo. Medio: resto hasta el 10% de la cartera. Bajo: restantes. |
| `prioridad_comercial` | Alta o media para los contactos seleccionados; sin contacto para el resto. |
| `tendencia_riesgo` | Subiendo/Bajando si el percentil auxiliar largo cambia más de ±0,05; Estable o Sin_historia en los otros casos. |
| `saldo_cuentas` | Saldo observado; desconocido se conserva vacío. |
| `indice_score_saldo` | Score × saldo positivo; heurística de prioridad, no valor económico esperado. Reemplaza el nombre equívoco `prioridad_saldo_en_riesgo`. |
| `motivo_riesgo_1/2` | Variables originales con los mayores aportes positivos directos, calculados solo para contactos. En M5 combina aportes de M3 y M4. Pueden quedar vacías. |
| `aporte_riesgo_1/2` | En M5, aportes TreeSHAP reexpresados en la escala del score y combinados 60/40. Si se usa M3 solo, conserva el método de caminos de árboles en el margen. No son porcentajes de clientes ni una explicación completa del score. |
| `perfil_marketing` | Describe hasta dos señales bancarias y sus valores observados. |
| `cluster_marketing_id`, `cluster_marketing` | Grupo de señales bancarias similares para los contactos seleccionados. Los grupos se construyen de nuevo cada mes. |
| `motivo_shap_1/2` | Principales señales bancarias positivas del análisis de Marketing. Incluye M3 y M4 si la campaña usa M5; excluye stacking y fechas. Su agrupación puede diferir de `motivo_riesgo_1/2`. |
| `dinamica_riesgo_marketing` | Etiqueta histórica conservada por compatibilidad. No determina la prioridad actual del dashboard. |
| `stk_rank`, `stk_rank_lag1`, `stk_rank_delta1` | Percentil del auxiliar largo, anterior y cambio; información técnica de soporte. |
| `prob_congelado_2019` | Score del stack congelado. Se evalúa al mismo cupo oficial. |
| `prob_stack_v2`, `prob_et_drift_pruned` | Scores de M3 y M4 cuando ambos están disponibles; permiten compararlos con la campaña oficial. |

No se infiere un canal de contacto ni una acción individual de retención sin datos o reglas comerciales que la respalden. El HTML contiene agregados; la cartera queda en el CSV local.
