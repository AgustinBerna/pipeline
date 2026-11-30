# Diccionario de la campaña

Una fila por cliente del mes. El archivo está ordenado por `rank_riesgo`; los empates de score se resuelven por ID. El puntaje oficial conserva precisión para que escribir y leer el CSV no altere el ranking.

| Campo | Significado |
| --- | --- |
| `numero_de_cliente` | Identificador único, entero y positivo. |
| `probabilidad` | Score oficial en [0,1]; no debe interpretarse como probabilidad calibrada de BAJA+2. |
| `enviar` | 1 para los primeros N del ranking; 0 para el resto. Una sola recomendación oficial. |
| `rank_riesgo` | Posición 1 = mayor riesgo. |
| `segmento_riesgo` | Crítico: primera mitad del cupo. Alto: resto del cupo. Medio: resto hasta el 10% de la cartera. Bajo: restantes. |
| `prioridad_comercial` | Alta o media para los contactos seleccionados; sin contacto para el resto. |
| `tendencia_riesgo` | Subiendo/Bajando si el percentil auxiliar largo cambia más de ±0,05; Estable o Sin_historia en los otros casos. |
| `saldo_cuentas` | Saldo observado; desconocido se conserva vacío. |
| `indice_score_saldo` | Score × saldo positivo; heurística de prioridad, no valor económico esperado. Reemplaza el nombre equívoco `prioridad_saldo_en_riesgo`. |
| `motivo_riesgo_1/2` | Variables originales con los mayores aportes positivos directos, calculados solo para contactos. Pueden quedar vacías. |
| `aporte_riesgo_1/2` | Aporte en el margen de los árboles, no porcentaje de probabilidad. |
| `stk_rank`, `stk_rank_lag1`, `stk_rank_delta1` | Percentil del auxiliar largo, anterior y cambio; información técnica de soporte. |
| `prob_congelado_2019` | Score del stack congelado. Se evalúa al mismo cupo oficial. |

No se infiere un canal de contacto ni una acción individual de retención sin datos o reglas comerciales que la respalden. El HTML contiene agregados; la cartera queda en el CSV local.
