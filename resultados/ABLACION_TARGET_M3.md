# Ablación del target de M3

Evaluación walk-forward de enero a junio de 2020. Se mantuvieron fijos el nivel 1 combinado (`BAJA+1 + BAJA+2`), las 39 variables de stacking, las tres semillas y el 20% de `CONTINUA` en M3. La comparación principal usa los mismos 22.536 contactos acumulados para todo modelo, con el top N del control en cada mes. Solo `BAJA+2` cuenta como acierto.

| Variante | AUC medio BAJA+2 vs. BAJA+1 | BAJA+1 en top N | BAJA+2 en top N | Ganancia al mismo N (M) | Δ mismo N (M) | Δ cupo propio vs. control (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control, target combinado | 0,4105 | 1.911 | 1.584 | 1.122,66 | 0,00 | 0,00 |
| [BAJA+2 directo, BAJA+1 negativa ponderada](m3_b2_exacto.csv) | 0,4528 | 1.849 | 1.552 | 1.087,46 | −35,20 | −8,33 |
| [BAJA+2 directo, BAJA+1 excluida](m3_b2_sin_b1.csv) | 0,4340 | 1.867 | 1.570 | 1.107,26 | −15,40 | −9,57 |
| [Target combinado, peso 3 para BAJA+2](m3_b2_peso3.csv) | 0,4162 | 1.892 | 1.582 | 1.120,46 | −2,20 | −1,57 |

La variante directa con `BAJA+1` negativa mejoró el AUC entre las dos bajas en los seis meses. Sacó 62 `BAJA+1` del top N, pero capturó 32 `BAJA+2` menos. El cupo restante pasó a 94 casos adicionales de `CONTINUA`.

Peso 3 fue la alternativa más cercana al control, con una diferencia de dos `BAJA+2` capturadas al mismo cupo. Su óptimo suavizado retrospectivo sumó 1.206,58 M frente a 1.210,92 M del control. Ninguna variante ganó con el mismo cupo ni con su cupo propio en el acumulado. Se conserva el target combinado y el peso vigente de M3. Los CSV no contienen tiempos de ejecución.

[Código de la ablación](https://github.com/AgustinBerna/pipeline/commit/216414c7ed3cabbc545c33853a5e8fb51bf29328).
