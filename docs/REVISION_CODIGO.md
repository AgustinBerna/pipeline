# Selección temporal: qué se comprobó en código

Revisión del 10 de diciembre de 2026 sobre `main` en `2a20561` y `experimento-senales` en `ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb`. La afirmación anterior «enero–junio de 2020 se usó para seleccionar variantes» era demasiado concluyente al basarse en documentación. El código comprueba comparaciones; no reconstruye por sí solo la decisión manual que llevó a producción.

## Recorrido de producción

- `main.py`, `cmd_entrenar_base`: solicita solo las fotos 201901–201912 y reconstruye clases con corte 201912. Los targets llegan hasta 201910.
- `main.py`, `_procesar_mes`: incorpora la foto recibida, cierra etiquetas observables y entrena hasta T−2. Usa parámetros fijos de `config.py`; no llama a Optuna ni busca el peso ganador de la mezcla.
- `config.py`: fija `PESO_MODELO_2=0.40`. `main.py` aplica esa constante. No elige el peso mirando ganancia futura.
- `src/monitoreo.py`, `elegir_corte_mensual`: usa cortes de calibración e historial hasta T−2. Es adaptación con resultados ya maduros, diferente de redefinir retrospectivamente la arquitectura con todo 2020.

Esto verifica el corte temporal del recorrido inspeccionado. No demuestra cómo se eligieron originalmente todos los hiperparámetros, features y umbrales.

## Scripts experimentales

Estos archivos pertenecen a la rama experimental y no se ejecutan al recibir un CSV mensual. Se pueden consultar en el commit fijado: [comparación de señales](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/exp_senales.py), [barrido de pesos](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/exp_pesos_m5_2019.py), [BO Nivel 1](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/bo_nivel1.py) y [BO E3A](https://github.com/AgustinBerna/pipeline/blob/ff4e7a694f6a99bb5b27e37f306dd4fb0e62e4cb/bo_e3a_extratrees.py).

| Código | Comportamiento observado | Conclusión y límite |
| --- | --- | --- |
| `exp_senales.py`, `comparar` | Recorre 202001–202006, reconstruye resultados con T+1/T+2, compara ganancias y escribe CSV. La variante se recibe por CLI en `ejecutar`. | Compara variantes en 2020; no promueve automáticamente un ganador a `config.py`. |
| `exp_pesos_m5_2019.py` | Evalúa una grilla de pesos y dos mezclas por bloques: agosto–octubre de 2019, bloques que incluyen noviembre/diciembre y enero–junio de 2020. Exporta todas las filas. | Analiza pesos también en 2020; no reescribe el peso de producción. |
| `bo_nivel1.py`, `preparar` y selección de `best_trial` | Lee fotos 201901–201912, valida en 201907–201910 y elige con esa validación. | Este selector está restringido a 2019. No acredita el origen de todos los modelos productivos. |
| `bo_e3a_extratrees.py`, constantes y flujo final | BO y selección de finalistas usan 201908; después ejecuta confirmación incluyendo 2020. | El selector usa 2019. Es una variante E3A, no evidencia del origen del trial 67 de M3. Algunos comentarios antiguos no coinciden con las constantes ejecutadas. |

Aunque la foto se llame 201911 o 201912, su etiqueta BAJA+2 necesita enero/febrero de 2020. Esos bloques no sirven como selección estrictamente contenida en 2019. Agosto–octubre sí cierra etiquetas dentro de 2019.

**Sin demostrar:** qué resultados consultó el equipo antes de fijar M4, el 60/40, umbrales y otras variantes; y el código original de la BO del M3 vigente. No se encontró selección automática con 2020 en los scripts inspeccionados. Su ausencia tampoco certifica que toda la selección haya sido independiente de 2020: pudo existir una decisión manual o código externo.

Ejemplo del problema hipotético: probar 60/40 y 80/20 con enero–junio de 2020 y conservar el que más gana usaría 2020 para definir la estrategia. Ejecutar una estrategia fijada previamente, reportar resultados y reentrenar con etiquetas ya disponibles es diferente. No se cambiaron pesos ni estrategias en esta corrección operativa.
