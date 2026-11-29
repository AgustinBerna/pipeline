# Próxima variante: BO de las señales de riesgo

Experimento pendiente. La ablación de señales con hiperparámetros fijos es el primer paso. Esta variante se evalúa en un checkpoint separado del productivo y del experimento actual.

## Ramas y targets

- **Reciente:** entrena con el último mes elegible con etiquetas maduras hasta `t−2`. Puntúa la foto de `t` sin lags.
- **Histórica:** entrena con hasta seis meses elegibles hasta `t−2`, con un mínimo de tres. Puntúa la foto de `t` y sus variables históricas. Con el panel de 2019, empieza en mayo.
- **Control de target:** `BAJA+1 + BAJA+2` son positivos.
- **Target directo:** solo `BAJA+2` es positivo. Todas las `BAJA+1` se conservan como negativas.
- En ambos targets, conservar todos los casos de baja y la misma muestra de `CONTINUA` dentro de cada rama. Empezar con 30% de `CONTINUA` en la reciente y 15% en la histórica. Emparejar las semillas 101 y 202. Mantener fijas las fracciones durante la BO inicial.

## Orden y cortes de la búsqueda

1. Ejecutar una BO **por rama y target**, con el mismo presupuesto de trials y las mismas ventanas para los dos targets. Buscar complejidad del árbol, regularización y rondas. Optimizar el AUC mensual medio de `BAJA+2`, evaluado sin submuestreo. Registrar AP y capturas al mismo top `N`.
2. Usar mayo, junio, julio y agosto de 2019 como validación walk-forward común. Para puntuar mayo se puede entrenar hasta marzo; para junio, hasta abril; para julio, hasta mayo; para agosto, hasta junio. Cada mes se preprocesa solo con las fotos que ya estaban disponibles. Los meses excluidos por calidad no entran en las ventanas de entrenamiento.
3. Congelar los hiperparámetros de las ramas finalistas y regenerar sus scores históricos con el corte de cada mes. Guardar los dos percentiles por cliente y mes y la cantidad de meses usados en la rama histórica. Los scores que todavía no se pueden calcular quedan en `NaN`.
4. Comparar los targets de las ramas dentro de M3 al mismo cupo de validación. Las dos ramas pueden quedar con targets distintos. Después, con esas ramas fijas, hacer la BO de M3 en agosto usando **ganancia exacta al mismo top `N`**. M3 final conserva inicialmente el target combinado; su BO puede ajustar `peso_b2`. Reutilizar los scores de nivel 1 en todos los trials de M3.
5. Congelar configuraciones y cupo antes de evaluar octubre. En octubre se puntúa con modelos entrenados con etiquetas hasta agosto. No usar resultados de octubre para elegir ramas, targets ni hiperparámetros. Como octubre ya se exploró en experimentos previos, reportarlo como test de este protocolo y confirmar en meses que no hayan influido en su diseño.

## Criterio operativo

Comparar contra la ablación de hiperparámetros fijos **al mismo `N`**. Registrar ganancia exacta, `BAJA+2` capturadas, AUC, AP y tiempo mensual. El objetivo operativo es **aproximadamente 7–8 minutos para reentrenar y puntuar un mes**, con el tiempo de respaldo registrado por separado. La BO se ejecuta fuera de la operación mensual. Si la variante gana, sus hiperparámetros se reutilizan en cada reentrenamiento mensual.
