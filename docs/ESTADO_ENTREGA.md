# Estado de los compromisos

| Frente | Estado implementado y validado | Pendiente |
| --- | --- | --- |
| Alertas y calidad | Explicaciones de qué pasó, efecto, respuesta automática y acción del operador; catálogo de 39 ejemplos; control de clientes ausentes antes de calcular bajas. Junio: 47 variables rotas; corregido para scoring y excluido de M3 y auxiliares. | Validar en 2019 el umbral de exclusión por importancia; actualmente solo mide y alerta. El control de padrón es heurístico. |
| Ejecución | Orden mensual, campaña validada y mes confirmado después de CSV y reporte; recuperación de publicación interrumpida. Nueve meses completos probados. | Ningún bloqueo de este alcance. |
| Tiempo y fallas | Cartera completa, M3 y auxiliares reentrenados. Máximo 3 min 59 s. Las pruebas de fallos confirman recuperación de modelos válidos. | Repetir medición si cambia el equipo o la configuración. |
| Dashboard | Rehecho por público: Negocio, Marketing, Alertas y Detalle técnico, curvas y comparación acumulada, drift, métricas y tiempos. [Ejemplo para compartir](DASHBOARD.md). | Calibración y AUC adversarial son ampliaciones opcionales. |
| CSV | Campos comerciales, clientes completos, sin duplicados, scores válidos, enviar 0/1, cupo y ranking verificados. | Revisar utilidad de los campos con negocio al utilizarlos. |
| Comparador | Recalibrado oficial y stack congelado de 2019, mismo mes/cupo; congelado verificado intacto. Resultados reales en el reporte. | No afirmar superioridad universal de ninguna estrategia. |
| Defensa | Corte de fotos 201901–201912, targets iniciales hasta 201910 y target combinado documentados. Resultado de Optuna incorporado: trial 67, peso 1,3952 y parámetros coincidentes con producción. | Comparar targets y aislar el efecto del peso con un experimento controlado; verificar código/cortes de BO e IPC. |
| Pantalla para cargar CSV | [Propuesta documentada](PROPUESTA_INTERFAZ.md). La operación por comando ya funciona. | Implementar la interfaz si el equipo decide sumarla. |

## Listo para recibir el CSV

La carpeta local `benchmark_completo/` conserva modelos e historia completos hasta junio y está lista para julio. `benchmark_completo_clase/` probó julio–septiembre en una copia; no adelantó el checkpoint que se usará en clase. No usar la demo ni las muestras como entorno productivo.

```bash
PROD_HILOS=4 .venv/bin/python scripts/operar_csv.py \
  --entorno benchmark_completo --mes 202007 --archivo /ruta/202007.csv
```

El CSV solo no alcanza en un clon vacío: también deben estar los modelos y la historia. La preparación ya está hecha en la carpeta local entregada. Ver [benchmark](BENCHMARK.md) y [guía de operación](OPERACION.md).
