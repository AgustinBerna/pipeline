# Estado de entrega — 10 de diciembre de 2026

| Frente | Implementación | Alcance o pendiente |
| --- | --- | --- |
| Flujo | Meses consecutivos y sin repetición; CSV y reporte antes de confirmar. | Comenzar julio desde junio. |
| Modelos | M5 60/40, M3, M4 y congelado 2019. | Revisar procedencia de decisiones manuales; ver REVISION_CODIGO.md. |
| Recuperación M4 | Conserva su esquema; una validación fallida de M4 no descarta un M3 válido. Registra corte y variables efectivos. | Si no existe M4 válido, usa M3 y conserva el congelado como alternativa. |
| Persistencia | Errores al guardar modelos revierten la transacción completa. | Conservar el journal ante interrupciones. |
| Tiempo | Incluye suspensiones; conserva evidencia histórica discrepante. | Julio medido en 11:32 con ocho hilos. No corta entrenamiento por tiempo; otros meses/equipos requieren su medición. |
| Arranque | Lanzador a `entorno_clase/`; copia validada de junio, etiquetada Clase. | Preparar modelos e historia en cada equipo; no vienen con GitHub. |
| Dependencias | Lock completo con UMAP y sus dependencias. | Validado localmente con Python 3.11; otros sistemas requieren su propia verificación. |
| Dashboard | Campañas, Marketing, Alertas y Detalle técnico. | Usar el HTML generado en el entorno; `docs/dashboard.html` es un ejemplo. |

Ver [arranque](../LEEME_PRIMERO.md), [mediciones](BENCHMARK.md), [operación](OPERACION.md) y [evidencia de código](REVISION_CODIGO.md). Las ganancias son evaluaciones retrospectivas de la consigna, no ingresos observados de una campaña real.
