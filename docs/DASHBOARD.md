# Dashboard de seguimiento

| Solapa | Qué muestra |
| --- | --- |
| **Resultados** | Cartera y contactos del mes, bajas capturadas y ganancia de campañas evaluadas. |
| **Marketing** | Prioridad de contacto, perfiles bancarios, mapa y fichas con evolución del score. |
| **Alertas** | Incidentes de la corrida: qué pasó, qué hizo el sistema y qué revisar. |
| **Detalle técnico** | AUC, precisión y lift al cupo, AP, captura de bajas, curvas, drift y tiempos. Enlace a la presentación para la arquitectura. |

Los modelos se identifican como M3, M4, M5 y Congelado 2019. La comparación usa los registros de cada mes y el mismo cupo. El score oficial y las explicaciones de Marketing respetan el modelo registrado; las corridas históricas de M3 no se presentan como M5.

En Marketing, TreeSHAP resume los aportes bancarios positivos; SVD y K-Means forman perfiles y UMAP los visualiza. En las corridas actuales, los aportes combinan M3 y M4 según los pesos de M5. Se excluyen las señales `stk_*` del agrupamiento para facilitar la interpretación bancaria. Las fichas permiten explorar el score y sus señales, sin atribuir causalidad al abandono.

## Ejemplo compartible

Abrir `dashboard.html` o publicarlo en GitHub Pages junto con esta carpeta. Es un HTML autónomo: permite recorrer las cuatro solapas sin instalar Python ni ejecutar el pipeline.

La vista conserva las métricas agregadas del ensayo guardado (foto 202009; evaluaciones hasta 202007). El mapa, los identificadores, las fichas, los scores y las señales individuales de Marketing son simulados. No se publica el CSV de campaña ni registros individuales reales. Los tiempos pertenecen al ensayo guardado, no a un nuevo benchmark.

Para regenerarlo desde un reporte local:

```sh
python scripts/generar_dashboard_compartible.py /ruta/al/reporte_produccion.html docs/dashboard.html
```

El script comprueba que no queden identificadores originales ni rutas locales. La vista operativa del pipeline permanece sin cambios.

## Reporte operativo local

El reporte real se genera en `output/reporte_produccion.html`. Conservar `tiempos.js` y el CSV de campaña junto al HTML. Clonar el repositorio no descarga los datos ni los modelos de una corrida.

Para regenerar el HTML con el estado guardado, sin reentrenar:

```sh
python scripts/actualizar_reportes.py /ruta/al/entorno
```

La interfaz para cargar CSV y seguir la ejecución se explica en [la guía de uso](PROPUESTA_INTERFAZ.md). El catálogo de controles programados está en la presentación, en **Fallas y monitoreo → Ver controles programados**; los incidentes de cada corrida permanecen en **Alertas**.
