# Mediciones del pipeline M5

La configuración combina 60% M3 y 40% M4 y mantiene el comparador congelado de 2019. Los tiempos de 8:16 y 3:27–3:59 eran de M3 con auxiliares: quedan como [antecedente histórico](BENCHMARK_M3_HISTORICO.md), no como tiempo actual.

## Configuración de clase verificada

Julio se completó con **ocho hilos, UMAP y permisos normales del lanzador** en **691,758 s (11:32)**, desde el inicio de copia hasta CSV y reporte publicados. Fueron 154.772 clientes y 4.803 contactos, sin recuperar modelos por fallas. M3 y M4 entrenaron hasta mayo; el congelado quedó intacto. Las probabilidades y contactos coinciden con la corrida de cuatro hilos.

El lanzador y el worker web usan ocho hilos por defecto; se puede sobrescribir con `PROD_HILOS`. Equipo: Apple M4 Pro, 14 CPU lógicas y 48 GiB de RAM. Esta medición es por comando; las pruebas HTTP verifican el worker, pero no se repitió una carga completa desde el navegador. Cambiaron hilos, permisos y carga concurrente frente a la primera prueba: no se atribuye la diferencia exclusivamente a los hilos.

## Verificación de las correcciones, 10 de diciembre

La primera corrida de julio con cuatro hilos publicó CSV y reporte en **982,962 s (16:23)**: no cumplió los 15 minutos. Validó 154.772 clientes y 4.803 contactos, sin respaldo de modelos. M3 tardó 792,6 s y M4 463,4 s en paralelo. Las probabilidades de M3, M4, M5 y congelado coinciden exactamente con la corrida anterior; el cupo cambió por la regla R2 que ya venía de main.

Se ejecutó dentro del sandbox de la herramienta, que impidió escribir la caché de UMAP y activó t-SNE. Durante parte de la prueba se regeneró otro reporte y se ejecutó una prueba sintética; no se aisló su impacto en la duración. Se verificó que UMAP importa con los permisos normales del lanzador. Esta corrida demuestra la publicación y la medición del exceso, pero no representa un equipo aislado. Ver [evidencia de las correcciones](evidencia/verificacion_operativa_20261210.json).

## Antecedentes M5 guardados

| Mes | Clientes | Contactos | Hasta publicación | Total web |
| --- | ---: | ---: | ---: | ---: |
| 202007 | 154.772 | 4.541 | 650,309 s (≈10:50) | Sin medición web |
| 202008 | 156.234 | 4.042 | 647,979 s (≈10:48) | 647,998 s |
| 202009 | 157.519 | 4.621 | 677,328 s (≈11:17) | 677,350 s |

Las tres campañas se validaron sin recuperación de modelos y con cuatro hilos. Datos de `tiempos.json`, `historial.json` y resultados del worker: [evidencia agregada](evidencia/tiempos_m5_20261210.json). Son anteriores al arreglo del reloj y al cambio R2 de `main` (`2a20561`), que incluye cortes maduros de calibración de 2019. No atribuir estos cupos o tiempos a una nueva corrida.

## Medición corregida

Se toma el máximo de los relojes monotónico y de pared: cuenta suspensiones y no resta tiempo cuando el reloj civil retrocede. Un adelanto manual puede sobreestimar la duración. El pipeline mide desde la recepción registrada hasta publicar CSV y reporte; el worker añade arranque y preparación de entregables web.

No se reescriben registros históricos. Marzo tenía 3.355,221 s hasta reportes y 618,453 s en la medición final anterior. El dashboard muestra el mayor valor como mínimo observado y explica la discrepancia. No se presenta esa corrida como cumplimiento ni se inventa un total exacto.

`CORTAR_ENTRENAMIENTO_POR_TIEMPO=False`: se conserva el entrenamiento completo y se alerta si supera 900 s. Configurar el límite no garantiza terminar dentro de él. Repetir la medición al cambiar hardware, datos o configuración.

## Repetir en una copia

```bash
.venv/bin/python scripts/preparar_clase.py --checkpoint /ruta/checkpoint_junio --destino contexto/ensayo_nuevo
PROD_HILOS=8 .venv/bin/python scripts/operar_csv.py --entorno contexto/ensayo_nuevo --mes 202007 --archivo /ruta/202007.csv
```

Para medir toda la interfaz, iniciar `scripts/interfaz.py` sobre esa copia y cargar el CSV en el navegador. Conservar `entorno_clase/` en junio antes de recibir los archivos del profesor.

En un clon vacío, `scripts/benchmark_completo.py --dataset /ruta/dataset --destino contexto/checkpoint_junio` inicializa 2019 y procesa enero–junio. Esa preparación se hace antes de clase y queda fuera del límite mensual.
