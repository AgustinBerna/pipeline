# Presentación del pipeline

La presentación interactiva está en [`index.html`](index.html). Tiene 10 diapositivas, diagramas de flujo, explicaciones de las decisiones y enlaces al código del repositorio.

## Abrir en el navegador

Una vez habilitado GitHub Pages, la dirección pública es:

**https://agustinberna.github.io/pipeline/**

Para verla sin conexión, descargar `docs/index.html` y abrir ese archivo con el navegador. El HTML incluye sus estilos y scripts; no requiere instalar dependencias ni ejecutar el pipeline. Los enlaces al código sí requieren conexión.

## Habilitar GitHub Pages después del merge

Un administrador del repositorio debe realizar esta configuración una sola vez:

1. Abrir **Settings → Pages** en `AgustinBerna/pipeline`.
2. En **Build and deployment → Source**, elegir **Deploy from a branch**.
3. Seleccionar la rama **main**, carpeta **/docs**, y guardar.
4. Esperar a que GitHub termine la publicación y abrir la dirección indicada arriba.

El archivo `.nojekyll` permite servir el HTML directamente. Después de esta configuración, las actualizaciones de `docs/index.html` en `main` se publican automáticamente.

## Durante la exposición

- Usar las flechas del teclado o los controles de navegación para avanzar.
- Activar **Modo presentación** para ampliar el área disponible.
- Abrir los botones de detalle para explicar una decisión.
- Usar **Ver código y evidencia** para elegir el archivo que se quiere mostrar.

El recorrido principal termina en los experimentos; el dashboard se muestra por separado.

## Mantenerla alineada con el código

Revisión funcional realizada el 10 de diciembre de 2026 sobre `main` en `4dceb0c787b45e5a2f7bb9a9ddd64c7d555a7169`. Se cotejaron las 10 diapositivas, las decisiones desplegables y los anexos con el código, incluyendo M5, los aportes de Marketing, el cupo acumulado, los respaldos y el corte por tiempo desactivado.

Los enlaces a funciones quedan fijados a una revisión concreta para que sus números de línea sigan siendo verificables. Al cambiar el pipeline, revisar también los diálogos y actualizar la revisión y las líneas de las fuentes; que GitHub Pages se publique no significa que el relato se actualice automáticamente. Los experimentos mantienen su revisión histórica y sus propios controles.

Para una exposición de menos de 15 minutos: reservar aproximadamente 11–12 minutos para las diapositivas y abrir solo los detalles necesarios para responder preguntas.

La diapositiva de experimentos incluye Ridge, variables de ausencia, reparación de roturas, stacking, targets y pesos M3/M4. Cada fila abre el diseño, los resultados y sus límites. Muestreo, semillas, pandemia y perfiles comerciales quedan en «Otras pruebas y aprendizajes», sin agregar diapositivas al recorrido. El resumen con fuentes está en [Experimentos de la presentación](evidencia/experimentos_presentacion.md).
