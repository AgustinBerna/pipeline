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
