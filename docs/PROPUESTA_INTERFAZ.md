# Propuesta: pantalla local para la demostración

Una pantalla sencilla permitiría seleccionar el CSV que entregue la cátedra y ejecutar el mismo pipeline desde la computadora. Mostraría el mes, el tiempo transcurrido y el estado de cada etapa:

1. Recibir y validar el archivo.
2. Revisar calidad y completar etiquetas de meses anteriores.
3. Reentrenar auxiliares y M3, o informar si se recuperó un modelo válido.
4. Calcular scores y comparar con el congelado.
5. Validar y generar la campaña.
6. Publicar el HTML y habilitar la descarga del CSV.

Cada etapa tendría estados «pendiente», «en curso», «completa» y «falló», con explicaciones de las alertas. El progreso se basaría en eventos reales del proceso; no en porcentajes simulados. Si falla, mostraría qué quedó conservado y cómo reintentar. Mientras corre, se deshabilitaría iniciar otra ejecución.

La propuesta reutiliza los controles y modelos existentes. No cambia el entrenamiento ni requiere subir los datos a la nube. Permitiría observar el avance en vivo junto al profesor.

**Es una propuesta para el equipo: esta PR incluye la operación por comando y el HTML final, pero todavía no implementa esta pantalla.**
