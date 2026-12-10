"""Explicaciones de controles existentes. No agrega incidentes al historial.

Los textos originales se conservan como evidencia. Un error desconocido nunca
se interpreta como falta de tiempo, de memoria ni como una campaña completa.
"""
import config as cfg


def catalogo_alertas():
    catalogo = []

    def add(id, grupo, titulo, ejemplo, impacto, automatico, revisar, regla, nivel='atencion', alcance='Implementado'):
        catalogo.append(dict(id=id, grupo=grupo, titulo=titulo, que_paso=ejemplo,
                            impacto=impacto, automatico=automatico, revisar=revisar,
                            regla=regla, nivel=nivel, alcance=alcance))

    corregir = 'Trata la variable como dato faltante (NaN) para calcular los scores. No inventa valores.'
    efecto = 'El modelo pierde información de esa variable; la campaña puede completarse con esa limitación.'
    pedir = 'Revisar la extracción con el responsable del dato antes del próximo mes.'
    add('columna', 'Datos', 'Falta una variable en el archivo', 'Ejemplo: no llegó la columna de saldo.', efecto, corregir, pedir, 'Columna del esquema del modelo ausente.', 'critica')
    add('nulos', 'Datos', 'Una variable llegó casi vacía', 'Ejemplo: 99% de los saldos están vacíos; antes era 10%.', efecto, corregir, pedir, f'Al menos {cfg.Q_UMBRAL_ROTA:.0%} nulos y menos de 50% en referencia.', 'critica')
    add('salto_nulos', 'Datos', 'Faltan muchos más valores que el mes anterior', 'Ejemplo: datos vacíos pasan de 5% a 70% en un mes.', efecto, corregir, pedir, f'Aumento mayor a {cfg.Q_SALTO_NULOS_PREV*100:g} puntos porcentuales.', 'critica')
    add('ceros', 'Datos', 'Una variable llegó casi toda en cero', 'Ejemplo: los consumos figuran en cero para casi todos los clientes.', efecto, corregir, pedir, f'Al menos {cfg.Q_UMBRAL_ROTA:.0%} ceros y menos de 50% en referencia.', 'critica')
    add('constante', 'Datos', 'Variables sin variación entre clientes', 'Ejemplo: una variable tiene el mismo valor para todos los clientes con datos, aunque antes variaba.', efecto, corregir, pedir, 'Desvío cero en una variable que variaba en referencia.', 'critica')
    add('aumento_nulos', 'Datos', 'Aumentaron los datos vacíos', 'Ejemplo: valores vacíos pasan de 10% a 45% respecto de la referencia.', 'Puede haber menor calidad de información; este aviso solo no detiene la campaña.', 'Mantiene los valores recibidos. Si se activa otro control de rotura, aplica su corrección.', pedir, f'Aumento mayor a {cfg.Q_DELTA_NULOS*100:g} puntos porcentuales frente a referencia.')
    add('aumento_ceros', 'Datos', 'Aumentaron los valores en cero', 'Ejemplo: cuentas con saldo cero pasan de 10% a 45%.', 'Puede ser un cambio real o un problema de extracción; hace falta revisar el origen.', 'Mantiene los valores si no cumplen una regla de rotura.', pedir, f'Aumento mayor a {cfg.Q_DELTA_CEROS*100:g} puntos porcentuales frente a referencia.')
    add('padron', 'Datos', 'Cambió mucho la cantidad de clientes', 'Ejemplo: la cartera pasa de 100.000 a 140.000 clientes.', 'El tamaño de campaña puede cambiar. El aviso de volumen no demuestra que falten clientes.', 'Registra el cambio; otro control verifica por separado los clientes ausentes.', 'Confirmar altas, cambios de alcance y completitud de la extracción.', f'Variación mayor a {cfg.Q_DELTA_FILAS:.0%} frente al mes anterior; 50% frente a referencia si no hay mes anterior.')
    add('nuevas', 'Datos', 'Llegaron columnas nuevas', 'Ejemplo: el CSV incorpora una variable de uso de la app.', 'El modelo actual no aprovecha esa información.', 'Ignora las columnas que no pertenecen al esquema del modelo.', 'Evaluar su utilidad en un experimento antes de incorporarlas.', 'Columna nueva fuera del esquema.', 'info')
    add('importancia', 'Datos', 'Los datos dañados pesan mucho en el modelo', 'Ejemplo: las variables rotas concentran 25% de la importancia directa de las variables base.', 'Pocas variables dañadas también pueden afectar mucho al score. No mide la pérdida de ganancia.', 'Registra el impacto. La exclusión por importancia solo se aplica si su umbral está activado.', 'Revisar las variables importantes y validar en 2019 el umbral antes de activarlo.', f'Aviso por encima de {cfg.UMBRAL_ALERTA_IMPORTANCIA_ROTA:.0%}; umbral de exclusión actual: {cfg.MAX_IMPORTANCIA_ROTA_PARA_TRAIN if cfg.MAX_IMPORTANCIA_ROTA_PARA_TRAIN is not None else "en observación"}.', 'critica')
    add('exclusion', 'Datos', 'Este mes no se usará para entrenar', 'Ejemplo: junio llega con 47 variables rotas.', 'Se puede generar su campaña, pero ese mes no alimentará futuros entrenamientos.', 'Corrige las variables rotas para puntuar y excluye el mes de M3 y de los dos auxiliares.', 'Revisar el origen y confirmar qué meses quedaron excluidos.', f'Más de {cfg.MAX_ROTAS_PARA_TRAIN} variables rotas, exclusión manual o regla de importancia activa.', 'critica')

    for id, titulo, ejemplo, regla in [
        ('psi_score', 'Cambió la distribución de los scores', 'Ejemplo: PSI del score de 0,34.', f'PSI del score mayor a {cfg.ALARMA_PSI_SCORE}.'),
        ('psi_ponderado', 'Cambiaron datos que pesan en el modelo', 'Ejemplo: PSI ponderado de 0,18.', f'PSI ponderado mayor a {cfg.ALARMA_PSI_PONDERADO}.'),
        ('psi_top', 'Cambiaron varias variables importantes', 'Ejemplo: cuatro variables del grupo más importante superan PSI 0,25.', f'Al menos {cfg.ALARMA_TOP_MOVIDAS} de las top-{cfg.TOP_VARS_IMPORTANTES} con PSI > 0,25.'),
    ]:
        add(id, 'Cambios en los datos', titulo, ejemplo, 'Hay una señal de cambio, pero no prueba que haya bajado la calidad del modelo.', 'Registra la alerta. La decisión de actualizar depende de la política configurada y de los datos disponibles.', 'Mirar las variables afectadas y, cuando estén las bajas, comparar las métricas del mes.', regla)
    add('auc', 'Calidad del modelo', 'Bajó la capacidad de ordenar el riesgo', 'Ejemplo: AUC de una campaña evaluada baja de 0,90 a 0,87.', 'El último resultado evaluable es peor que la referencia de 2019; no describe todavía la campaña nueva.', 'En modo auto, puede decidir recalibrar si hay datos sanos nuevos y no tomó antes otra decisión.', 'Comparar AUC y ganancia en varios meses; revisar la calidad de los datos.', f'Caída de AUC mayor a {cfg.CAIDA_AUC_RECALIBRAR}. No es una alerta independiente en todos los modos.', alcance='Condicional: política auto')

    for id, nombre in [('m3', 'M3'), ('auxiliares', 'los dos modelos auxiliares')]:
        for causa in ['tiempo', 'error']:
            add(id+'_'+causa, 'Entrenamiento', ('Se agotó el tiempo para actualizar ' if causa=='tiempo' else 'Falló la actualización de ')+('M3' if id=='m3' else 'los auxiliares'),
                ('Ejemplo: se alcanzó el tiempo reservado al entrenamiento de ' if causa=='tiempo' else 'Ejemplo: ocurrió un error al entrenar ')+nombre+'.',
                'Si los modelos anteriores son válidos y el resto del proceso termina, se genera la campaña con ellos.',
                'Descarta la actualización fallida y usa el último '+('M3 válido.' if id=='m3' else 'par completo de auxiliares válidos.'),
                'Revisar duración y recursos antes del próximo mes.' if causa=='tiempo' else 'Revisar el error técnico y corregir su causa antes del próximo mes.',
                'Se reserva tiempo para generar scores y reportes; no equivale a exceder el límite total.' if causa=='tiempo' else 'Error controlado de entrenamiento o validación; la causa exacta queda en el detalle técnico.', 'critica')
    for causa in ('tiempo', 'error'):
        add('m4_' + causa, 'Entrenamiento', 'No se pudo actualizar M4',
            'Ejemplo: falla el entrenamiento o la validación del segundo modelo.',
            'La campaña usa el M4 anterior si es válido; si no existe, usa M3 solo.',
            'Conserva el esquema del modelo de respaldo y registra cuál se utilizó.',
            'Revisar el error y los recursos antes del próximo mes.',
            'Error controlado al entrenar o validar M4.', 'critica')
    add('tiempo_total', 'Ejecución', 'La ejecución completa superó el límite', 'Ejemplo: desde la recepción hasta publicar las salidas pasaron 920 segundos.', 'La campaña está confirmada, pero esa ejecución incumplió el límite de tiempo.', 'Conserva las salidas y registra el tiempo total medido.', 'Revisar el origen del reloj, la duración por etapa y los recursos antes de la siguiente ejecución.', f'Recepción final mayor a {cfg.LIMITE_TIEMPO_SEG:g} segundos.', 'critica')

    impacto_fallo = 'El intento no confirma una campaña nueva; la campaña anterior no corresponde a este mes.'
    rollback = 'Interrumpe este intento y conserva el estado confirmado anterior.'
    fallos = [
        ('duplicados', 'Un cliente aparece repetido', 'Ejemplo: el mismo número de cliente figura en dos filas.', 'Corregir duplicados en la fuente; no elegir una fila arbitrariamente.'),
        ('ids', 'Identificadores inválidos o ausentes', 'Ejemplo: falta numero_de_cliente o hay IDs vacíos, negativos o decimales.', 'Corregir los identificadores antes de repetir la ejecución.'),
        ('mes', 'El archivo tiene un mes incorrecto', 'Ejemplo: se pide procesar junio, pero el CSV contiene filas de mayo.', 'Confirmar el mes de las filas y el comando utilizado.'),
        ('target', 'La entrada contiene la clase', 'Ejemplo: el CSV mensual trae clase_ternaria.', 'Usar el archivo de producción sin la variable de resultado.'),
        ('vacio', 'El archivo no tiene clientes', 'Ejemplo: llegó solo el encabezado.', 'Revisar la extracción y reemplazar el archivo vacío.'),
        ('incompleto', 'Faltan demasiados clientes del mes anterior', 'Ejemplo: desaparecen 20% de los IDs, incluso si llegaron otros nuevos.', 'Confirmar que la extracción esté completa antes de interpretar las ausencias como bajas.'),
        ('orden', 'Se intentó procesar fuera de secuencia', 'Ejemplo: llega agosto cuando todavía falta confirmar julio.', 'Procesar el siguiente mes pendiente. No forzar meses ya confirmados.'),
        ('archivo', 'Falta un archivo necesario', 'Ejemplo: no se encuentra el CSV mensual, una foto histórica o un modelo.', 'Consultar el archivo exacto en el detalle técnico y restaurarlo desde una copia válida.'),
        ('estado', 'No hay un estado válido para continuar', 'Ejemplo: falta inicializar, el estado es incompatible o no hay señales auxiliares.', 'Revisar la inicialización y los archivos del estado; conservar la copia anterior.'),
        ('futuro', 'Un control detectó información futura', 'Ejemplo: un modelo usó targets que aún no estaban disponibles para ese mes.', 'Corregir los cortes temporales o restaurar un estado anterior válido.'),
        ('salida', 'La campaña no pasó la validación', 'Ejemplo: scores fuera de rango, IDs faltantes, cupo incorrecto o contactos fuera del ranking.', 'Corregir la generación de salida. No enviar un archivo que falló estos controles.'),
        ('cambio_archivo', 'El archivo cambió mientras se procesaba', 'Ejemplo: se reemplazó el CSV durante la ejecución.', 'Esperar a que termine la copia y repetir con un archivo estable.'),
        ('publicacion', 'No se pudieron completar las salidas', 'Ejemplo: falla la escritura del reporte o de un archivo.', 'Consultar el error; revisar acceso, espacio y archivos antes de reintentar.'),
        ('desconocido', 'La ejecución se interrumpió', 'Ejemplo: ocurre una excepción que no tiene una explicación específica en el catálogo.', 'Leer el detalle técnico y el log; no asumir una causa sin comprobarla.'),
    ]
    for id, titulo, ejemplo, revisar in fallos:
        regla = f'Más de {cfg.MAX_FRACCION_CLIENTES_AUSENTES:.0%} de los IDs anteriores ausentes.' if id=='incompleto' else 'Validación o error de ejecución.'
        add(id, 'Ejecución', titulo, ejemplo, impacto_fallo, rollback, revisar, regla, 'critica')
    add('ocupado', 'Ejecución', 'Ya hay otra ejecución en curso', 'Ejemplo: se abre un segundo proceso mientras el primero sigue trabajando.', 'El segundo intento no arranca. El primero puede seguir en curso; aún no se conoce su resultado.', 'El bloqueo impide que dos procesos escriban al mismo tiempo.', 'Revisar la ejecución original y esperar su resultado.', 'Bloqueo de concurrencia. Puede informarse solo en terminal si el reporte está ocupado.', 'critica')
    add('ya_procesado', 'Ejecución', 'El mes ya estaba procesado', 'Ejemplo: se vuelve a ejecutar un mes ya confirmado.', 'Se conserva la campaña existente.', 'Omite el procesamiento y avisa en terminal.', 'Abrir la salida existente; no forzar una nueva corrida sobre modelos futuros.', 'Aviso de terminal; no crea una alerta en el historial.', 'info', 'Implementado: terminal')
    for id, titulo, ejemplo in [
        ('futura_ganancia', 'Caída sostenida de ganancia', 'Ejemplo propuesto: varias campañas evaluadas rinden peor que la referencia.'),
        ('futura_campana', 'Cambio brusco de contactos recomendados', 'Ejemplo propuesto: el cupo cambia mucho frente al mes anterior.'),
        ('futura_calibracion', 'Scores que sobreestiman o subestiman bajas', 'Ejemplo propuesto: el score promedio se aleja sistemáticamente de la tasa observada.'),
    ]:
        add(id, 'Propuestas', titulo, ejemplo, 'Ayudaría a detectar problemas de negocio o de calidad.', 'Todavía no genera alertas automáticas.', 'Definir umbral, ventana y evidencia en 2019 antes de activarla.', 'Pendiente de implementación y validación.', alcance='Propuesta: no activa')
    return catalogo


TIPOS_CALIDAD = {
    'columna faltante': 'columna', 'mes roto (todo nulo)': 'nulos',
    'salto de nulos vs mes anterior': 'salto_nulos', 'mes roto (todo ceros)': 'ceros',
    'variable constante': 'constante', 'nulos en aumento': 'aumento_nulos',
    'ceros en aumento': 'aumento_ceros', 'clientes duplicados': 'duplicados',
    'cambio de padron': 'padron', 'columnas nuevas': 'nuevas',
    'importancia afectada': 'importancia',
}


def _tipo_fallo(detalle):
    t = detalle.lower()
    # Orden deliberado: los errores de salida no se atribuyen al archivo de entrada.
    reglas = [
        ('ocupado', ['otra ejecución']), ('cambio_archivo', ['cambió durante']),
        ('salida', ['salida sin columnas', 'la salida debe', 'scores inválidos', 'enviar debe', 'contactos no coinciden']),
        ('duplicados', ['duplicados']), ('incompleto', ['posiblemente incompleta']),
        ('ids', ['los ids deben', "obligatoria 'numero_de_cliente'"]),
        ('target', ['sin clase_ternaria']), ('mes', ['otro mes', 'foto_mes debe', 'mes inválido']),
        ('orden', ['se esperaba', 'no se reprocesan']), ('vacio', ['no tiene filas', 'foto vacía']),
        ('futuro', ['leak', 'meses futuros', 'corte inicial', 'corte de 2019', 'causalidad']),
        ('archivo', ['filenotfounderror', 'falta la foto']),
        ('estado', ['inicializar', 'estado anterior', 'sin señal de nivel']),
        ('publicacion', ['permissionerror', 'oserror', 'no se generaron todos los reportes']),
    ]
    return next((id for id, textos in reglas if any(x in t for x in textos)), 'desconocido')


def preparar_alertas(historial, eventos, demo=False):
    """Normaliza solamente eventos registrados; los ejemplos nunca se mezclan."""
    cat = {c['id']: c for c in catalogo_alertas()}
    salida = []
    confirmados = {str(h['mes']): h for h in historial}

    def nuevo(id, mes, detalle, **extra):
        a = {**cat[id], 'mes': mes, 'evidencia': detalle, 'ejemplo': False, **extra}
        salida.append(a)
        return a

    def decision(h):
        return {'recalibrar': 'M3 se actualizó con los meses habilitados por la política.',
                'score': 'Se mantuvo el M3 vigente según la política de actualización.',
                'respaldo': 'Se intentó actualizar M3 y se terminó usando el último M3 válido.'}.get(h.get('decision'), 'Consultar la decisión registrada en el detalle técnico.')

    for h in historial:
        mes = h['mes']
        # Agrupar variables con el mismo problema evita decenas de filas repetidas.
        grupos = {}
        for a in h.get('calidad', {}).get('alertas', []):
            id = TIPOS_CALIDAD.get(a['tipo'])
            if id:
                grupos.setdefault((id, a['nivel']), []).append(a)
            else:
                nuevo('desconocido', mes, a.get('detalle', ''), titulo=a['tipo'],
                      que_paso='Se registró un aviso de calidad no clasificado.',
                      impacto='El mes figura confirmado en el historial.', automatico=a.get('accion', 'Sin acción registrada.'))
        for (id, nivel), items in grupos.items():
            variables = [a['variable'] for a in items if a.get('variable') not in ('-', None)]
            evidencia = '\n'.join(f"{a.get('variable', '—')}: {a.get('detalle', '')}; {a.get('accion', '')}" for a in items)
            texto = f"Se detectó este problema en {len(variables)} variable(s): {', '.join(variables[:3])}{'…' if len(variables)>3 else ''}." if variables else 'El control de calidad registró este cambio en el mes.'
            if id == 'constante':
                texto = f"No se detectó variación entre los valores informados de {len(variables)} variables que antes variaban: {', '.join(variables)}."
            if any(a.get('importante') for a in items):
                texto += ' Afecta al menos una variable del grupo más importante del modelo.'
            nuevo(id, mes, evidencia, nivel=nivel, que_paso=texto,
                  impacto='La campaña del mes quedó generada. '+cat[id]['impacto'])
        ch = h.get('calidad', {})
        if ch.get('excluir_de_train'):
            nuevo('exclusion', mes, ', '.join(ch.get('motivos_exclusion', [])),
                  que_paso=f"Se excluyó este mes de futuros entrenamientos. Variables rotas registradas: {ch.get('n_rotas', 'sin registro')}.",
                  impacto='La campaña del mes quedó generada, pero el mes no se usará para entrenar M3 ni los auxiliares.')
        for texto in h.get('recuperaciones', []):
            if texto.startswith('M4:'):
                tiempo = 'TimeoutError' in texto and ('presupuesto agotado' in texto.lower() or 'presupuesto de entrenamiento agotado' in texto.lower())
                usa_respaldo = h.get('m4_train_hasta') is not None
                accion = 'Usó el último M4 válido y sus variables originales de entrada.' if usa_respaldo else 'Generó la campaña con M3 solo porque no había un M4 válido.'
                nuevo('m4_' + ('tiempo' if tiempo else 'error'), mes, texto,
                      que_paso='No se pudo completar la actualización de M4.',
                      impacto='La campaña de este mes sí quedó generada.',
                      automatico=accion + (f" Corte de entrenamiento: {h['m4_train_hasta']}." if usa_respaldo else ''))
                continue
            id = 'auxiliares' if texto.startswith('Nivel 1:') else 'm3' if texto.startswith('M3:') else None
            if id is None:
                nuevo('desconocido', mes, texto, titulo='Recuperación registrada', que_paso='Se registró una recuperación no clasificada.', impacto='El mes figura confirmado en el historial.', automatico='Consultar el registro técnico para conocer la acción exacta.')
                continue
            # TimeoutError por sí solo no prueba que sea el presupuesto del pipeline.
            tiempo = 'TimeoutError' in texto and ('presupuesto agotado' in texto.lower() or 'presupuesto de entrenamiento agotado' in texto.lower())
            nombre = 'M3, el modelo que calcula el score final' if id=='m3' else 'los dos modelos auxiliares que generan señales de riesgo'
            corte = h.get('train_hasta' if id=='m3' else 'nivel1_train_hasta')
            que = (f'Se agotó el tiempo reservado para actualizar {nombre}.' if tiempo else f'No se pudo completar la actualización de {nombre}.')
            if tiempo:
                que += ' “Tiempo reservado” es tiempo de ejecución, no dinero; no implica haber superado los 15 minutos totales.'
            simulado = demo and 'sintético' in texto.lower()
            if simulado:
                que = 'Simulación deliberada de la demo: '+que
            nuevo(id+('_tiempo' if tiempo else '_error'), mes, texto, que_paso=que,
                  impacto='La campaña de este mes sí quedó generada con '+('el último M3 válido.' if id=='m3' else 'el último par válido de auxiliares.'),
                  automatico=cat[id+('_tiempo' if tiempo else '_error')]['automatico']+(f' Corte de entrenamiento utilizado: {corte}.' if corte else ''),
                  simulado=simulado)
        for texto in h.get('alarma', {}).get('motivos', []):
            id = 'psi_score' if texto.startswith('PSI score') else 'psi_ponderado' if texto.startswith('PSI ponderado') else 'psi_top' if 'vars top-' in texto else None
            # Calidad importante y exclusión ya se explican arriba sin duplicarlas.
            if id:
                nuevo(id, mes, texto+'\n'+h.get('motivo_decision', ''), que_paso=texto,
                      automatico=decision(h), impacto='La campaña quedó generada. '+cat[id]['impacto'])
        motivo = h.get('motivo_decision', '')
        if motivo.startswith('El AUC realizado') and h.get('decision')=='recalibrar':
            nuevo('auc', mes, motivo, que_paso='La política auto decidió actualizar M3 por la caída de AUC del último mes evaluable.', automatico=decision(h))
    for e in eventos:
        mes, detalle = e.get('mes'), e.get('detalle', '')
        id = _tipo_fallo(detalle)
        resuelto = str(mes) in confirmados
        texto = {'desconocido': 'La ejecución terminó con un error. El registro disponible no permite precisar la causa.',
                 'ocupado': 'Se intentó iniciar otro proceso mientras ya había una ejecución en curso.'}.get(id, cat[id]['titulo']+'.')
        nuevo(id, mes, detalle, que_paso=texto, fecha=e.get('fecha'), resuelto=resuelto,
              impacto='Ese intento falló, pero una ejecución posterior del mismo mes sí quedó confirmada.' if resuelto else cat[id]['impacto'],
              revisar='El mes ya figura confirmado; conservar el error como antecedente.' if resuelto else cat[id]['revisar'])
    return sorted(salida, key=lambda a: str(a.get('mes', '')), reverse=True)
