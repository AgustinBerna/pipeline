"""
================================================================================
CONFIGURACION CENTRAL DEL PIPELINE PRODUCTIVO (pipeline_prod)
================================================================================
TODA la configuracion vive aca. Si necesitas cambiar hiperparametros, politica
de recalibracion, corte, semillas o que modelo es el oficial, SOLO tocas este
archivo.

Hiperparametros cargados con los ganadores de la BO de 100 trials (validacion
estricta 201908 y 201910, cero leak de 2020).
================================================================================
"""
from pathlib import Path
import os

# ------------------------------------------------------------------------------
# 1. RUTAS DEL PIPELINE
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"        # Aca se copian los <yyyymm>.csv mensuales (sin clase)
OUTPUT_DIR = BASE_DIR / "output"      # Aca salen churn_<yyyymm>.csv y los reportes
ESTADO_DIR = BASE_DIR / "estado"      # Memoria persistente: historia cruda, nivel1, modelos, log

# ------------------------------------------------------------------------------
# 2. REGLAS TEMPORALES Y DE NEGOCIO (CONSIGNA)
# ------------------------------------------------------------------------------
ID_COL = "numero_de_cliente"
MES_COL = "foto_mes"
CLASE_COL = "clase_ternaria"

TRAIN_INICIAL_DESDE = 201901          # Inicio de datos de entrenamiento
TRAIN_INICIAL_HASTA = 201912          # Fin de archivos de 2019 (201912 NO tiene target -> ultimo BAJA+2: 201910)
GAP_CLASE = 2                         # La clase BAJA+2 de T recien se conoce cuando llega T+2

GANANCIA_ACIERTO = 1_072_500
COSTO_ESTIMULO = 27_500
PROB_EQUILIBRIO = COSTO_ESTIMULO / (GANANCIA_ACIERTO + COSTO_ESTIMULO)  # ~0.025

LIMITE_TIEMPO_SEG = 15 * 60           # Limite maximo consigna: 15 minutos por mes

# ------------------------------------------------------------------------------
# 3. RECURSOS, PARALELISMO (3 MODELOS EN PARALELO) Y SUBMUESTREO
# ------------------------------------------------------------------------------
NUM_HILOS = int(os.environ.get("PROD_HILOS", os.cpu_count() or 4))

# Los 3 modelos (stack_v2, stack_corto, fe_recal) entrenan EN PARALELO compartiendo
# matrices en memoria (LightGBM libera el GIL en C++). En 12 vCPU: 3 x 4 hilos = 12 vCPU
# -> los 3 juntos tardan ~6-8 minutos en total cuando recalibra, y ~25 seg cuando solo scorea.
EJECUTAR_MODELOS_EN_PARALELO = True
MAX_WORKERS_PARALELO = 3

FRAC_CONTINUA_M3 = 0.25               # Negativos por semilla en el modelo final M3.
FRAC_CONTINUA_TRAIN = 0.15            # Negativos en train largo (12m); BAJA+1 y BAJA+2 siempre 100%
FRAC_CONTINUA_CORTO = 0.30            # Negativos en train corto (5m)

SEMILLAS_OFICIAL = [101, 202, 303, 404, 505]
SEMILLAS_ALT = [101, 202, 303]
SEMILLAS_NIVEL1 = [101, 202]

# ------------------------------------------------------------------------------
# 4. POLITICA DE RECALIBRACION AUTOMATICA (DECIDE SI RECALIBRAR O SOLO SCOREAR)
# ------------------------------------------------------------------------------
# Opciones:
#   "auto"    -> decide mes a mes segun drift, caida de AUC en T-2, antiguedad del modelo
#                y calidad de datos (si no hace falta recalibrar, solo scorea en ~25 seg)
#   "siempre" -> recalibra todos los meses (siempre excluyendo meses rotos)
#   "nunca"   -> usa siempre los modelos iniciales de 2019 (congelados)
POLITICA_RECALIBRACION = "siempre"

# Umbrales de la politica "auto":
MAX_MESES_SIN_RECALIBRAR = 2          # Si pasaron >= 2 meses con datos sanos nuevos sin recalibrar -> recalibra
CAIDA_AUC_RECALIBRAR = 0.012          # Si el AUC del ultimo mes cerrado (T-2) cayo > 0.012 vs 2019 -> recalibra

# ------------------------------------------------------------------------------
# 5. CALIDAD DE DATOS Y EXCLUSION AUTOMATICA DE MESES ROTOS
# ------------------------------------------------------------------------------
Q_UMBRAL_ROTA = 0.99                  # >= 99% nulos o ceros (si en ref < 50%) -> variable rota -> NaN
Q_SALTO_NULOS_PREV = 0.50             # Salto > 50 pp de nulos vs mes anterior -> variable rota
Q_DELTA_NULOS = 0.30
Q_DELTA_CEROS = 0.30
Q_DELTA_FILAS = 0.30

# Si un mes tiene mas de MAX_ROTAS_PARA_TRAIN variables rotas (ej. 202006 con 47),
# se pasa a NaN para scorear ese mes pero se EXCLUYE de todos los futuros entrenamientos.
MAX_ROTAS_PARA_TRAIN = 15
MESES_EXCLUIDOS_MANUAL = []

# ------------------------------------------------------------------------------
# 6. MONITOREO DE DRIFT (PSI) Y ALARMAS
# ------------------------------------------------------------------------------
TOP_VARS_IMPORTANTES = 15
ALARMA_PSI_SCORE = 0.25
ALARMA_PSI_PONDERADO = 0.10
ALARMA_TOP_MOVIDAS = 3

VARS_TENDENCIA_CALENDARIO = ("cliente_antiguedad", "cliente_edad")
SUFIJOS_FECHAS_TARJETA = ("fultimo_cierre", "finiciomora", "fvencimiento", "fechaalta")

# ------------------------------------------------------------------------------
# 7. FEATURE ENGINEERING CURADO (4 MESES)
# ------------------------------------------------------------------------------
TOP_VARS_CURADAS_4M = [
    "mcaja_ahorro", "mcuentas_saldo", "ctrx_quarter", "mcuenta_corriente",
    "mpayroll", "mtarjeta_visa_consumo", "ctarjeta_visa_transacciones",
    "mprestamos_personales", "mrentabilidad", "mactivos_margen", "mpasivos_margen",
    "mtransferencias_recibidas", "mtransferencias_emitidas", "cproductos",
    "mcomisiones", "mcomisiones_otras", "mautoservicio", "ctarjeta_debito_transacciones",
    "mcaja_ahorro_dolares", "mtarjeta_master_consumo", "ctarjeta_master_transacciones",
    "mttarjeta_visa_debitos_automaticos", "mcuenta_debitos_automaticos",
    "cmobile_app_trx", "chomebanking_transacciones",
]

# ------------------------------------------------------------------------------
# 8. MODELOS, HIPERPARAMETROS GANADORES (BO 100 TRIALS) Y ENSEMBLE
# ------------------------------------------------------------------------------
# Que modelo entrega `probabilidad` y `enviar` en output/churn_<yyyymm>.csv:
# Modelo productivo único.
MODELO_OFICIAL = "stack_v2"

PESOS_ENSEMBLE = {
    "stack_v2": 0.55,       # Modelo 1: ventana 12m + stacking temporal v2 + FE 4m
    "fe_recal": 0.25,       # Modelo 2: ventana 12m sin stacking (diversidad pura con FE 4m + dominio)
    "stack_corto": 0.20,    # Modelo 3: ventana corta 5m (agil ante shocks / pandemia)
}

VENTANA_LARGA = 12
VENTANA_CORTA = 5
VENTANA_NIVEL1_6M = 6
VENTANA_NIVEL1_3M = 3

# --- Nivel 1 (modelo estatico OOT para generar rank, zlogit, short y shock) ---
PARAMS_NIVEL1 = dict(
    objective="binary",
    learning_rate=0.04,
    num_leaves=31,
    min_data_in_leaf=150,
    feature_fraction=0.50,
    bagging_fraction=0.80,
    bagging_freq=1,
    lambda_l2=8.0,
    verbosity=-1,
)
RONDAS_NIVEL1 = 220

# --- Modelo 1: M3_stack_v2 (ganador BO 100 trials: AUC BO 0.9206, Pandemia 397.8M) ---
CFG_STACK_V2 = dict(
    params=dict(
        objective="binary",
        learning_rate=0.015525149605169899,
        num_leaves=29,
        max_depth=8,
        min_data_in_leaf=84,
        min_gain_to_split=0.7448431478273568,
        feature_fraction=0.8283238549783178,
        bagging_fraction=0.8356255728184679,
        bagging_freq=1,
        lambda_l1=0.10261770451513312,
        lambda_l2=50.576156078472515,
        verbosity=-1,
    ),
    rondas=475,
    decay=0.9719384711523942,
    peso_b2=1.395211705451931,
)

# --- Modelo 2: M2_fe_b12 sin stacking (ganador BO 100 trials: AUC BO 0.9208) ---
CFG_FE_RECAL = dict(
    params=dict(
        objective="binary",
        learning_rate=0.0319,
        num_leaves=33,
        max_depth=8,
        min_data_in_leaf=256,
        min_gain_to_split=0.17,
        feature_fraction=0.57,
        bagging_fraction=0.92,
        bagging_freq=1,
        lambda_l1=0.14,
        lambda_l2=79.5,
        verbosity=-1,
    ),
    rondas=449,
    decay=0.948,
    peso_b2=1.69,
)

# ------------------------------------------------------------------------------
# 9. PUNTO DE CORTE OPERATIVO (R2 CAUSAL)
# ------------------------------------------------------------------------------
FRAC_CORTE_DEFAULT = 0.032808209921294816  # Mediana de agosto y octubre de 2019 del benchmark M3.
FRAC_CORTE_MIN = 0.005                # Nunca contactar menos de 0.5%
FRAC_CORTE_MAX = 0.100                # Nunca contactar mas de 10%
VENTANA_MESES_CORTE = 6               # Mediana de los ultimos 6 meses ya cerrados (T+2)
