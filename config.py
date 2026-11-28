"""
================================================================================
CONFIGURACION CENTRAL DEL PIPELINE PRODUCTIVO (pipeline_prod)
================================================================================
TODA la configuracion vive aca. Los hiperparametros ya estan actualizados con
los ganadores de la corrida de 100 trials (`reporte_exp_v2.html`).

Ademas, si haces un ajuste rapido desde la Landing Page (panel "Ajustes"),
se guarda en `estado/overrides.json` y se aplica automaticamente sin tocar codigo.
================================================================================
"""
from pathlib import Path
import json
import os

# ------------------------------------------------------------------------------
# 1. RUTAS DEL PIPELINE
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"        # Aca se copian/suben los <yyyymm>.csv (sin clase)
OUTPUT_DIR = BASE_DIR / "output"      # Aca salen churn_<yyyymm>.csv y reportes
ESTADO_DIR = BASE_DIR / "estado"      # Memoria persistente: historia, nivel1, bundle, logs
WEB_DIR = BASE_DIR / "web"            # Landing page (servida por api.py y lista para Vercel)

# ------------------------------------------------------------------------------
# 2. REGLAS TEMPORALES Y DE NEGOCIO (CONSIGNA)
# ------------------------------------------------------------------------------
ID_COL = "numero_de_cliente"
MES_COL = "foto_mes"
CLASE_COL = "clase_ternaria"

TRAIN_INICIAL_DESDE = 201901          # Inicio de historia de entrenamiento
TRAIN_INICIAL_HASTA = 201912          # Fin de archivos de 2019 (201912 NO tiene target -> train <= 201910)
GAP_CLASE = 2                         # La clase BAJA+2 de T recien se conoce cuando llega T+2

GANANCIA_ACIERTO = 1_072_500
COSTO_ESTIMULO = 27_500
PROB_EQUILIBRIO = COSTO_ESTIMULO / (GANANCIA_ACIERTO + COSTO_ESTIMULO)  # ~0.025

LIMITE_TIEMPO_SEG = 15 * 60           # Limite consigna: 15 minutos por mes

# ------------------------------------------------------------------------------
# 3. RECURSOS, PARALELISMO (3 MODELOS EN PARALELO) Y SUBMUESTREO
# ------------------------------------------------------------------------------
NUM_HILOS = int(os.environ.get("PROD_HILOS", os.cpu_count() or 4))

# Los 3 modelos (stack_v2, stack_corto, fe_recal) entrenan EN PARALELO compartiendo
# matrices en memoria (LightGBM libera el GIL en C++). En 12 vCPU: 3 x 4 hilos = 12 vCPU
# -> los 3 juntos tardan ~6-8 minutos en total (menos de la mitad del limite de 15 min).
EJECUTAR_MODELOS_EN_PARALELO = True
MAX_WORKERS_PARALELO = 3

FRAC_CONTINUA_TRAIN = 0.15            # Negativos en train largo (12m)
FRAC_CONTINUA_CORTO = 0.30            # Negativos en train corto (5m)

# 3 semillas por modelo en paralelo -> excelente estabilidad (seed_std ~0.0003) y < 8 min/mes
SEMILLAS_OFICIAL = [101, 202, 303]
SEMILLAS_ALT = [101, 202, 303]
SEMILLAS_NIVEL1 = [101, 202]

# ------------------------------------------------------------------------------
# 4. CALIDAD DE DATOS Y EXCLUSION AUTOMATICA DE MESES ROTOS
# ------------------------------------------------------------------------------
Q_UMBRAL_ROTA = 0.99                  # >= 99% nulos o ceros -> variable rota -> NaN
Q_SALTO_NULOS_PREV = 0.50             # Salto > 50 pp de nulos vs mes anterior -> rota
Q_DELTA_NULOS = 0.30
Q_DELTA_CEROS = 0.30
Q_DELTA_FILAS = 0.30

# Excluye automaticamente meses severamente rotos (ej. 202006 con 47 rotas) del train
MAX_ROTAS_PARA_TRAIN = 15
MESES_EXCLUIDOS_MANUAL = []

# ------------------------------------------------------------------------------
# 5. MONITOREO DE DRIFT (PSI) Y ALARMAS
# ------------------------------------------------------------------------------
TOP_VARS_IMPORTANTES = 15
ALARMA_PSI_SCORE = 0.25
ALARMA_PSI_PONDERADO = 0.10
ALARMA_TOP_MOVIDAS = 3

VARS_TENDENCIA_CALENDARIO = ("cliente_antiguedad", "cliente_edad")
SUFIJOS_FECHAS_TARJETA = ("fultimo_cierre", "finiciomora", "fvencimiento", "fechaalta")

# ------------------------------------------------------------------------------
# 6. FEATURE ENGINEERING CURADO (4 MESES)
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
# 7. MODELOS, HIPERPARAMETROS GANADORES (BO 100 TRIALS) Y ENSEMBLE
# ------------------------------------------------------------------------------
# Opciones: "ensemble" | "stack_v2" | "stack_corto" | "fe_recal" | "congelado_2019"
# Nota: con "ensemble" usas el ganador absoluto de exp_v2 (1.530M / 402.8M en pandemia);
# si preferis un solo modelo simple, cambialo a "stack_v2" (1.509M / 397.8M en pandemia).
MODELO_OFICIAL = "ensemble"

PESOS_ENSEMBLE = {
    "stack_v2": 0.55,       # Modelo 1: M3_stack_v2 (ventana 12m + stacking temporal v2 + FE 4m)
    "fe_recal": 0.25,       # Modelo 2: M2_fe_b12 (sin stacking, diversidad pura con FE 4m + dominio)
    "stack_corto": 0.20,    # Modelo 3: M4_stack_corto (ventana corta 5m, agil ante shocks/202006)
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
        learning_rate=0.0155,
        num_leaves=29,
        max_depth=8,
        min_data_in_leaf=84,
        min_gain_to_split=0.74,
        feature_fraction=0.83,
        bagging_fraction=0.84,
        bagging_freq=1,
        lambda_l1=0.10,
        lambda_l2=50.6,
        verbosity=-1,
    ),
    rondas=475,
    decay=0.972,
    peso_b2=1.40,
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
# 8. PUNTO DE CORTE Y OVERRIDES EN VIVO (DESDE LANDING PAGE)
# ------------------------------------------------------------------------------
FRAC_CORTE_DEFAULT = 0.0328           # Fraccion optima 2019 de M3_stack_v2 (BO 100 trials)
FRAC_CORTE_MIN = 0.005
FRAC_CORTE_MAX = 0.100
VENTANA_MESES_CORTE = 6

# Clave opcional para proteger la API en GCP (export PROD_API_TOKEN=mi_clave)
API_TOKEN = os.environ.get("PROD_API_TOKEN", "")


def ruta_overrides() -> Path:
    return ESTADO_DIR / "overrides.json"


def leer_overrides() -> dict:
    p = ruta_overrides()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def aplicar_overrides():
    """Aplica ajustes guardados desde la Landing Page sobre la configuracion en memoria."""
    global MODELO_OFICIAL, PESOS_ENSEMBLE, SEMILLAS_OFICIAL, SEMILLAS_ALT
    global MAX_ROTAS_PARA_TRAIN, MESES_EXCLUIDOS_MANUAL, FRAC_CORTE_DEFAULT, EJECUTAR_MODELOS_EN_PARALELO
    ov = leer_overrides()
    if not ov:
        return
    if "MODELO_OFICIAL" in ov:
        MODELO_OFICIAL = str(ov["MODELO_OFICIAL"])
    if "PESOS_ENSEMBLE" in ov and isinstance(ov["PESOS_ENSEMBLE"], dict):
        PESOS_ENSEMBLE = {str(k): float(v) for k, v in ov["PESOS_ENSEMBLE"].items()}
    if "N_SEMILLAS" in ov:
        n = max(1, min(10, int(ov["N_SEMILLAS"])))
        base_seeds = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
        SEMILLAS_OFICIAL = base_seeds[:n]
        SEMILLAS_ALT = base_seeds[:n]
    if "MAX_ROTAS_PARA_TRAIN" in ov:
        MAX_ROTAS_PARA_TRAIN = int(ov["MAX_ROTAS_PARA_TRAIN"])
    if "MESES_EXCLUIDOS_MANUAL" in ov and isinstance(ov["MESES_EXCLUIDOS_MANUAL"], list):
        MESES_EXCLUIDOS_MANUAL = [int(x) for x in ov["MESES_EXCLUIDOS_MANUAL"]]
    if "FRAC_CORTE_DEFAULT" in ov:
        FRAC_CORTE_DEFAULT = float(ov["FRAC_CORTE_DEFAULT"])
    if "EJECUTAR_MODELOS_EN_PARALELO" in ov:
        EJECUTAR_MODELOS_EN_PARALELO = bool(ov["EJECUTAR_MODELOS_EN_PARALELO"])


def guardar_overrides(cambios: dict) -> dict:
    """Guarda ajustes rapidos en estado/overrides.json y los aplica de inmediato."""
    actual = leer_overrides()
    actual.update(cambios)
    p = ruta_overrides()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(actual, ensure_ascii=False, indent=2), encoding="utf-8")
    aplicar_overrides()
    return obtener_config_editable()


def obtener_config_editable() -> dict:
    aplicar_overrides()
    return dict(
        MODELO_OFICIAL=MODELO_OFICIAL,
        PESOS_ENSEMBLE=PESOS_ENSEMBLE,
        N_SEMILLAS=len(SEMILLAS_OFICIAL),
        MAX_ROTAS_PARA_TRAIN=MAX_ROTAS_PARA_TRAIN,
        MESES_EXCLUIDOS_MANUAL=MESES_EXCLUIDOS_MANUAL,
        FRAC_CORTE_DEFAULT=FRAC_CORTE_DEFAULT,
        EJECUTAR_MODELOS_EN_PARALELO=EJECUTAR_MODELOS_EN_PARALELO,
        NUM_HILOS=NUM_HILOS,
        LIMITE_TIEMPO_SEG=LIMITE_TIEMPO_SEG,
    )
