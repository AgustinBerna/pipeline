# Pipeline Productivo de Churn (Competencia 2) + Landing Page en Vivo

Pipeline modular listo para clase (`< 15 min/mes`), con **3 modelos reentrenándose y scoreando EN PARALELO**, **cierre automático de `T-2`**, **exclusión automática de meses rotos (`202006`)**, y **Landing Page tipo Vercel** conectada a GCP con consola de logs/errores en tiempo real y ajustes rápidos sin tocar SSH.

## Los 3 modelos que corren en paralelo (hiperparámetros de BO 100 trials)
1. **`stack_v2` (`M3_stack_v2`)**: ventana 12m + FE curado 4m + dominio bancario + stacking temporal v2 (`peso_b2=1.40, max_depth=8, L2=50.6`).
2. **`stack_corto` (`M4_stack_corto`)**: ventana corta 5m + submuestreo suave (`0.30`) para shocks/pandemia.
3. **`fe_recal` (`M2_fe_b12`)**: ventana 12m sin stacking (diversidad pura con FE curado 4m + dominio, `peso_b2=1.69, L2=79.5`).
- Además puntúa `congelado_2019` (~3 seg) como referencia y arma **`ensemble`** (`55% stack_v2 + 25% fe_recal + 20% stack_corto`).
- En 12 vCPU: los 3 modelos entrenan en paralelo (`3 × 4 hilos = 12 vCPU`) compartiendo memoria → **~6–8 minutos totales por mes**.

## Estructura de carpetas

```text
pipeline_prod/
├── main.py                # CLI del pipeline (entrenar_base | procesar | procesar_pendientes | cerrar)
├── api.py                 # Servidor FastAPI en GCP (logs y errores en vivo, upload CSV, ajustes, descargas)
├── config.py              # TODA la configuración + soporte de ajustes en vivo (estado/overrides.json)
├── start_server_gcp.sh    # Levanta FastAPI + túnel HTTPS (trycloudflare.com) en 1 comando
├── web/
│   ├── index.html         # Landing Page moderna (se abre directo desde GCP o se sube a Vercel)
│   └── vercel.json        # Configuración lista para desplegar `web/` en Vercel
├── src/
│   ├── datos.py           # Lectura segura CSV/Parquet, historia mensual y clase_ternaria causal
│   ├── calidad.py         # Chequeos (rotas, faltantes, nuevas, duplicados) + exclusión automática meses rotos
│   ├── features.py        # FE causal (base + 3m + percentiles + dominio + curadas 4m) + alineado seguro
│   ├── stacking.py        # Nivel 1 OOT dual (6m + 3m + shock) + trayectorias 4m
│   ├── modelos.py         # Semilleríos LightGBM, ensemble por ranking y persistencia
│   ├── monitoreo.py       # PSI, PSI ponderado, alarmas, corte R2 y métricas reales T+2
│   └── reporte.py         # Genera output/reporte_acumulado.csv + output/reporte_produccion.html
├── input/                 # Acá entran los <yyyymm>.csv mensuales (sin clase)
├── output/                # Acá salen churn_<yyyymm>.csv y los reportes
└── estado/                # Memoria persistente (historia, nivel1, bundle, overrides, procesados)
```

## Paso a paso en GCP + Vercel

### 1. Instalar e inicializar con 2019 (una sola vez, en GCP)
```bash
mkdir -p ~/churn_work/pipeline_prod && cd ~/churn_work/pipeline_prod
unzip -o ~/buckets/b1/exp/pipeline_prod.zip
sed -i 's/\r$//' start_server_gcp.sh && chmod +x start_server_gcp.sh

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Entrenamiento base SOLO con 201901-201912 (target estricto <= 201910)
python3 main.py entrenar_base --dataset ~/churn_work/competencia_02_pq
```

### 2. Probar la secuencia `202001` → `202006` (antes de la clase)
Exportá los 6 archivos `202001.csv..202006.csv` sin clase a `input/` (o subilos desde la landing) y corré:
```bash
python3 main.py procesar_pendientes
```

### 3. Levantar el backend en GCP con túnel HTTPS (en `tmux`)
```bash
tmux new -s prod_web
cd ~/churn_work/pipeline_prod
PROD_API_TOKEN=clave_grupo ./start_server_gcp.sh
```
Copiá la URL `https://xxxx.trycloudflare.com` que imprime en pantalla.

### 4. Conectar la Landing Page (2 opciones)
- **Opción A — En Vercel:** subí la carpeta `pipeline_prod/web/` a Vercel (arrastrándola o con `npx vercel` desde `web/`). Abrí tu URL de Vercel, pegá arriba la URL `https://xxxx.trycloudflare.com` y tu `Token`, y hacé clic en **Conectar**.
- **Opción B — Directo desde GCP (cero pasos extra):** abrí directamente `https://xxxx.trycloudflare.com` en tu navegador — sirve exactamente la misma Landing Page.

---

## Guía rápida para la clase: "¿Qué toco si pasa X?"

| Situación en clase | Qué hacer |
| :--- | :--- |
| **El CSV trae columnas faltantes o nuevas** | **Automático:** crea las faltantes en `NaN`, ignora las nuevas y lo muestra en la consola y en alertas. |
| **Falla algo y quiero ver el error exacto** | La consola en vivo de la Landing Page muestra el log línea por línea + tarjeta roja con el traceback completo. |
| **Quiero cambiar el modelo oficial (ej. solo `stack_v2`) o bajar semillas** | Pestaña **3 · Ajustes Rápidos en GCP** → cambiar y apretar **Guardar ajustes en GCP** (sin entrar a SSH). |
| **Excluir manualmente un mes roto** | Pestaña **3 · Ajustes Rápidos** → campo *Meses excluidos manualmente* (ej. `202006`). |
| **El CSV trae separador `;` en vez de `,`** | Cambiar `sep=","` en `src/datos.py` → `leer_csv_mes()`. |
| **Se cayó el Wi-Fi / navegador durante la corrida** | El proceso sigue corriendo en GCP; al recargar la página se vuelve a enganchar al job en vivo (o corrés `python3 main.py procesar 202007` en la terminal). |
