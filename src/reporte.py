"""
================================================================================
MODULO: reporte.py — Reporte acumulativo (CSV para Excel + HTML en 3 pestanas)
================================================================================
Que hace:
  Cada vez que se procesa un mes (o se cierra T-2), regenera DOS archivos en
  `output/`:
    1) `reporte_acumulado.csv`: 1 fila por mes con todas las metricas operativas,
       calidad, drift y comparacion de modelos (listo para abrir en Excel).
    2) `reporte_produccion.html`: reporte interactivo conciso en 3 pestanas,
       100% autocontenido (se abre en cualquier navegador sin servidor):
         - Pestana 1: Operacion del ultimo mes (KPIs, calidad, solapamiento, top PSI)
         - Pestana 2: Evolucion acumulada mes a mes (ganancia real, AUC, tabla)
         - Pestana 3: Comparacion entre modelos y curvas de ganancia del ultimo mes cerrado
================================================================================
"""
import datetime
import json
from pathlib import Path
import pandas as pd
import config as cfg
from src.monitoreo import FR_GRID


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reporte de Producción · Pipeline de Churn</title>
<style>
:root{--bg:#f4f6fa;--card:#fff;--ink:#152033;--mu:#5c6678;--bd:#e2e7f0;--ac:#e8590c;--ok:#12a150;--wa:#d97706;--er:#d6336c;--bl:#2563eb;--r:12px}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Inter",system-ui,"Segoe UI",sans-serif}
header{background:linear-gradient(135deg,#0c1733,#1b386b);color:#fff;padding:22px 26px}
header h1{margin:0;font-size:23px}header p{margin:5px 0 0;color:#cad6ee;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin-top:14px}
.kpi{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.16);border-radius:10px;padding:10px 12px}
.kpi b{display:block;font-size:20px}.kpi span{font-size:11.5px;color:#c0d0ee}
.tabs{display:flex;gap:4px;background:#fff;border-bottom:1px solid var(--bd);padding:0 24px;position:sticky;top:0;z-index:10;overflow-x:auto}
.tab{padding:12px 15px;cursor:pointer;font-weight:650;color:var(--mu);border-bottom:3px solid transparent;font-size:13.5px;white-space:nowrap}
.tab.on{color:var(--ink);border-color:var(--ac)}
main{max-width:1200px;margin:0 auto;padding:18px 20px 60px}
.pane{display:none}.pane.on{display:block}
.card{background:var(--card);border:1px solid var(--bd);border-radius:var(--r);padding:16px 18px;margin-bottom:15px}
.card h2{margin:0 0 10px;font-size:16px}.card h3{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--mu)}
.g2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:14px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 9px;border-bottom:1px solid var(--bd);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--mu);font-size:12px}
.scroll{overflow-x:auto}.note{color:var(--mu);font-size:12.5px}
.tag{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11.5px;font-weight:700}
.t-ok{background:#e6f6ec;color:#0b7a3b}.t-wa{background:#fff3d6;color:#9a5a00}.t-er{background:#fde4ee;color:#b0245a}.t-in{background:#e7eefc;color:#1d4ed8}
.leg{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mu);margin-top:6px}.leg i{display:inline-block;width:11px;height:4px;border-radius:2px;margin-right:5px;vertical-align:middle}
svg{width:100%;height:auto;display:block}
</style></head><body>
<header><div style="max-width:1200px;margin:0 auto">
<h1>Reporte de Seguimiento en Producción · Churn Bancario</h1>
<p id="sub"></p><div class="kpis" id="kpis"></div></div></header>
<div class="tabs">
  <div class="tab on" data-t="p1">1 · Último Mes Procesado</div>
  <div class="tab" data-t="p2">2 · Evolución Acumulada</div>
  <div class="tab" data-t="p3">3 · Modelos y Curva de Ganancia</div>
</div>
<main>
<div id="p1" class="pane on">
  <div class="g2">
    <div class="card"><h3>Estado de Calidad y Alarmas</h3><div id="ult_cal"></div></div>
    <div class="card"><h3>Solapamiento de Envíos entre Modelos (Top-k)</h3><div id="ult_sol"></div></div>
  </div>
  <div class="card"><h3>Variables con Mayor Drift (PSI) en el Último Mes</h3><div class="scroll" id="ult_psi"></div></div>
</div>
<div id="p2" class="pane">
  <div class="g2">
    <div class="card"><h3>Ganancia Realizada por Mes (M$ · cuando llega T+2)</h3><div id="c_gan"></div><div class="leg" id="l_gan"></div></div>
    <div class="card"><h3>PSI Ponderado y PSI del Score (sin clase)</h3><div id="c_psi"></div><div class="leg" id="l_psi"></div></div>
  </div>
  <div class="card"><h2>Tabla Acumulada Mes a Mes</h2><div class="scroll" id="t_hist"></div></div>
</div>
<div id="p3" class="pane">
  <div class="card"><h2>Comparación Acumulada de Modelos (meses con clase conocida T+2)</h2><div class="scroll" id="t_mods"></div></div>
  <div class="card"><h3>Curva de Ganancia Acumulada · Último Mes Cerrado (<span id="lbl_cerr">–</span>)</h3><div id="c_curva"></div><div class="leg" id="l_curva"></div></div>
</div>
</main>
<script>
/*__DATA__*/
const $=id=>document.getElementById(id);
const COL={oficial:"#ea580c",stack_v2:"#dc2626",stack_corto:"#9333ea",fe_recal:"#2563eb",congelado_2019:"#64748b"};
document.querySelectorAll(".tab").forEach(t=>t.onclick=()=>{
  document.querySelectorAll(".tab,.pane").forEach(x=>x.classList.remove("on"));
  t.classList.add("on");$(t.dataset.t).classList.add("on");
});
const H=D.historial||[],ult=H[H.length-1];
const tagNiv=n=>n===0?'<span class="tag t-ok">OK (0)</span>':n===1?'<span class="tag t-wa">Atención (1)</span>':'<span class="tag t-er">Crítica (2)</span>';
$("sub").textContent=`Generado: ${D.generado} · Modelo oficial: ${D.modelo_oficial} · Meses procesados: ${H.length} · Excluidos de train por rotos: ${D.excluidos.length?D.excluidos.join(", "):"ninguno"}`;

if(ult){
  $("kpis").innerHTML=[
    [String(ult.mes),"Último mes procesado"],
    [ult.n_clientes.toLocaleString("es-AR"),"Clientes evaluados"],
    [`${ult.n_envios.toLocaleString("es-AR")} (${(100*ult.frac_corte).toFixed(2)}%)`,"Envíos recomendados"],
    [`${ult.tiempo_s.toFixed(1)}s`,"Tiempo total (<900s)"],
    [`${ult.calidad.n_rotas} rotas`,"Calidad de datos"],
    [ult.drift.psi_ponderado!=null?ult.drift.psi_ponderado.toFixed(3):"–","PSI ponderado"]
  ].map(k=>`<div class="kpi"><b>${k[0]}</b><span>${k[1]}</span></div>`).join("");

  const mot=(ult.alarma.motivos||[]).map(m=>`<li>${m}</li>`).join("");
  const al=(ult.calidad.alertas||[]).slice(0,8).map(a=>`<tr><td><span class="tag ${a.nivel==="critica"?"t-er":a.nivel==="atencion"?"t-wa":"t-in"}">${a.nivel}</span></td><td>${a.variable}</td><td>${a.tipo}</td><td style="white-space:normal">${a.detalle}</td></tr>`).join("");
  $("ult_cal").innerHTML=`<p><b>Alarma:</b> ${tagNiv(ult.alarma.nivel)} · <b>Train usado hasta:</b> ${ult.train_hasta} ${ult.calidad.excluir_de_train?'<span class="tag t-er">Excluido de futuros trains</span>':""}</p>${mot?`<ul>${mot}</ul>`:'<p class="note">Sin motivos de alarma.</p>'}${al?`<div class="scroll"><table><tr><th>Nivel</th><th>Variable</th><th>Tipo</th><th>Detalle</th></tr>${al}</table></div>`:""}`;

  const sol=Object.entries(ult.solape||{});
  $("ult_sol").innerHTML=sol.length?`<table><tr><th>Modelo alternativo</th><th>Coincidencia con Oficial (Top-k)</th></tr>${sol.map(([k,v])=>`<tr><td>${k}</td><td><b>${(100*v).toFixed(1)}%</b></td></tr>`).join("")}</table><p class="note" style="margin-top:8px">Archivo entregado: <code>output/churn_${ult.mes}.csv</code></p>`:'<p class="note">Sin alternativos.</p>';

  const tp=(ult.drift.top_psi||[]);
  $("ult_psi").innerHTML=tp.length?`<table><tr><th>Variable</th><th>PSI</th><th>Estado</th></tr>${tp.map(([k,v])=>`<tr><td>${k}</td><td><b>${v.toFixed(3)}</b></td><td><span class="tag ${v>0.25?"t-er":v>0.1?"t-wa":"t-ok"}">${v>0.25?"Fuerte":v>0.1?"Moderado":"Estable"}</span></td></tr>`).join("")}</table>`:'<p class="note">Sin datos de PSI.</p>';
}

function line(host,leg,xs,series,fmt){
  const W=700,H=230,L=56,R=16,T=14,B=28;
  const ys=series.flatMap(s=>s.y).filter(v=>v!=null&&!isNaN(v));
  if(!ys.length){host.innerHTML='<p class="note">Todavía no hay meses con datos suficientes para graficar.</p>';leg.innerHTML='';return;}
  let lo=Math.min(...ys),hi=Math.max(...ys);const pd=(hi-lo)*.12||1;lo-=pd;hi+=pd;
  const X=i=>L+(xs.length<2?(W-L-R)/2:i*(W-L-R)/(xs.length-1)),Y=v=>T+(hi-v)*(H-T-B)/(hi-lo);
  let s=`<svg viewBox="0 0 ${W} ${H}">`;
  for(let k=0;k<=4;k++){const v=lo+(hi-lo)*k/4,y=Y(v);s+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#e6ebf3"/><text x="${L-8}" y="${y+4}" text-anchor="end" font-size="11" fill="#5c6678">${fmt(v)}</text>`;}
  const step=Math.max(1,Math.ceil(xs.length/10));
  xs.forEach((x,i)=>{if(i%step===0||i===xs.length-1)s+=`<text x="${X(i)}" y="${H-8}" text-anchor="middle" font-size="10.5" fill="#5c6678">${x}</text>`;});
  series.forEach(se=>{let d="",op=false;se.y.forEach((v,i)=>{if(v==null||isNaN(v)){op=false;return;}d+=(op?"L":"M")+X(i).toFixed(1)+" "+Y(v).toFixed(1);op=true;});
    s+=`<path d="${d}" fill="none" stroke="${se.c}" stroke-width="${se.w||2.4}" stroke-linejoin="round"/>`;
    if(xs.length<=25)se.y.forEach((v,i)=>{if(v!=null&&!isNaN(v))s+=`<circle cx="${X(i)}" cy="${Y(v)}" r="3.2" fill="${se.c}"/>`;});});
  host.innerHTML=s+"</svg>";
  leg.innerHTML=series.map(se=>`<span><i style="background:${se.c}"></i>${se.label}</span>`).join("");
}

const ms=H.map(h=>String(h.mes));
const cerrados=H.filter(h=>h.realizado&&h.realizado.oficial);
const modNames=[...new Set(cerrados.flatMap(h=>Object.keys(h.realizado)))];

line($("c_gan"),$("l_gan"),cerrados.map(h=>String(h.mes)),modNames.map(m=>({label:m,c:COL[m]||"#555",w:m==="oficial"?3:2,y:cerrados.map(h=>h.realizado[m]?h.realizado[m].gan_entregada_M:null)})),v=>v.toFixed(0)+"M");
line($("c_psi"),$("l_psi"),ms,[{label:"PSI ponderado",c:"#ea580c",y:H.map(h=>h.drift.psi_ponderado)},{label:"PSI score",c:"#2563eb",y:H.map(h=>h.drift.psi_score)}],v=>v.toFixed(2));

$("t_hist").innerHTML=`<table><tr><th>Mes</th><th>Clientes</th><th>Envíos (%)</th><th>Rotas</th><th>PSI pond</th><th>PSI score</th><th>Alarma</th><th>Tiempo</th><th>AUC Oficial</th><th>Gan. Entregada</th><th>Gan. Óptima</th></tr>`+
  H.map(h=>{const r=h.realizado&&h.realizado.oficial;return `<tr><td><b>${h.mes}</b></td><td>${h.n_clientes.toLocaleString("es-AR")}</td><td>${h.n_envios.toLocaleString("es-AR")} (${(100*h.frac_corte).toFixed(2)}%)</td><td>${h.calidad.n_rotas}</td><td>${h.drift.psi_ponderado!=null?h.drift.psi_ponderado.toFixed(3):"–"}</td><td>${h.drift.psi_score!=null?h.drift.psi_score.toFixed(3):"–"}</td><td>${tagNiv(h.alarma.nivel)}</td><td>${h.tiempo_s.toFixed(1)}s <span class="tag ${h.dentro_del_limite?"t-ok":"t-er"}">${h.dentro_del_limite?"ok":"excede"}</span></td><td>${r&&r.auc!=null?r.auc.toFixed(4):"pendiente"}</td><td>${r?"<b>"+r.gan_entregada_M.toFixed(1)+" M</b>":"pendiente"}</td><td>${r?r.gan_opt_M.toFixed(1)+" M":"pendiente"}</td></tr>`;}).join("")+"</table>";

if(cerrados.length){
  const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
  $("t_mods").innerHTML=`<table><tr><th>Modelo</th><th>Meses cerrados</th><th>AUC medio</th><th>PR-AUC medio</th><th>Gan. Entregada M/mes</th><th>Gan. Óptima M/mes</th><th>Suma Gan. Entregada</th></tr>`+
    modNames.map(m=>{const xs=cerrados.map(h=>h.realizado[m]).filter(Boolean);return `<tr><td><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${COL[m]||"#555"};margin-right:6px"></i><b>${m}</b></td><td>${xs.length}</td><td>${mean(xs.map(x=>x.auc||0)).toFixed(4)}</td><td>${mean(xs.map(x=>x.ap||0)).toFixed(4)}</td><td><b>${mean(xs.map(x=>x.gan_entregada_M)).toFixed(1)} M</b></td><td>${mean(xs.map(x=>x.gan_opt_M)).toFixed(1)} M</td><td>${xs.reduce((s,x)=>s+x.gan_entregada_M,0).toFixed(1)} M</td></tr>`;}).join("")+"</table>";
  const uc=cerrados[cerrados.length-1];
  $("lbl_cerr").textContent=String(uc.mes);
  line($("c_curva"),$("l_curva"),D.fr_grid.map(f=>(100*f).toFixed(1)+"%"),Object.entries(uc.realizado).map(([m,v])=>({label:m,c:COL[m]||"#555",w:m==="oficial"?3:2,y:v.curva_M||[]})),v=>v.toFixed(0)+"M");
}else{
  $("t_mods").innerHTML='<p class="note">Todavía no hay meses cerrados (las métricas reales se completan automáticamente cuando llega T+2).</p>';
}
</script></body></html>"""


def generar_reportes(historial: list[dict], meses_excluidos: list[int]) -> tuple[Path, Path]:
    """Escribe output/reporte_acumulado.csv y output/reporte_produccion.html."""
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hist_ord = sorted(historial, key=lambda x: x["mes"])

    # 1) CSV ejecutivo para Excel / Sheets
    filas_csv = []
    for h in hist_ord:
        r_of = (h.get("realizado") or {}).get("oficial") or {}
        r_cg = (h.get("realizado") or {}).get("congelado_2019") or {}
        fila = dict(
            mes=h["mes"],
            modelo_oficial=h["modelo_oficial"],
            train_hasta=h["train_hasta"],
            n_clientes=h["n_clientes"],
            n_envios=h["n_envios"],
            frac_corte_pct=round(100 * h["frac_corte"], 2),
            n_vars_rotas=h["calidad"]["n_rotas"],
            excluido_train=h["calidad"]["excluir_de_train"],
            psi_ponderado=h["drift"].get("psi_ponderado"),
            psi_score=h["drift"].get("psi_score"),
            alarma_nivel=h["alarma"]["nivel"],
            tiempo_s=h["tiempo_s"],
            dentro_limite_15m=h["dentro_del_limite"],
            auc_oficial=r_of.get("auc"),
            gan_entregada_M=r_of.get("gan_entregada_M"),
            gan_opt_M=r_of.get("gan_opt_M"),
            auc_congelado=r_cg.get("auc"),
            gan_congelado_M=r_cg.get("gan_entregada_M"),
        )
        filas_csv.append(fila)

    csv_path = cfg.OUTPUT_DIR / "reporte_acumulado.csv"
    pd.DataFrame(filas_csv).to_csv(csv_path, index=False)

    # 2) HTML interactivo autocontenido
    payload = dict(
        generado=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        modelo_oficial=cfg.MODELO_OFICIAL,
        excluidos=sorted(set(meses_excluidos)),
        fr_grid=[float(x) for x in FR_GRID],
        historial=hist_ord,
    )
    html_path = cfg.OUTPUT_DIR / "reporte_produccion.html"
    html = HTML_TEMPLATE.replace("/*__DATA__*/", "const D=" + json.dumps(payload, ensure_ascii=False, default=float) + ";")
    html_path.write_text(html, encoding="utf-8")

    return csv_path, html_path
