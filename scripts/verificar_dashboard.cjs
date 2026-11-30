// Requiere Playwright. PLAYWRIGHT_MODULE permite usar la instalación local disponible.
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
function check(ok,texto){if(!ok)throw Error(texto)}
(async()=>{
 const root=path.resolve(process.argv[2]||'demo/output');
 const artifacts=path.resolve(process.argv[3]||'output/verificacion_visual');fs.mkdirSync(artifacts,{recursive:true});
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 try{
  const p=await browser.newPage({viewport:{width:1365,height:980}}),errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(path.join(root,'reporte_produccion.html')).href);
  await p.locator('#kpis_negocio .kpi').first().waitFor();
  const expected=await p.evaluate(()=>({catalogo:D.catalogo_alertas.length,alertas:events.length,meses:H.length,demo:D.demo}));
  for(const tab of ['negocio','marketing','alertas','tecnico']){
   await p.locator('#tab-'+tab).click();
   check(await p.locator('#'+tab).isVisible(),'Solapa no visible: '+tab);
   check(await p.locator('[role=tabpanel]:visible').count()===1,'Hay más de una solapa visible');
   await p.screenshot({path:path.join(artifacts,tab+'.png'),fullPage:true});
  }
  if(expected.meses){
   await p.locator('#mes_drift').selectOption({index:0});
   check(await p.locator('#top_drift tbody tr').count()>0,'Sin tabla de drift');
   await p.locator('#mes_drift').selectOption({index:expected.meses-1});
   for(const id of ['detalle_heat','detalle_metricas','detalle_cupo'])await p.locator('#'+id+' > summary').click();
   check(await p.locator('#heatmap table').isVisible(),'No abre el mapa de calor');
   await p.locator('#drift_detalle').scrollIntoViewIfNeeded();
   await p.screenshot({path:path.join(artifacts,'drift-detalle.png')});
  }
  if(await p.locator('#mes_curva').isEnabled())await p.locator('#mes_curva').selectOption({index:0});
  await p.locator('#tab-alertas').click();
  await p.locator('#filtro_mes').selectOption('todos');await p.locator('#filtro_nivel').selectOption('critica');
  check(await p.locator('#catalogo_alertas .event').count()===expected.catalogo,'El catálogo perdió ejemplos al filtrar incidentes');
  await p.locator('#filtro_ejemplo').selectOption('Entrenamiento');
  const example=p.locator('#catalogo_alertas [data-alert-id="m3_tiempo"]');
  await example.locator('> summary').click();
  check((await example.innerText()).includes('no equivale a exceder'),'Ejemplo de timeout ambiguo');
  if(expected.demo){
   const actual=p.locator('#tabla_alertas [data-alert-id="m3_tiempo"]');
   check(await actual.count()===1,'Falta el caso simulado M3');
   check((await actual.innerText()).includes('sí quedó generada'),'No se explica el estado de campaña');
   check(!await p.locator('#tabla_alertas [data-alert-id="tiempo_total"]').count(),'Confunde entrenamiento con tiempo total');
   await actual.locator('.technical > summary').click();
   check((await actual.innerText()).includes('TimeoutError'),'Se perdió el diagnóstico técnico');
  }
  await p.screenshot({path:path.join(artifacts,'alertas-detalle.png'),fullPage:true});
  await p.locator('#filtro_estado').selectOption('propuesta');await p.locator('#filtro_ejemplo').selectOption('todos');
  check(await p.locator('#catalogo_alertas .event').count()===3,'No distingue propuestas');
  await p.locator('#filtro_estado').selectOption('todos');await p.locator('#filtro_ejemplo').selectOption('Entrenamiento');
  await p.locator('#catalogo_alertas [data-alert-id="m3_tiempo"] > summary').click();
  await p.locator('#tab-negocio').click();await p.locator('#tab-negocio').press('ArrowRight');
  check(await p.locator('#tab-marketing').getAttribute('aria-selected')==='true','Falla teclado');
  await p.setViewportSize({width:390,height:844});
  for(const tab of ['negocio','marketing','alertas','tecnico']){
   await p.locator('#tab-'+tab).click();
   check(!await p.evaluate(()=>document.documentElement.scrollWidth>innerWidth),'Desborde horizontal: '+tab);
   await p.screenshot({path:path.join(artifacts,tab+'-movil.png'),fullPage:true});
  }
  for(const caso of ['vacio','fallo','tiempo']){
   const archivo=path.resolve('output/verificacion_estados',caso,'reporte_produccion.html');
   if(fs.existsSync(archivo)){
    await p.goto(pathToFileURL(archivo).href);
    for(const tab of ['negocio','marketing','alertas','tecnico'])await p.locator('#tab-'+tab).click();
    check(!await p.evaluate(()=>window.inyectado||window.__xss),'Se ejecutó HTML de un error');
    if(caso!=='tiempo')check(!await p.locator('#mes_curva').isEnabled(),'Curva habilitada sin meses cerrados');
    await p.locator('#tab-alertas').click();
    if(caso==='vacio')check(await p.locator('#tabla_alertas .event').count()===0,'Los ejemplos se cuentan como incidentes');
    if(caso==='fallo')check((await p.locator('#tabla_alertas').innerText()).includes('no confirma'),'Un fallo aparece como campaña confirmada');
    if(caso==='tiempo')check(await p.locator('#tabla_alertas [data-alert-id="tiempo_total"]').count()===1,'No se detecta el tiempo total excedido');
    await p.screenshot({path:path.join(artifacts,'estado-'+caso+'.png'),fullPage:true});
   }
  }
  check(errors.length===0,errors.join('\n'));
  console.log(JSON.stringify({...expected,solapas:4,ancho_escritorio:1365,ancho_movil:390,errores_js:errors,resultado:'OK'},null,2));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
