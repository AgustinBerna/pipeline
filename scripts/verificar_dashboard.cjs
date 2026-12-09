// Verifica el HTML generado sin entrenar modelos. PLAYWRIGHT_MODULE permite usar una instalación local.
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
function check(ok,message){if(!ok)throw Error(message);}
(async()=>{
 const root=path.resolve(process.argv[2]||'demo/output');
 const artifacts=path.resolve(process.argv[3]||'output/verificacion_visual');fs.mkdirSync(artifacts,{recursive:true});
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 try {
  const page=await browser.newPage({viewport:{width:1365,height:980}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.join(root,'reporte_produccion.html')).href);
  for(const tab of ['negocio','marketing','alertas','tecnico']){
   await page.locator('#tab-'+tab).click();
   check(await page.locator('#'+tab).isVisible(),'Solapa no visible: '+tab);
   check(await page.locator('[role=tabpanel]:visible').count()===1,'Solapas superpuestas');
   await page.screenshot({path:path.join(artifacts,tab+'.png'),fullPage:true});
  }
  check(await page.locator('#guia_pipeline a').getAttribute('href')==='https://agustinberna.github.io/pipeline/#mapa','Falta enlace a la presentación');
  check(await page.locator('#diseno_m3').count()===0,'Se duplicó la arquitectura');
  check(await page.locator('#controles_programados').count()===0,'El catálogo debe estar en la presentación');
  check(!/[()]/.test(await page.locator('#leg_auc').innerText()),'Las etiquetas deben ser breves');
  const options=await page.locator('#mes_curva option').allTextContents();
  for(let i=0;i<options.length;i++){
   await page.locator('#mes_curva').selectOption({index:i});
   const result=await page.evaluate(()=>{
    const h=closedTech.find(h=>String(h.mes)===$('mes_curva').value),r=h.realizado.oficial;
    return {actual:campaignMetrics(r),counts:[r.n_baja2_contactados,r.n_envios,r.n_baja2,r.n],cards:$('metricas_cupo').textContent};
   });
   const [captured,contacts,positives,n]=result.counts;
   if(captured!=null&&contacts>0&&positives>0&&n>0){
    check(Math.abs(result.actual.precision-captured/contacts)<1e-12,'Precisión incorrecta');
    check(Math.abs(result.actual.lift-(captured*n)/(contacts*positives))<1e-10,'Lift usa una tasa redondeada o un cupo incorrecto');
   }
   check(!result.cards.includes('NaN')&&!result.cards.includes('Infinity'),'Métricas no finitas');
  }
  const edge=await page.evaluate(()=>({zero:campaignMetrics({n:100,n_baja2:10,n_envios:20,n_baja2_contactados:0}),noPositives:campaignMetrics({n:100,n_baja2:0,n_envios:20,n_baja2_contactados:0}),noContacts:campaignMetrics({n:100,n_baja2:10,n_envios:0,n_baja2_contactados:0}),missing:campaignMetrics({})}));
  check(edge.zero.precision===0&&edge.zero.lift===0,'Cero aciertos debe ser un cero válido');
  check(edge.noPositives.lift===null&&edge.noContacts.precision===null&&edge.missing.precision===null,'Sin denominador debe quedar sin métrica');
  if(await page.locator('#mes_drift').isEnabled()){
   await page.locator('#mes_drift').selectOption({index:0});
   await page.locator('#mes_drift').selectOption({index:(await page.locator('#mes_drift option').count())-1});
  }
  await page.locator('#tab-marketing').click();
  if(await page.locator('#mkt_studio').isVisible()){
   await page.locator('[data-color="evolucion"]').click();
   await page.locator('[data-color="cluster"]').click();
   await page.locator('#mkt_risk_btns button').last().click();
   await page.locator('#mkt_risk_btns button').first().click();
   if(await page.locator('#mkt_matriz [data-cell]').count())await page.locator('#mkt_matriz [data-cell]').first().click();
   await page.locator('#mkt_jump_priority').click();
  }
  await page.locator('#tab-alertas').click();
  await page.locator('#filtro_nivel').selectOption('critica');
  await page.locator('#filtro_nivel').selectOption('todos');
  check(await page.locator('#catalogo_alertas').count()===0,'Se reintrodujeron ejemplos de alertas');
  await page.setViewportSize({width:390,height:844});
  for(const tab of ['negocio','marketing','alertas','tecnico']){
   await page.locator('#tab-'+tab).click();
   check(!await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),'Desborde horizontal en '+tab);
   await page.screenshot({path:path.join(artifacts,tab+'-movil.png'),fullPage:true});
  }
  check(!errors.length,errors.join('\n'));
  console.log(JSON.stringify({resultado:'OK',solapas:4,meses_evaluados:options.length,errores_js:errors,precision_lift:'Verificados con conteos exactos'},null,2));
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
