'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const models = [[494032768,24,'0.99'],[1543714304,28,'3.09'],[3085938688,36,'6.17']];
const icons = {
  book:'M12 6C9 4 6 4 2 5v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1v14',
  sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5 M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0',
  moon:'M20.5 14A9 9 0 0 1 10 3.5 9 9 0 1 0 20.5 14Z',
  cpu:'M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  edit:'M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M17 3a2.8 2.8 0 0 1 4 4L12 16l-5 1 1-5ZM16 5l3 3',
  bolt:'M14 2 4 14h7l-1 8 10-12h-7z',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.1',
  eraser:'m3 14 11-11a2 2 0 0 1 3 0l4 4a2 2 0 0 1 0 3L11 20H7l-4-4a1.5 1.5 0 0 1 0-2ZM8 9l8 8m-6 3h11',
  spark:'M10 4c1.2 6 2 7 8 8-6 1-7 2-8 9-1-7-2-8-8-9 6-1 7-2 8-8ZM19 2v6m-3-3h6m-3 12v4m-2-2h4',
  bulb:'M9 17c0-4-4-4-4-9a7 7 0 1 1 14 0c0 5-4 5-4 9ZM9 20h6m-4 2h2',
  car:'M4 10l2-5h12l2 5m-16 0h16l2 3v5H2v-5ZM5 14h2m10 0h2M4 18v2m16-2v2',
  pen:'m3 21 4-13 10-3 2 2-3 10zM3 21l8-8m2-2a1.4 1.4 0 1 1-2 2 1.4 1.4 0 1 1 2-2ZM15 3l6 6',
  calendar:'M4 5h16v16H4ZM4 10h16M8 3v4m8-4v4M8 14h2m4 0h2m-8 3h2',
  file:'M5 2h9l5 5v15H5ZM14 2v6h5M9 12h6m-6 4h6',
  sliders:'M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7zm6 10h4v4h-4z',
  more:'M4 12h.1m7.9 0h.1m7.9 0h.1',
  activity:'M2 12h5l3-9 4 18 3-9h5',close:'M6 6l12 12M6 18 18 6',down:'m6 9 6 6 6-6',
  warning:'M12 3 2 21h20ZM12 9v5m0 3v.2'
};
const icon = name => `<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="${name==='more'?3.4:1.75}" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
all('[data-icon],[data-tip]').forEach(el => el.innerHTML=icon(el.dataset.icon || 'info'));
const number = (n,d=1) => n.toLocaleString('en-US',{maximumFractionDigits:d});
const field = $('prompt');
// capture=1 (used by the screenshot gallery) shows each state without animation.
const capture = new URLSearchParams(location.search).get('capture')==='1';
if(capture)document.documentElement.classList.add('capture');
const motion = capture ? {matches:true} : matchMedia('(prefers-reduced-motion: reduce)');
const light = matchMedia('(prefers-color-scheme: light)');
const root = document.documentElement;
let themeChoice = root.dataset.theme;
let local = location.protocol==='file:' || new URLSearchParams(location.search).get('mock')==='1';
let preview=false, result=null, suggestions=null, serial=0, active=null, first=true;
let chosenUnit='', displayed=0, frame, toastTimer;

// Draw a static, decorative point field. No external images or render loop.
function drawWave() {
  const c=$('wave'), w=c.clientWidth, h=c.clientHeight, d=Math.min(devicePixelRatio,2);
  c.width=w*d; c.height=h*d;
  const ctx=c.getContext('2d');
  ctx.scale(d,d);
  ctx.fillStyle=getComputedStyle(root).getPropertyValue('--accent');
  for(let i=0;i<150;i++) {
    const x=i/149;
    for(let j=0;j<34;j++) {
      const t=j/33;
      const y=.52+.205*Math.sin(10*x-2.4*t+.7)+.12*Math.sin(14*x+2.1*t)+.34*(t-.5);
      ctx.globalAlpha=Math.min(1,x*x*3.6)*Math.min(1,(1-x)*7)*(.21+.59*(1-t));
      ctx.beginPath();ctx.arc(x*w,y*h,.75+.42*Math.sin(Math.PI*t),0,Math.PI*2);ctx.fill();
    }
  }
}
function theme() {
  const isLight=(themeChoice || (light.matches?'light':'dark'))==='light';
  root.dataset.theme=isLight?'light':'dark';
  $('theme').innerHTML=icon(isLight?'moon':'sun');
  $('theme').setAttribute('aria-label','Switch to '+(isLight?'dark':'light')+' theme');
  drawWave();
}
$('theme').onclick=()=>{
  themeChoice=root.dataset.theme==='light'?'dark':'light';
  try{localStorage.setItem('sai-theme',themeChoice)}catch{}
  theme();
};
light.addEventListener('change',theme);
new ResizeObserver(drawWave).observe($('wave'));
theme();

// Keyboard, pointer and touch all expose the same help.
let owner;
function hideTip(){ $('tip').hidden=true;owner=null; }
function showTip(el){
  const tip=$('tip'), box=el.getBoundingClientRect();
  owner=el;tip.textContent=el.dataset.tip;tip.hidden=false;
  tip.style.left=Math.max(8,Math.min(innerWidth-tip.offsetWidth-8,box.left+box.width/2-tip.offsetWidth/2))+'px';
  tip.style.top=(box.top>tip.offsetHeight+12 ? box.top-tip.offsetHeight-8 : box.bottom+8)+'px';
}
all('[data-tip]').forEach(el=>{
  el.setAttribute('aria-description',el.dataset.tip);
  el.onfocus=()=>showTip(el);
  el.onpointerenter=e=>{if(e.pointerType==='mouse')showTip(el)};
  el.onpointerleave=el.onblur=()=>{if(owner===el)hideTip()};
  el.addEventListener('click',()=>showTip(el));
});
document.addEventListener('pointerdown',e=>{if(!owner?.contains(e.target))hideTip()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')hideTip()});
window.addEventListener('scroll',hideTip,{passive:true});
window.addEventListener('resize',hideTip);
all('dialog').forEach(d=>d.querySelector('button').onclick=()=>d.close());
$('guide').onclick=()=>$('help').showModal();
$('more').onclick=()=>{hideTip();$('samples').showModal()};
function updateMode(){
  $('mode').hidden=!(local||preview);
  $('demoInfo').textContent=local||preview?'Demo mode uses local sample data. Other prompts receive illustrative estimates.':'Estimates use the connected API when available. Demo mode appears when the API is unavailable.';
}
updateMode();

// The angular position of a joule value is linear in log10(J).
const fraction = j => Math.min(1,Math.max(0,Math.log10(Math.max(j,10)/10)/3));
function point(t,r) {
  const a=Math.PI*(1+t);
  return [180+r*Math.cos(a),171+r*Math.sin(a)];
}
function buildDial(){
  let marks='<path d="M49 171a131 131 0 0 1 262 0" fill="none" stroke="var(--line)" stroke-width="1.5"/>';
  for(let i=0;i<=96;i++){
    const t=i/96,major=i%32===0;
    const [x,y]=point(t,major?134:i%4===0?138:142);
    const [a,b]=point(t,155);
    marks+=`<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke-width="${major?3:2.3}" class="scale${major?' major':''}"/>`;
  }
  for(const [t,x,y] of [['10 J',32,194],['100 J',89,23],['1 kJ',271,23],['10 kJ',326,194]]){
    marks+=`<text x="${x}" y="${y}">${t}</text>`;
  }
  for(const [model,j] of [['0.5B',138],['1.5B',256],['3B',613]]){
    const [x,y]=point(fraction(j),122);
    marks+=`<rect class="mark" x="${x-4}" y="${y-4}" width="8" height="8" transform="rotate(45 ${x} ${y})"><title>${model} · ${j} J</title></rect>`;
  }
  $('dial').innerHTML=marks+'<path class="needle" id="needle" d="M17 171 54 166 54 176Z" visibility="hidden"/>';
}
buildDial();
const ticks=all('#dial line');
function position(j){
  const t=fraction(j);
  ticks.forEach((line,i)=>line.classList.toggle('lit',j>0 && i<=t*96));
  $('needle').setAttribute('visibility',j>0?'visible':'hidden');
  $('needle').setAttribute('transform',`rotate(${180*t} 180 171)`);
}
function digits(j){
  const total=result?.pred_energy_j || 0;
  const unit=chosenUnit || (total>=360000 ? 'kWh' : total>=3600 ? 'mWh' : 'J');
  let val=unit==='J'?j:unit==='mWh'?j/3.6:j/3600000;
  if(result && j===total && Number.isFinite(result['pred_energy_'+unit.toLowerCase()])){
    val=result['pred_energy_'+unit.toLowerCase()];
  }
  const str=!result?'—':unit==='kWh'?Number(val.toPrecision(5)).toLocaleString('en-US',{maximumFractionDigits:10}):unit==='mWh'?val.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1}):number(val);
  $('value').textContent=str;
  $('digits').style.fontSize=Math.min(14,99/(str.length+1.7))+'cqw';
  $('unit').textContent=unit;
  all('#units button').forEach(btn=>btn.setAttribute('aria-pressed',btn.textContent===unit));
}
function animateEnergy(from,to){
  cancelAnimationFrame(frame);
  const start=performance.now();
  function paint(now){
    const t=motion.matches || from===to?1:Math.min(1,Math.max(0,(now-start)/820));
    displayed=to+(from-to)*(1-t)**3;
    digits(displayed);position(displayed);
    if(t<1)frame=requestAnimationFrame(paint);
  }
  paint(start);
}
all('#units button').forEach(btn=>btn.onclick=()=>{chosenUnit=btn.textContent;digits(displayed)});
function warning(data){
  const box=$('warning');
  box.hidden=!(data?.is_anomaly||data?.high_energy||data?.model_extrapolated);
  box.replaceChildren();
  if(box.hidden)return;
  const title=document.createElement('h3');
  title.innerHTML=icon('warning')+'Unusual request'+(data.high_energy?'<b>High energy</b>':'')+(data.model_extrapolated?'<b>Model extrapolated</b>':'');
  const list=document.createElement('ul');
  for(const reason of data.reasons||[]){
    const li=document.createElement('li');li.textContent=reason;list.append(li);
  }
  box.append(title,list);
}
function render(data,from=0){
  result=data;
  const j=data?.pred_energy_j || 0;
  $('rate').textContent=data?number(data.j_per_token,2):'—';
  $('tokens').textContent=data?number(data.pred_output_tokens):'—';
  $('status').textContent=data?(j>10000?'Above meter range':j<10?'Below meter range':'GPU energy'):'Awaiting prompt';
  $('equiv').textContent=data?number(j/10)+' seconds of a 10 W LED':'10 W LED equivalent';
  $('dial').setAttribute('aria-label',(data?number(j)+' joules. ':'')+'Log scale from 10 J to 10 kJ. Typical prompts at 138, 256 and 613 J.');
  warning(data);animateEnergy(from,j);
  if(!data)$('live').textContent='';
  if(data)$('live').textContent=`Estimated ${number(j)} joules for ${number(data.pred_output_tokens)} answer tokens at ${data.j_per_token} joules per token.`;
}

// Requests are scoped to the current prompt. A late response cannot replace a new edit.
async function post(route,body,signal,forceCold=false){
  if(local||preview)return MockAPI.post(route,body,forceCold);
  let response;
  try{
    response=await fetch('/api/'+route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal,redirect:'error'});
  }catch(err){
    if(signal?.aborted)throw err;
  }
  if(!response || [404,405,501,502,503,504].includes(response.status) ||
    (response.ok && response.headers.get('content-type')?.includes('text/html'))){
    if(route==='log')throw Error('Log unavailable');
    local=true;updateMode();
    return MockAPI.post(route,body);
  }
  if(!response.ok)throw Error('API error');
  return route==='log'?{}:response.json();
}
const modelIndex=()=>+document.querySelector('[name=model]:checked').value;
const params=()=>models[modelIndex()]?.[0] ?? Number($('ops').value)/2;
// Layers: the preset's own count, or the optional custom value (null when left empty).
const layers=()=>models[modelIndex()]?.[1] ?? ($('customLayers').value.trim()===''?null:Number($('customLayers').value));
function specs(){
  const preset=models[modelIndex()];
  $('specs').hidden=!preset;$('custom').hidden=!!preset;
  if(preset){
    $('params').textContent=number(preset[0]);$('layers').textContent=preset[1];$('flops').textContent=preset[2]+' GFLOPs';
  }else{
    $('computed').textContent='Parameters = FLOPs per token ÷ 2 = '+(params()>=1?number(params()):'—');
  }
}
function count(){
  const n=MockAPI.wordCount(field.value), c=[...field.value].length;
  $('count').textContent=number(n)+' word'+(n===1?'':'s')+' · '+number(c)+' character'+(c===1?'':'s');
}
function busy(on,message=''){
  $('submit').disabled=$('improve').disabled=on;
  const panel=document.querySelector('.energy');
  panel.classList.toggle('loading',on && !result);
  panel.setAttribute('aria-busy',String(on));
  if(on){$('status').textContent=message;$('live').textContent=message}
}
function clearError(){
  $('error').hidden=true;
  for(const el of [field,$('ops'),$('customLayers'),$('hours')])el.removeAttribute('aria-invalid');
}
function error(message,el){
  $('error').textContent=message;$('error').hidden=false;
  if(el){el.setAttribute('aria-invalid','true');el.focus()}
}
function valid(){
  clearError();
  if(!field.value.trim()){error('Enter a prompt or choose an example to get an estimate.',field);return false}
  // Same limits as MAX_PROMPT_CHARS and MAX_N_PARAMS in src/utils/config.py.
  if([...field.value.trim()].length>100000){error('This prompt is longer than 100,000 characters. Shorten it and submit again.',field);return false}
  if(!(params()>=1 && Number.isFinite(params()))){error('Enter at least 2 FLOPs per token.',$('ops'));return false}
  if(params()>1e13){error('Enter at most 2e13 FLOPs per token (a 10-trillion-parameter model).',$('ops'));return false}
  const n=layers();
  if(n!==null && !(Number.isInteger(n) && n>=1 && n<=1000)){error('Layers must be a whole number from 1 to 1,000, or left empty.',$('customLayers'));return false}
  if(!$('hours').validity.valid){error('Training time must be zero or more hours.',$('hours'));return false}
  return true;
}
function closeIdeas(){
  $('ideas').hidden=true;$('workspace').classList.remove('comparing');
  $('original')?.remove();$('options').replaceChildren();suggestions=null;
}
function cancel(){
  serial++;active?.abort();active=null;busy(false);
}
function reset(){
  cancel();clearError();closeIdeas();render(null);count();preview=false;updateMode();
  $('toast').hidden=true;
  all('.examples [data-example]').forEach(b=>b.setAttribute('aria-pressed','false'));
}
function notice(message,restore){
  clearTimeout(toastTimer);
  const t=$('toast'),undo=t.querySelector('button');
  t.querySelector('span').textContent=message;undo.hidden=!restore;
  undo.onclick=()=>{t.hidden=true;restore?.()};
  t.hidden=false;$('live').textContent=message+(restore?' Undo available for five seconds.':'');
  toastTimer=setTimeout(()=>t.hidden=true,5000);
}
function erase(){
  const saved={text:field.value,result,suggestions,preview};
  field.value='';reset();field.focus();
  if(saved.text||saved.result)notice('Prompt cleared',()=>{
    reset();field.value=saved.text;count();preview=saved.preview;updateMode();
    render(saved.result);
    if(saved.suggestions)showIdeas(saved.suggestions);
    field.focus();
  });
}
function showIdeas(items){
  suggestions=items;
  $('ideas').hidden=false;$('workspace').classList.add('comparing');
  if(!$('original')){
    const value=document.createElement('span');value.id='original';
    $('energyTitle').after(value);
  }
  $('original').textContent=number(result.pred_energy_j)+' J';
  const box=$('options');box.replaceChildren();
  if(!items){
    box.innerHTML='<p>Looking for shorter answers…</p><div class="skeleton"></div><div class="skeleton"></div>';
    return;
  }
  if(!items.length){
    box.innerHTML='<p class="empty">This prompt already gets a short answer, so a rewrite could use more energy, not less.</p>';
    $('live').textContent=box.textContent;
  }else{
    const note=document.createElement('p');note.className='note';
    note.textContent='Shorter answers carry less detail. Check that the meaning still fits.';
    box.append(note);
    items.forEach((s,i)=>box.append(card(s,i)));
    if(items.some(s=>Math.abs(s.saving_pct-(1-s.pred_energy_j/result.pred_energy_j)*100)>.15)){
      const explain=document.createElement('p');explain.className='note';
      explain.textContent='Savings percentages come from the recommendation model. Bars compare the displayed joules, which give a different percentage.';
      box.append(explain);
    }
    $('live').textContent=items.length+' suggested prompts. Best reported saving '+items[0].saving_pct+' percent.';
  }
  $('ideaTitle').focus({preventScroll:true});
  if(innerWidth<=800)$('ideas').scrollIntoView({block:'start'});
}
// Word-level longest common subsequence. Trim shared ends before allocating the
// table, and bound its size for long pasted documents. Prompt text is never HTML.
function diff(before,after){
  const words=s=>s.match(/\S+\s*/gu)||[];
  const a=words(before),b=words(after);
  const equal=(i,j)=>a[i].trim().toLowerCase()===b[j].trim().toLowerCase();
  let start=0,n=a.length,m=b.length;
  while(start<Math.min(n,m) && equal(start,start))start++;
  while(n>start && m>start && equal(n-1,m-1)){n--;m--}
  const out=document.createElement('div');out.className='diff';out.tabIndex=0;
  function add(tag,text){
    if(!text)return;
    if(!tag){out.append(text);return}
    const node=document.createElement(tag);node.textContent=text;out.append(node);
  }
  const excerpt=(list)=>list.length>65?[...list.slice(0,20),'… ',...list.slice(-25)].join(''):list.join('');
  // Preserve the full rewrite when only a length instruction was appended.
  if(start===a.length && a.length>65){
    add('',b.slice(0,start).join(''));add('ins',b.slice(start).join(''));
    requestAnimationFrame(()=>{out.scrollTop=out.scrollHeight});
    return out;
  }
  add('',excerpt(b.slice(0,start)));
  if((n-start+1)*(m-start+1)>250000){
    add('del',excerpt(a.slice(start,n))+' ');add('ins',excerpt(b.slice(start,m)));
  }else{
    const table=Array.from({length:n-start+1},()=>new Uint32Array(m-start+1));
    for(let i=n-1;i>=start;i--)for(let j=m-1;j>=start;j--){
      const r=i-start,c=j-start;
      table[r][c]=equal(i,j)?1+table[r+1][c+1]:Math.max(table[r+1][c],table[r][c+1]);
    }
    let i=start,j=start,tag='',chunk='';
    function push(next,word){if(tag!==next){add(tag,chunk);chunk='';tag=next}chunk+=word}
    while(i<n || j<m){
      if(i<n && j<m && equal(i,j)){push('',b[j++]);i++}
      else if(j===m || (i<n && table[i-start+1][j-start]>=table[i-start][j-start+1]))push('del',a[i++]);
      else push('ins',b[j++]);
    }
    add(tag,chunk);
  }
  add('',excerpt(b.slice(m)));
  return out;
}
function card(s,i){
  const el=document.createElement('details');el.className='option';el.open=i===0;
  el.style.animationDelay=i*75+'ms';
  const ratio=Math.min(100,100*s.pred_energy_j/result.pred_energy_j);
  el.innerHTML=`<summary class="summary"><span>${i===0?'Best match':'Option '+(i+1)}</span>
    <span class="saving">Save ${s.saving_pct.toFixed(1)}%</span><span class="joules">${number(s.pred_energy_j)} J</span><i>${icon('down')}</i></summary>
    <div class="details"><div class="bars">
      <div class="bar"><span>Original</span><div><i></i></div><b>${number(result.pred_energy_j)} J</b></div>
      <div class="bar"><span>Rewrite</span><div><i style="width:${ratio}%"></i></div><b>${number(s.pred_energy_j)} J</b></div>
    </div><div class="similar">
      <svg class="ring" viewBox="0 0 40 40" aria-hidden="true" fill="none" stroke-width="4">
        <circle cx="20" cy="20" r="17" stroke="var(--line)"/>
        <circle cx="20" cy="20" r="17" pathLength="1" stroke-dasharray="${s.similarity} 1" stroke="var(--accent)"/>
      </svg><span>Meaning similarity<br><b>${s.similarity.toFixed(3)} / 1</b></span>
      <button class="use">Use this prompt</button></div></div>`;
  el.querySelector('.details').prepend(diff(field.value.trim(),s.prompt));
  el.ontoggle=()=>{if(el.open)all('.option').forEach(other=>{if(other!==el)other.open=false})};
  el.querySelector('button').onclick=()=>accept(s);
  return el;
}
async function accept(suggestion){
  const estimate=result;
  const settings={n_params:params(),n_layers:layers(),training_hours:Number($('hours').value)||0,run_on_gpu:false};
  const log={prompt:field.value.trim(),settings,estimate,suggestion,accepted:true};
  const sent=post('log',log).then(()=>true,()=>false);
  field.value=suggestion.prompt;count();closeIdeas();field.focus({preventScroll:true});
  all('.examples [data-example]').forEach(b=>b.setAttribute('aria-pressed','false'));
  await run(false,false,estimate.pred_energy_j);
  if(!await sent)notice('Rewrite applied. Feedback could not be logged.');
}
async function run(improve=false,forceCold=false,from=0){
  if(!valid())return;
  $('toast').hidden=true;
  cancel();closeIdeas();
  const id=serial,body={prompt:field.value.trim(),n_params:params(),n_layers:layers()};
  active=new AbortController();
  const signal=active.signal;
  const cold=forceCold || (local||preview ? MockAPI.cold : first);
  first=false;
  try{
    if(!result || !improve){
      render(null);busy(true,cold?'Loading models…':'Estimating…');
      const data=await post('estimate',body,signal,forceCold);
      if(id!==serial)return;
      if(![data.pred_energy_j,data.pred_output_tokens,data.j_per_token].every(x=>Number.isFinite(x)&&x>=0))throw Error();
      busy(false);render(data,from);
      if(!improve && innerWidth<=1100)document.querySelector('.energy').scrollIntoView({block:'nearest'});
    }
    if(improve){
      busy(true,'Finding rewrites…');showIdeas(null);
      const data=await post('recommend',body,signal);
      if(id!==serial)return;
      if(!Array.isArray(data.suggestions))throw Error();
      const list=data.suggestions.filter(s=>typeof s.prompt==='string' && s.prompt.trim() &&
        [s.pred_energy_j,s.similarity,s.saving_pct].every(Number.isFinite) && s.similarity>=0 && s.similarity<=1 && s.pred_energy_j>=0);
      if(list.length!==data.suggestions.length)throw Error();
      showIdeas(list.sort((a,b)=>b.saving_pct-a.saving_pct).slice(0,3));
    }
  }catch(err){
    if(id!==serial)return;
    closeIdeas();error('The estimate service couldn’t complete this request. Please try again.');
  }finally{
    if(id===serial){busy(false);$('status').textContent=result?result.pred_energy_j>10000?'Above meter range':result.pred_energy_j<10?'Below meter range':'GPU energy':'Awaiting prompt'}
  }
}
$('submit').onclick=()=>run();
$('improve').onclick=()=>run(true);
$('erase').onclick=erase;
$('closeIdeas').onclick=()=>{cancel();closeIdeas();render(result,displayed);$('improve').focus()};
field.oninput=reset;
$('ops').oninput=()=>{reset();specs()};
$('customLayers').oninput=()=>{clearError()};
$('hours').oninput=()=>{clearError();if(!$('hours').validity.valid)error('Training time must be zero or more hours.')};
all('[name=model]').forEach(r=>r.onchange=()=>{reset();specs()});
document.addEventListener('keydown',e=>{
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!e.isComposing&&!document.querySelector('dialog[open]')){
    e.preventDefault();if(!$('submit').disabled)run();
  }
});
if(!/Mac|iPhone|iPad/.test(navigator.platform))$('shortcut').textContent='Ctrl ↵';

function example(key,demo){
  $('samples').close();
  const name=key==='loading'?'normal':key;
  field.value=MockAPI.examples[name]||'';
  all('[name=model]')[name==='creative'?2:name==='custom'?3:1].checked=true;
  if(name==='custom'){$('ops').value='14000000000';$('customLayers').value='28'}  // Qwen2.5-7B: 28 layers
  reset();specs();preview=demo;updateMode();
  const chip=document.querySelector('.examples [data-example="'+name+'"]');
  chip?.setAttribute('aria-pressed','true');
  if(key==='empty'){preview=false;updateMode();field.focus();return}
  if(demo)run(['extract','creative','normal'].includes(key),key==='loading');
  else field.focus();
}
const stateNames={empty:'Empty start',normal:'Car engine',creative:'Short story',extract:'No suggestion',anomaly:'Long text',custom:'Custom 7B',error:'Empty submit',loading:'Loading'};
for(const [key,name] of Object.entries(stateNames)){
  const btn=document.createElement('button');btn.textContent=name;btn.onclick=()=>example(key,true);
  $('allStates').append(btn);
}
all('.examples [data-example]').forEach(btn=>btn.onclick=()=>example(btn.dataset.example,false));
specs();count();render(null);
