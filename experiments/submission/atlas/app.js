"use strict";
const $=q=>document.querySelector(q), $$=q=>Array.from(document.querySelectorAll(q));
const D=JSON.parse($('#data').textContent), content=$('#content'), modal=$('#modal');
const S=Object.fromEntries(D.studies.map(s=>[s.id,s])), T=Object.fromEntries(D.terms.map(t=>[t.id,t]));
const esc=x=>String(x??'').replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]));
const val=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—';
const pct=x=>Number.isFinite(x)?val(x)+'%':'—', num=x=>Number.isFinite(x)?x.toLocaleString('en-US'):'—';
const signed=x=>x==null?'—':(x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(3);
const shortDate=(s,year=true)=>new Date(s.slice(0,10)+'T12:00Z').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:year?'numeric':undefined,timeZone:'UTC'});
const timeLabel=shortDate(D.stamp)+' · '+D.stamp.slice(11,16)+' UTC';
const tag=v=>`<span class="tag ${esc(v)}">${esc(v)}</span>`;
const href=(p,text,cls='text')=>`<a class="${cls}" href="${esc(D.base+p)}" rel="noopener" target="_blank">${esc(text)} ↗</a>`;
const chip=id=>T[id]?`<button class="chip" data-term="${id}">${esc(T[id].name)} ↗</button>`:'';
const chips=ids=>`<div class="tags">${[...new Set(ids)].map(chip).join('')}</div>`;
const named=(s,k)=>s.rows.find(r=>r.id===k), mainpair=s=>s.comparisons.find(c=>c.a===s.primary[0]&&c.b===s.primary[1]);
const ci=c=>c?.low==null?'No estimated interval':`${c.level>98.32&&c.level<98.34?'98⅓':(c.level||95)}% CI  [${signed(c.low)}, ${signed(c.high)}]`;
const effect=c=>c?.low>0?'positive':c?.high<0?'negative':'';
const arr=x=>Array.isArray(x)?x.join(' · '):x, fx=x=>typeof x==='number'?num(x):esc(arr(x));
const kv=obj=>`<div class="kv">${Object.entries(obj).filter(([k,v])=>v!=null&&v!=='').map(([k,v])=>`<div><span>${esc(k)}</span><b>${fx(v)}</b></div>`).join('')}</div>`;
const mark=task=>`<span class="glyph" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round"><path d="${task==='Maze'?'M9 3H3v18h12v-6h-5V9h5m-8 9v-5H3m10-10h8v18m0-10h-3V6H7v3':'M3 3h18v18H3z M9 3v18m6-18v18M3 9h18M3 15h18M6 6h.1m6 6h.1m6 6h.1'}"/></svg></span>`;
const linkStudy=(id,t='Explore experiment')=>`<a class="action" href="#study/${id}">${esc(t)} <b>→</b></a>`;
const head=(t,sub='',right='')=>`<div class="head"><div><h2>${esc(t)}</h2>${sub?`<p class="sub">${esc(sub)}</p>`:''}</div>${right}</div>`;
const statusLink=()=>`<a href="#jobs" class="status flex"><i class="dot"></i>Isambard · ${D.totals.completed} completed${D.totals.active.length?' · '+D.totals.active.length+' active':''} ↗</a>`;
const intro=(k,t,sub,right='')=>`<div class="intro"><div><div class="kicker">${esc(k)}</div><h1>${esc(t)}</h1>${sub?`<p class="lede">${esc(sub)}</p>`:''}</div>${right}</div>`;
const breadcrumb=(to,t,rest)=>`<div class="crumb"><a href="#${to}">← ${t}</a><span>/</span><span>${esc(rest)}</span></div>`;
const options=(a,current)=>a.map(v=>`<option value="${esc(v[0])}" ${current===v[0]?'selected':''}>${esc(v[1])}</option>`).join('');
const latest=s=>[...D.jobs,...D.prior].filter(j=>s.jobs.includes(j.id)&&j.state==='COMPLETED').map(j=>j.end).sort().at(-1)||s.date;
const defaultSort=(a,b)=>b.date.localeCompare(a.date)||latest(b).localeCompare(latest(a));
const sorted=D.studies.slice().sort(defaultSort);
const dates=[...new Set(sorted.map(s=>s.date))];
function download(file,str,type){
 const url=URL.createObjectURL(new Blob([str],{type})),a=document.createElement('a');
 a.href=url;a.download=file;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000)
}
function csv(file,rows){
 const keys=[...new Set(rows.flatMap(r=>Object.keys(r)))];
 const quote=x=>'"'+String(x??'').replaceAll('"','""')+'"';
 download(file+'.csv',[keys,...rows.map(r=>keys.map(k=>typeof r[k]==='object'&&r[k]!=null?JSON.stringify(r[k]):r[k]))].map(row=>row.map(quote).join(',')).join('\r\n'),'text/csv;charset=utf-8')
}
function tabset(vs,now,key){return `<div class="pills" aria-label="${key} filter">${vs.map(([v,name])=>`<button data-${key}="${v}" class="${v===now?'active':''}" aria-pressed="${v===now}">${name}</button>`).join('')}</div>`}
function item(s){return `<a class="item" href="#study/${s.id}">${mark(s.task)}<div><span class="sub">${shortDate(s.date)} · ${s.task}</span><h4>${esc(s.title)}</h4></div><span class="arrow">→</span></a>`}
const names={mixed:['Mixing checkpoints','Released + continued vs two continued'],budget:['Longer editor training','16,000 vs 8,000 updates'],baseline:['Full-depth reader','Learned score vs most frequent grid'],reader:['Early verification','42-step reader vs 168-step energy'],transfer:['Transfer to FPRM','Transferred reader vs consensus'],sudoku:['Targeted Sudoku guesses','Uncertain vs random blank'],editor:['Peer information','Paired vs private editor at 8k'],allocation:['Compute allocation','Predicted gain vs risk'],hints:['Temporary hints','Two histories vs own history'],initial:['Initial-state edits','Two histories vs one'],frontier:['Selective depth','Continue 5 of 16 vs full depth']};
let focus=S.frontier?.rows.length?'frontier':'mixed',homeTab='core';
function home(){
 const core=['frontier','hints','mixed','budget','editor','baseline','reader','transfer','sudoku'];
 const other=sorted.filter(s=>!core.includes(s.id)).map(s=>s.id);
 const keys=(homeTab==='core'?core:other).filter(k=>S[k]&&mainpair(S[k]));
 if(!keys.includes(focus))focus=keys[0];
 const cards=keys.map(k=>[S[k],mainpair(S[k])]);
 const xmin=Math.min(-.4,...cards.map(([,c])=>c.low??c.delta))-.10, xmax=Math.max(.2,...cards.map(([,c])=>c.high??c.delta))+.1;
 const pos=x=>100*(x-xmin)/(xmax-xmin);
 const forest=cards.map(([s,c])=>{
   const a=named(s,c.a),b=named(s,c.b),label=names[s.id]||[s.title,a.name+' vs '+b.name];
   return `<button type="button" class="forestRow ${s.id===focus?'selected':''}" data-pick="${s.id}" aria-pressed="${s.id===focus}" aria-controls="focus" title="${esc(ci(c)+' · '+s.task)}">
   <span><b>${esc(label[0])}</b><small>${esc(label[1])}</small></span><span class="score">${pct(a[s.metric])}</span>
   <span class="track ${effect(c)}"><span class="zero" style="left:${pos(0)}%"></span>${c.low==null?'':`<span class="ci" style="left:${pos(c.low)}%;width:${pos(c.high)-pos(c.low)}%"></span>`}<i style="left:${pos(c.delta)}%"></i></span>
   <span class="score ${effect(c)}">${signed(c.delta)}</span><span class="go">›</span></button>`
 }).join('');
 const pending=sorted.filter(s=>s.status==='Running');
 const activePlan=D.plans[0];
 content.innerHTML=intro('Paper tracker   /   '+shortDate(D.stamp),'Main results','Do parallel attempts help a model find, choose and repair a solution?',statusLink())+
 `<div class="feature"><section class="card">
   <div class="charthead spread"><div><h2>Change in solve rate</h2><p class="sub">Select a comparison to see the evidence.</p></div>
   ${tabset([['core','Main'],['controls','Controls']],homeTab,'home')}</div>
   <div class="forest"><div class="axis"><span>Experiment</span><span class="right">Solved</span><span class="scale"><span>${xmin.toFixed(1)}</span><span>Effect in pp</span><span>+${xmax.toFixed(1)}</span></span><span class="right">Δ pp</span></div>${forest}</div>
   <div class="chartfoot">Points show change from each study’s own control. Lines show confidence intervals. The dashed line marks zero. Maze uses valid shortest routes. Sudoku uses exact boards. <button class="text" data-term="pp">What is pp?</button></div></section>
   <aside id="focus" class="card focus" aria-live="polite"></aside></div>
   ${highlights()}
   <div class="dual"><section>${head('Latest results','Verified comparisons by date','<a class="text" href="#log" data-latest>All experiments →</a>')}<div class="card">${sorted.filter(s=>s.rows.length).slice(0,4).map(item).join('')}</div></section>
   <section>${head('Next decision','Research plan','<a class="text" href="#plan">Future tests →</a>')}
   <div class="card pad"><h3>${esc(activePlan.title)}</h3><p class="muted">${esc(activePlan.why)}</p><p><a class="text" href="#plan/${activePlan.id}">See the comparison →</a></p></div>
   ${pending.length?`<div class="wide">${head('Awaiting results','All evaluations must finish before scoring.')}<div class="card">${pending.map(item).join('')}</div></div>`:`<div class="callout wide"><b>Reading the evidence</b><p class="sub">Results come from separate generated cohorts. A gain in one study cannot be added to a gain in another. <a class="text" href="#reference">Browse definitions →</a></p></div>`}</section></div>`;
 updateFocus()
}
function updateFocus(){
 const s=S[focus],c=mainpair(s),a=named(s,c.a),b=named(s,c.b), label=names[focus]?.[0]||s.title;
 $$('.forestRow').forEach(n=>{n.classList.toggle('selected',n.dataset.pick===focus);n.setAttribute('aria-pressed',String(n.dataset.pick===focus))});
 const w=c.wins,l=c.losses;
 $('#focus').innerHTML=`<div class="kicker">${s.task} · ${shortDate(s.date)}</div><h2>${esc(label)}</h2>
 <p>${esc(s.id==='frontier'?'Continuing five mazes per batch met the accuracy target with 48.4% of the updates. Throughput rose 1.71× and 1.76×.':s.finding)}</p><div class="focusbox">
 <div class="metric">${signed(c.delta)} <small>pp</small></div>
 <div class="sub">${ci(c)}${s.id==='frontier'?'<br>Required lower limit above −0.10 pp':''}</div>
 <div class="micro"><span>${esc(a.name)}</span><strong>${pct(a[s.metric])}</strong></div>
 <div class="micro"><span>${esc(b.name)}</span><strong>${pct(b[s.metric])}</strong></div>
 ${w+l>0?`<div style="margin-top:19px" class="balance"><i style="width:${100*w/(w+l)}%"></i></div><div class="micro"><span>${num(w)} gains</span><span>${num(l)} losses</span></div>`:''}
 </div><div class="sub" style="margin-bottom:20px">${num(s.n)} generated ${s.task==='Maze'?'mazes':'puzzles'} · ${s.status}<br>${w+l>0?'Gains and losses count paired decisions.':''}</div>
 ${a.ms!=null&&b.ms!=null?`<div class="sub" style="margin:-6px 0 19px">${val(a.ms,2)} vs ${val(b.ms,2)} ms per puzzle</div>`:''}
 ${linkStudy(s.id,'Inspect results')}`
}
const filter={date:'',task:'',status:'',q:''};
const indexText=s=>[s.title,s.question,s.finding,s.change,s.training,s.id,...s.terms,...s.terms.map(k=>T[k]?.name),...s.rows.map(r=>r.name),...s.jobs].join(' ').toLowerCase();
function log(){
 content.innerHTML=intro('Experiment journal','Results by date','Browse experiments by their evaluation date in UTC. Select a study for the protocol, plots and individual outcomes.',statusLink())+
 `<div class="filter"><input type="search" id="query" placeholder="Find an experiment or job…" aria-label="Search experiments" value="${esc(filter.q)}">
 ${[['date','All dates',dates],['task','Both tasks',['Maze','Sudoku']],['status','All outcomes',[...new Set(D.studies.map(s=>s.status))]]].map(([key,title,values])=>`<select aria-label="Filter by ${key}" data-filter="${key}">${options([['',title],...values.map(v=>[v,key==='date'?shortDate(v):v])],filter[key])}</select>`).join('')}
 <button data-reset="log" class="text reset">Clear filters</button></div><div class="sub" id="matches" aria-live="polite"></div><div id="results"></div>`;
 const refilter=()=>{
 const rows=sorted.filter(s=>['date','task','status'].every(k=>!filter[k]||filter[k]===s[k])&&indexText(s).includes(filter.q.toLowerCase().trim()));
 $('#matches').textContent=rows.length+' of '+sorted.length+' studies · Outcome describes the registered question. Secondary findings can differ.';
 $('#results').innerHTML=dates.map(d=>{
 const batch=rows.filter(s=>s.date===d);
 return !batch.length?'':`<section><div class="dategroup"><h2>${shortDate(d)}</h2><span class="meta">${batch.length} ${batch.length===1?'study':'studies'}${d===D.stamp.slice(0,10)?' · Latest snapshot':''}</span></div><div class="card">
 ${batch.map(s=>{
 const c=mainpair(s);
 return `<a class="rowlink" href="#study/${s.id}"><span class="meta">${s.task}<br>${num(s.n)}</span><div class="desc"><h3>${esc(s.title)}</h3><p class="sub">${esc(s.finding)}</p></div>${tag(s.status)}<span class="result right ${effect(c)}">${c?signed(c.delta):'—'}<small>${c?'Δ pp':'Pending'}</small></span><span class="go">→</span></a>`}).join('')}</div></section>`
 }).join('')||'<p class="empty">No experiment matches these filters.</p>'
 };
 $('#query').oninput=e=>{filter.q=e.target.value;refilter()};$$('[data-filter]').forEach(n=>n.onchange=()=>{filter[n.dataset.filter]=n.value;refilter()});refilter()
}
function plan(id){
 content.innerHTML=intro('Research queue','Future tests','Proposed experiments and the decisions they would change. These proposals are separate from submitted jobs.',statusLink())+
 D.plans.map((p,i)=>`<article class="card pad plan" id="plan-${p.id}"><div class="index">${String(i+1).padStart(2,'0')}</div>
 <div><div class="spread"><h2>${esc(p.title)}</h2>${tag(p.priority)}</div><p>${esc(p.why)}</p><div class="bodycols">
 <div><h4>Test design</h4><p>${esc(p.design)}</p></div><div><h4>Strongest control</h4><p>${esc(p.rival)}</p></div></div>
 <div class="callout"><b>Decision rule</b><p>${esc(p.decision)}</p></div><div class="spread flex">${chips(p.terms)}${linkStudy(p.study,'Motivating result')}</div></div></article>`).join('');
 if(id)document.getElementById('plan-'+id)?.scrollIntoView()
}
function reference(){
 const cats=[...new Set(D.terms.map(t=>t.category))];
 content.innerHTML=intro('Technical appendix','Reference',D.terms.length+' definitions, architecture variants and training schedules. Open a term for implementation details and related experiments.')+
 `<div class="filter"><input id="termquery" type="search" aria-label="Search terms" placeholder="Search terms and methods…"><select id="category" aria-label="Category">${options([['','All categories'],...cats.map(v=>[v,v])],'')}</select><button class="text reset" data-reset="ref">Clear filters</button></div><section id="definitions"></section>`;
 const fill=()=>{$('#definitions').innerHTML=cats.map(c=>{
 const ts=D.terms.filter(t=>c===t.category&&(!$('#category').value||$('#category').value===c)&&[t.id,t.name,t.summary,t.body].join(' ').toLowerCase().includes($('#termquery').value.toLowerCase().trim()));
 return ts.length?`<div class="dategroup"><h2>${esc(c)}</h2><span class="meta">${ts.length}</span></div><div class="gloss">${ts.map(t=>`<button class="linkcard" data-term="${t.id}"><div class="spread"><h3>${esc(t.name)}</h3><span class="text">↗</span></div><p>${esc(t.summary)}</p></button>`).join('')}</div>`:''
 }).join('')||'<p class="empty">No definition matches. Try a shorter search.</p>'};
 $('#category').onchange=fill;$('#termquery').oninput=fill;fill()
}
function dialog(title,html){
 $('#modalBody').innerHTML=`<div class="dialogHead"><h2 id="modalHeading">${esc(title)}</h2><button class="sq" id="close" aria-label="Close dialog">✕</button></div>${html}`;
 $('#close').onclick=()=>modal.close();if(!modal.open)modal.showModal();modal.scrollTop=0
}
function term(id){
 const t=T[id];if(!t)return;
 const related=D.studies.filter(s=>s.terms.includes(id));
 dialog(t.name,`<div class="kicker">${esc(t.category)}</div><h3>${esc(t.summary)}</h3><p>${esc(t.body)}</p><p>${href(t.source,'Open source')}</p>
 ${related.length?'<h4 class="wide">Related experiments</h4><div class="tags">'+related.map(s=>`<a href="#study/${s.id}" class="chip">${esc(s.title)} →</a>`).join('')+'</div>':''}`)
}
function search(){
 dialog('Search notebook','<input id="searchBox" type="search" placeholder="Experiment, job ID, definition or test…" aria-label="Find anything"><div id="hits"></div>');
 const box=$('#searchBox');
 const fill=()=>{
 const q=box.value.toLowerCase().trim(), rows=[...sorted.map(s=>[s.title,'Experiment · '+shortDate(s.date),indexText(s),'href="#study/'+s.id+'"']),
 ...D.plans.map(p=>[p.title,'Future test',p.why+' '+p.rival,'href="#plan/'+p.id+'"']),
 ...D.terms.map(t=>[t.name,'Definition · '+t.category,t.summary+' '+t.body,'data-term="'+t.id+'"'])];
 const found=rows.filter(r=>r.slice(0,3).join(' ').toLowerCase().includes(q)).sort((a,b)=>Number(b[0].toLowerCase().includes(q))-Number(a[0].toLowerCase().includes(q)));
 $('#hits').innerHTML=found.slice(0,40).map(([name,label,,attr])=>{
 const el=attr.startsWith('href')?'a':'button';return `<${el} class="item" ${attr}><div><span class="sub">${esc(label)}</span><h4>${esc(name)}</h4></div><span class="arrow">→</span></${el}>`
 }).join('')||'<p class="empty">Nothing found. Try “reader” or “editor”.</p>'
 };
 box.oninput=fill;box.onkeydown=e=>{if(e.key==='Enter')$('#hits .item')?.click()};box.focus();fill()
}

const measures={strict:'Valid route',exact:'Exact match',available:'Available',ms:'ms / puzzle'};
const metricValue=(k,v)=>k==='ms'?val(v,2):pct(v);
const expRows=(s,rows)=>rows.map(r=>({study:s.id,date:s.date,metric:s.metric,...r}));
function results(s){
 const columns=Object.keys(measures).filter(k=>s.rows.some(r=>r[k]!=null));
 const state={key:'',direction:-1,metric:s.metric,open:null};
 const vs=k=>s.rows.map(r=>r[k]).filter(Number.isFinite);
 const rival=named(s,s.primary[1]);
 function draw(){
  const {key,direction,metric,open}=state;
  const rows=s.rows.slice();
  if(key)rows.sort((a,b)=>a[key]==null?1:b[key]==null?-1:direction*(key==='name'?a.name.localeCompare(b.name):a[key]-b[key]));
  const header=(k,label)=>`<th scope="col" aria-sort="${key===k?(direction>0?'ascending':'descending'):'none'}"><button data-sort="${k}">${label} ${k===key?(direction>0?'↑':'↓'):'↕'}</button></th>`;
  const min=Math.max(0,Math.floor(Math.min(...vs(metric))-.1)),max=metric==='ms'?Math.ceil(Math.max(...vs(metric))+.1):100;
  const pos=x=>100*(x-min)/(max-min);
  const bar=r=>r[metric]==null?'—':`<div class="bar" title="${measures[metric]} · ${metricValue(metric,r[metric])}"><b style="width:${pos(r[metric])}%"></b>${rival[metric]==null?'':`<i style="left:${pos(rival[metric])}%"></i>`}</div>`;
  $('#evalTable').innerHTML=`<div class="scroll"><table aria-label="Evaluation by method"><thead><tr>${header('name','Method')}${columns.map(k=>header(k,measures[k])).join('')}<th>${measures[metric]}<div class="barlabel"><span>${min}</span><span>${max}${metric==='ms'?' ms':'%'}</span></div></th></tr></thead>
  <tbody>${rows.map(r=>{
   const expanded=open===r.id;
   const body=`<tr class="pick ${expanded?'picked':''}" data-row="${r.id}"><td><button class="method" aria-expanded="${expanded}"><span>${expanded?'−':'+'}</span><span>${esc(r.name)}</span></button></td>
   ${columns.map(k=>`<td class="num ${r[k]===(k==='ms'?Math.min:Math.max)(...vs(k))?'best':''}">${metricValue(k,r[k])}</td>`).join('')}<td>${bar(r)}</td></tr>`;
   if(!expanded)return body;
   const pairs=s.comparisons.filter(c=>c.a===r.id||c.b===r.id);
   return body+`<tr class="more"><td colspan="${columns.length+2}"><div class="bodycols"><div><h4>${esc(r.name)}</h4><p>${esc(r.detail)}</p></div><div><h4>${measures[s.metric]}</h4><p>${r.count!=null&&r.total?num(r.count)+' / '+num(r.total)+' · ':''}${pct(r[s.metric])}${r.seeds?.length?'<br>Individual results · '+r.seeds.map(pct).join(' · '):''}</p></div></div>
   ${kv(r.extra||{})}<div class="subrow"><a class="text" href="#study/${s.id}/row/${r.id}">Link to this method ↗</a></div>${pairs.length?`<div class="subrow">Paired results ${pairs.map(c=>`<button class="chip" data-pair="${s.comparisons.indexOf(c)}">${signed(c.a===r.id?c.delta:-c.delta)} pp vs ${esc(named(s,c.a===r.id?c.b:c.a).name)} ↓</button>`).join('')}</div>`:''}</td></tr>`
  }).join('')}</tbody></table></div>
  <div class="tabfoot">Bars span ${min}–${max}${metric==='ms'?' ms':'%'}. ${rival[metric]==null?'':'The orange line marks '+esc(rival.name)+'. '}Green numbers mark the best observed value in each column. A dash means no comparable measurement.</div>`;
  $$('[data-row]').forEach(n=>n.onclick=()=>{const id=n.dataset.row;state.open=open===id?null:id;draw();$$('[data-row]').find(x=>x.dataset.row===id).querySelector('button').focus({preventScroll:true})});
  $$('[data-sort]').forEach(n=>n.onclick=()=>{state.key=n.dataset.sort;state.direction=state.key===key?-direction:['ms','name'].includes(state.key)?1:-1;draw();$('[data-sort="'+state.key+'"]').focus({preventScroll:true})})
 }
 $('#metric').innerHTML=options(columns.map(k=>[k,measures[k]]),s.metric);
 $('#metric').onchange=e=>{state.metric=e.target.value;draw()};
 $('#evalCsv').onclick=()=>csv(s.id+'-evaluation',expRows(s,s.rows));draw();
 const pairbox=$('#pairs');
 pairbox.innerHTML=`<div class="scroll"><table aria-label="Matched comparisons"><thead><tr><th>Method / comparator</th><th>Δ pp</th><th>Interval in pp</th><th>Gains</th><th>Losses</th></tr></thead><tbody>
 ${s.comparisons.map((c,i)=>`<tr class="pick" data-contrast="${i}"><td><button class="method" aria-expanded="false"><span>+</span><span>${esc(named(s,c.a).name)}<small class="sub" style="display:block">vs ${esc(named(s,c.b).name)}${c.exploratory?' · Exploratory':''}</small></span></button></td>
 <td class="num ${effect(c)}">${signed(c.delta)}</td><td class="num">${c.low==null?'—':ci(c)}</td><td class="num">${num(c.wins)}</td><td class="num">${num(c.losses)}</td></tr>
 <tr class="more" hidden><td colspan="5"><p>${esc(c.detail)}${c.conditional?` Among cases where the first four attempts failed, the difference was ${signed(c.conditional.change_pp)} pp, ${ci({low:c.conditional.low_pp,high:c.conditional.high_pp})}.`:''} <a class="text" href="#study/${s.id}/pair/${i}">Link to this comparison ↗</a>${c.seeds?.length?'<br>Changes by fit in pp · '+c.seeds.map(signed).join(' · '):''}</p></td></tr>`).join('')}</tbody></table></div>
 <div class="tabfoot">Gains and losses are paired decisions. Several fits can see the same puzzle. Intervals describe uncertainty for the recorded comparison. A dash means the report provides no interval or count.</div>`;
 const openPair=(i,always)=>{
  const el=$('[data-contrast="'+i+'"]'),expanded=always||el.nextElementSibling.hidden;
  el.nextElementSibling.hidden=!expanded;el.classList.toggle('picked',expanded);
  el.querySelector('button').setAttribute('aria-expanded',String(expanded));el.querySelector('span').textContent=expanded?'−':'+';
  if(always){el.scrollIntoView({block:'center'});el.querySelector('button').focus({preventScroll:true})}
 };
 $$('[data-contrast]').forEach(n=>n.onclick=()=>openPair(n.dataset.contrast,false));
 $('#evalTable').addEventListener('click',e=>{const el=e.target.closest('[data-pair]');if(el)openPair(el.dataset.pair,true)});
 $('#pairsCsv').onclick=()=>csv(s.id+'-comparisons',expRows(s,s.comparisons.map(c=>({...c,method:named(s,c.a).name,control:named(s,c.b).name}))))
}


let chartResize;
function chartsFor(s){
 const charts=D.training[s.id],select=$('#curve');
 const palette=['#116d59','#bd5532','#2b61a2','#9262b6','#b68818','#108998','#9b486b','#3e5234'];
 select.innerHTML=options(charts.map((c,i)=>[i,c.title]),0);
 function fill(){
  const c=charts[select.selectedIndex], hidden=new Set();
  const steps=[...new Set(c.lines.flatMap(l=>l.points.map(p=>p[0])))].sort((a,b)=>a-b);
  const data=c.lines.map((l,i)=>({...l,color:palette[i%palette.length],byX:new Map(l.points),idx:i}));
  $('#chartContainer').innerHTML=`<p>${esc(c.description)}</p><div class="legend"></div>
  <div class="wide sub">${esc(c.y)} ${c.x==='L2 penalty'?'· logarithmic penalty axis':''}</div>
  <div class="chart"></div><input aria-label="Inspect ${esc(c.x)}" id="step" class="chart-range" type="range" min="0" max="${steps.length-1}" value="${steps.length-1}">
  <div class="sub">Move over the lines or use the slider to inspect recorded values. A dash marks an unrecorded step. Select a series above to hide it.</div>
  <div class="readout" id="values"></div><p class="gap muted">${esc(c.note)}</p>
  <details><summary>Training records</summary>${data.map(l=>sourceRow(l.name,l.source)).join('')}</details>`;
  const chart=$('.chart'),slider=$('#step');
  const paint=()=>{
   const lines=data.filter(l=>!hidden.has(l.idx));
   $('.legend').innerHTML=data.map(l=>`<button data-line="${l.idx}" class="${hidden.has(l.idx)?'off':''}" aria-pressed="${!hidden.has(l.idx)}"><i style="background:${l.color}"></i>${esc(l.name)}</button>`).join('');
   $$('[data-line]').forEach(n=>n.onclick=()=>{
    const i=+n.dataset.line;
    if(hidden.has(i))hidden.delete(i);else if(lines.length>1)hidden.add(i);else hidden.clear();
    paint();$('[data-line="'+i+'"]').focus({preventScroll:true})
   });
   const W=Math.max(235,Math.floor(chart.clientWidth)),H=W<600?220:280;
   const L=53,R=W-20,U=15,B=H-29;
   const ys=lines.flatMap(l=>l.points.map(p=>p[1]));
   const lo=Math.min(...ys),hi=Math.max(...ys);
   const step0=(hi-lo||Math.max(1,hi*.1))/4;
   const unit=10**Math.floor(Math.log10(step0));
   const gap=[1,2,2.5,5,10].find(v=>v*unit>=step0)*unit;
   const y0=Math.floor(lo/gap)*gap,top=Math.ceil(hi/gap)*gap;
   const y1=top===y0?top+gap:top;
   const fy=v=>B-(v-y0)*(B-U)/(y1-y0);
   const project=c.x==='L2 penalty'?Math.log2:x=>x;
   const xa=project(steps[0]),xb=project(steps.at(-1)),fx=v=>L+(R-L)*(project(v)-xa)/(xb-xa||1);
   const ticks=Array.from({length:Math.round((y1-y0)/gap)+1},(_,i)=>y0+i*gap);
   const count=Math.min(steps.length,Math.max(3,Math.floor((R-L)/90)));
   const xTicks=Array.from({length:count},(_,i)=>steps[Math.round(i*(steps.length-1)/(count-1||1))]);
   chart.innerHTML=`<svg role="img" aria-label="${esc(c.title+', '+c.y+' by '+c.x)}" viewBox="0 0 ${W} ${H}">
    ${ticks.map(y=>`<path stroke="#dee6e0" d="M${L} ${fy(y)}H${R}"/><text x="${L-9}" y="${fy(y)+4}" text-anchor="end">${+y.toFixed(5)}</text>`).join('')}
    ${xTicks.map(x=>`<text x="${fx(x)}" y="${H-6}" text-anchor="middle">${num(x)}</text>`).join('')}
    ${lines.map(l=>`<polyline class="line" stroke="${l.color}" points="${l.points.map(([x,y])=>val(fx(x),2)+','+val(fy(y),2)).join(' ')}"/>${l.points.length<=16?l.points.map(([x,y])=>`<circle cx="${fx(x)}" cy="${fy(y)}" r="3" fill="${l.color}"/>`).join(''):''}`).join('')}
    <g id="cursor"></g></svg>`;
   function inspect(i){
    const t=steps[i];slider.value=i;slider.setAttribute('aria-valuetext',c.x+' '+t);
    $('#cursor').innerHTML=`<path stroke="#4d6d66" stroke-dasharray="4,3" d="M${fx(t)} ${U}V${B}"/>`+lines.filter(l=>l.byX.has(t)).map(l=>`<circle cx="${fx(t)}" cy="${fy(l.byX.get(t))}" r="4.3" fill="${l.color}" stroke="white" stroke-width="1.5"/>`).join('');
    $('#values').innerHTML=`<b>${esc(c.x)} · ${num(t)}</b>`+lines.map(l=>`<span>${esc(l.name)} <b style="color:${l.color}">${l.byX.has(t)?Number(l.byX.get(t).toFixed(5)):'—'}</b></span>`).join('')
   }
   slider.oninput=()=>inspect(+slider.value);
   chart.onpointermove=chart.onpointerdown=e=>{
    const rect=chart.getBoundingClientRect(),at=(e.clientX-rect.left)*W/rect.width;
    inspect(steps.reduce((i,x,j)=>Math.abs(fx(x)-at)<Math.abs(fx(steps[i])-at)?j:i,0))
   };
   inspect(+slider.value)
  };
  paint();chartResize?.disconnect();let width=chart.clientWidth;
  chartResize=new ResizeObserver(()=>{if(width!==chart.clientWidth){width=chart.clientWidth;paint()}});
  chartResize.observe(chart);
  $('#curveCsv').onclick=()=>csv(s.id+'-training-'+(select.selectedIndex+1),data.flatMap(l=>l.points.map(([x,y])=>({series:l.name,job:l.job,[c.x]:x,[c.y]:y,source:l.source}))))
 }
 select.onchange=fill;fill()
}
function sourceRow(name,path){
 const hash=D.hashes[path]||'';
 return `<div class="src">${href(path,name)}<span class="meta">${esc(path)}</span><code class="hash" title="SHA-256 · ${hash}">${hash.slice(0,12)}</code></div>`
}
const duration=sec=>[Math.floor(sec/3600),Math.floor(sec/60)%60,sec%60].map(n=>String(n).padStart(2,'0')).join(':');
function runs(jobs){
 return `<div class="scroll"><table aria-label="Isambard jobs"><thead><tr><th>Job ID</th><th>Experiment</th><th>State</th><th>Elapsed</th><th>Limit</th><th>Start · UTC</th><th>End · UTC</th></tr></thead>
 <tbody>${jobs.map(j=>`<tr><td class="num">${href(j.source,j.id)}</td><td class="break" title="${esc(j.name)}">${esc(j.name)}</td><td>${esc(j.state)}</td>
 <td class="num">${duration(j.seconds)}</td><td class="num">${duration(j.limit*60)}</td><td class="num">${esc(j.start.replace('T',' '))}</td><td class="num">${esc(j.end.replace('T',' '))}</td></tr>`).join('')}</tbody></table></div>`
}
function jobs(){
 const t=D.totals;
 content.innerHTML=breadcrumb('main','Main results','Isambard')+intro('Compute ledger','Isambard runs','Decision campaign from 20 December. Snapshot taken '+timeLabel+'. Each job uses one GPU. Times come from Slurm. For active jobs the end time may be a reservation limit.',`<button class="quiet" id="jobsCsv">Export CSV ↓</button>`)+
 `<div class="card pad">${kv({'Recorded jobs':t.job_count,'Completed':t.completed,'Active at snapshot':t.active.length,'Failed':t.failed.length,'Peak simultaneous':t.peak_running,'Elapsed GPU hours':val(t.elapsed_gpu_seconds/3600,2)})}</div>
 <div class="filter wide" style="margin-top:24px"><input id="jobquery" type="search" aria-label="Search jobs" placeholder="Job ID, experiment or state…"><select id="jobstate" aria-label="Run state">${options([['','All states'],...[...new Set(D.jobs.map(j=>j.state))].map(k=>[k,k])],'')}</select></div>
 <div id="runs" class="card"></div>
 <details class="panel"><summary>Earlier reader study · ${D.prior.length} jobs outside the totals above</summary>${runs(D.prior)}</details>`;
 function filterJobs(){
  const q=$('#jobquery').value.toLowerCase(),state=$('#jobstate').value;
  const js=D.jobs.filter(j=>(!state||j.state===state)&&[j.id,j.name,j.state,j.project].join(' ').toLowerCase().includes(q));
  $('#runs').innerHTML=js.length?runs(js):'<div class="empty">No matching jobs.</div>';
  $('#jobsCsv').onclick=()=>csv('run-ledger',js);$('#jobsCsv').disabled=!js.length
 }
 $('#jobquery').oninput=filterJobs;$('#jobstate').onchange=filterJobs;filterJobs()
}


function study(id){
 const s=S[id];if(!s){log();return}
 const c=mainpair(s),hasData=!!c,curves=D.training[id]||[];
 const card=(label,x,small,colour='')=>`<div><div class="caption">${esc(label)}</div><div class="val ${colour}">${x}</div><div class="sub">${esc(small)}</div></div>`;
 const a=c&&named(s,c.a),b=c&&named(s,c.b);
 const terms=s.terms;
 const studyJobs=[...D.jobs,...D.prior].filter(j=>s.jobs.includes(j.id));
 const nav=[['design','Design'],...(hasData?[['eval','Evaluation'],['comparisons','Paired results']]:[]),['training','Training'],['evidence','Sources & runs']];
 content.innerHTML=breadcrumb('log','By date',shortDate(s.date))+
 `<div class="study"><div class="intro"><div class="studyTitle"><div class="flex"><div class="kicker">${s.task} · ${shortDate(s.date)}</div>${tag(s.status)}</div>
 <h1>${esc(s.title)}</h1><p class="question">${esc(s.question)}</p></div><a href="#main" class="quiet">Main results ↗</a></div>
 <section class="card pad"><p class="finding">${esc(s.finding)}</p>
 ${hasData?`<div class="scoreboard">${card(a.name,pct(a[s.metric]),measures[s.metric])}${card(b.name,pct(b[s.metric]),'Control')}${card('Change',signed(c.delta)+' pp',ci(c),effect(c))}${card('Generated '+(s.task==='Maze'?'mazes':'puzzles'),num(s.n),c.wins!=null&&c.losses!=null?num(c.wins)+' gains · '+num(c.losses)+' losses':'Paired evaluation')}</div>`:''}</section>
 ${s.id==='frontier'&&hasData?efficiencyCriteria(s,c):''}
 ${s.id==='hints'&&hasData?hintSummary(s):''}
 <div class="sectionnav">${nav.map(([key,name])=>`<button data-jump="${key}">${name} ↓</button>`).join('')}</div>
 <section id="design"><div class="card pad"><div class="bodycols">
 <div><h3>What changed</h3><p>${esc(s.change)}</p></div><div><h3>How we tested it</h3><p>${esc(s.protocol)}</p></div></div>
 <div class="wide sub" style="margin-bottom:8px">Open a definition or training schedule</div>${chips(terms.slice(0,8))}<details class="otherTerms"><summary>More definitions and metrics</summary>${chips(terms.slice(8))}</details></div></section>
 ${hasData?`<section id="eval">${head('Evaluation','Select a row for its settings, measurements and comparisons.',`<div class="flex"><label class="sub">Bars <select id="metric"></select></label><button class="quiet" id="evalCsv">CSV ↓</button></div>`)}
 <div class="card" id="evalTable"></div><div id="timing"></div>${failureBreakdown(s)}<div class="dual wide"><div class="callout"><h4>What we learned</h4><p>${esc(s.analysis)}</p></div><div class="callout warn"><h4>Limits of this result</h4><p>${esc(s.caveat)}</p></div></div></section>
 <section id="comparisons">${head('Paired comparisons',measures[s.metric]+' · First method minus the comparator. Select a row for details.',`<button class="quiet" id="pairsCsv">CSV ↓</button>`)}
 <div class="card" id="pairs"></div></section>`:`<div class="callout warn wide">${esc(s.caveat)}</div>`}
 <section id="training">${head('Training',curves.length?'Recorded curves and development checks':'Training setup',curves.length?`<button class="quiet" id="curveCsv">Curve CSV ↓</button>`:'')}
 <div class="card pad"><p>${esc(s.training)}</p>${trainingNotes[s.id]?`<div class="callout gap"><b>Reading the curves</b><p>${esc(trainingNotes[s.id])}</p></div>`:''}
 ${curves.length?`<div class="gap"><select class="chartselect" id="curve" aria-label="Training chart"></select></div><div id="chartContainer"></div>`:''}</div></section>
 <section id="evidence">${head('Evidence & runs','Links open the research branch. The short code identifies the source file at build time.',`<a class="text" href="#jobs">Run ledger →</a>`)}
 <details class="panel" open><summary>Source files · ${Object.keys(s.sources).length}</summary>${Object.entries(s.sources).map(([k,p])=>sourceRow(k,p)).join('')}</details>
 ${studyJobs.length?`<details class="panel"><summary>Related Isambard jobs · ${studyJobs.length}</summary>${runs(studyJobs)}</details>`:''}</section>
 <div class="spread gap"><a class="text" href="#log">← All experiments</a><button class="text" data-jump="content">Back to top ↑</button></div></div>`;
 if(hasData){results(s);timingChart(s)}if(curves.length)chartsFor(s)
}
function render(){
 modal.close();chartResize?.disconnect();
 const [route,id,section,ref]=location.hash.slice(1).split('/');
 const routes={main:home,log,study,reference,plan,jobs};
 const page=Object.hasOwn(routes,route)?route:'main',tab=page==='study'?'log':page;
 $$('nav a').forEach(n=>{const active=n.hash==='#'+tab;n.classList.toggle('active',active);if(active)n.setAttribute('aria-current','page');else n.removeAttribute('aria-current')});
 window.scrollTo(0,0);routes[page](id);
 if(page==='study'&&S[id]&&section){
  const node=section==='row'?$$('[data-row]').find(n=>n.dataset.row===ref):section==='pair'?$$('[data-contrast]').find(n=>n.dataset.contrast===ref):null;
  if(node){node.querySelector('button').click();node.scrollIntoView({block:'start'})}
  else if(['eval','design','training','comparisons','evidence'].includes(section))document.getElementById(section)?.scrollIntoView()
 }
 document.title=($('h1')?.textContent||'Results')+' · Parallel Hypotheses';
 content.focus({preventScroll:true})
}
document.addEventListener('click',e=>{
 const button=e.target.closest('button,a');
 if(e.target===modal){modal.close();return}
 if(!button)return;
 if(button.matches('a')&&modal.open)modal.close();
 if(button.matches('.skip')){e.preventDefault();content.focus();return}
 const d=button.dataset;
 if('latest' in d)Object.keys(filter).forEach(k=>filter[k]='');
 if(d.term)term(d.term);
 if(d.jump)document.getElementById(d.jump)?.scrollIntoView();
 if(d.pick){
  focus=d.pick;updateFocus();
  if(innerWidth<=850)$('#focus').scrollIntoView({block:'nearest'})
 }
 if(d.home){homeTab=d.home;home();$('[data-home="'+d.home+'"]').focus({preventScroll:true})}
 if(d.reset==='log'){Object.keys(filter).forEach(k=>filter[k]='');log()}
 if(d.reset==='ref')reference();
 if(button.matches('a[href^="#"]')&&button.hash===location.hash){e.preventDefault();render()}
});
$('#find').onclick=search;
document.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();search()}});
$('#print').onclick=()=>window.print();
$('#alljson').onclick=()=>download('parallel-hypotheses-'+D.stamp.slice(0,10)+'.json',JSON.stringify(D,null,2),'application/json');
$('#stamp').textContent='Snapshot · '+timeLabel+' · Internal evaluations';
for(const [id,path] of [['paper','experiments/submission/paper.pdf'],['book','docs/parallel_hypotheses/notebook.pdf']]){
 const el=$('#'+id);el.href=D.base+path;el.target='_blank';el.rel='noopener'
}
window.addEventListener('hashchange',render);


const trainingNotes={
 editor:'The paired model finished with lower loss in both fits. On the difficult development cases, private editors produced more solutions in both fits. The training objective and the number of rescued searches reward different things.',
 budget:'At 16,000 updates all four fits finished with lower training loss. In development the private editors found 65 and 52 new solutions on hard cases, up from 51 and 40. The ordinary sample changed little because the original attempts already solved most mazes.',
 hints:'On the reserved failures the paired model added 39 and 32 net solutions. The private model added 30 and 31. A single earlier history added 25 and 52. The ranking depends on the fit, so the fresh test matters.',
 initial:'The two-history model ended with two fewer solved layouts for fit 17 and one fewer for fit 53 on the ordinary development set. The loss measures a training objective, while the last curve asks if the returned answer improves.',
 reader:'The joint reader finished with lower training loss in all four fits. On the development panels the individual reader finished with zero selection errors in all four. That leaves very little room for sharing to help the reader.',
 ablations:'The energy-free reader ended with zero missed solutions in all four development fits. The patch reader missed four, zero, one and one. These counts measure selection only, conditional on a correct candidate being available.',
 allocation:'Each point is a separate regularization setting. The two charts ask how well the forecasts predict errors and rescues on held-out folds. Only the live evaluation measures success after allocating the extra steps.'
};
function hintSummary(s){
 const p=s.comparisons.find(c=>c.a==='single'&&c.b==='private');
 if(!p)return '';
 const counts=['fixed_0','private','single','paired'];
 const q=s.comparisons.find(c=>c.a==='parallel_private'&&c.b==='simultaneous');
 return `<details open class="panel"><summary>What helped when the first four attempts failed?</summary>
 <div class="pad"><p>Four attempts try again. A new worker can solve on its own or receive a temporary hint at steps 7–18. We compare four ways of producing its next answer.</p>
 <div class="gap">${counts.map(k=>{
  const r=named(s,k),correct=r.extra['Recovered after those failures'],total=r.extra['First four failed'];
  return `<a href="#study/hints/row/${k}" class="stepRow recover"><span>${k==='fixed_0'?'Four ordinary retries':esc(r.name)}</span><div class="bar"><b style="width:${100*correct/total}%"></b></div><b>${num(correct)} / ${num(total)}</b><span>›</span></a>`
 }).join('')}</div>
 <div class="callout warn"><b>Exploratory · One earlier attempt looks worth testing again</b>
 <p>The one-history worker reached <b>${pct(named(s,'single').strict)}</b> overall. Against the private worker it gained ${num(p.wins)} decisions and lost ${num(p.losses)}. The change was ${signed(p.delta)} pp, ${ci(p)}. We chose this comparison after reading the primary result. The two fits improved by ${p.seeds.map(signed).join(' and ')} points.</p>
 <p>Every one-history worker used the second hint. Its locations and values could still vary. We need to check whether the earlier history actually helped. <a class="text" href="#plan/verifyhint">See the replication plan →</a></p></div>
 <p class="gap">The private variant can run all eight attempts together. With matched parallel starts it improved by <a class="text" href="#study/hints/pair/${s.comparisons.indexOf(q)}">${signed(q.delta)} points</a> at ${val(named(s,'parallel_private').ms,2)} versus ${val(named(s,'simultaneous').ms,2)} ms per maze. These parallel runs use a separate set of draws.</p>
 </div></details>`
}
function efficiencyCriteria(s,c){
 const method=named(s,c.a),full=named(s,c.b);
 const work=method.extra['Solver updates per maze']/full.extra['Solver updates per maze'];
 return `<details open class="panel"><summary>How the efficiency test works</summary>
 <div class="pad"><p>For 11 mazes we stop after 42 steps. The other five continue to 168 steps. Three conditions were fixed before testing.</p>
 <div class="mini criteria"><div><b>${signed(c.low)} pp</b><span>Lower 95% limit · must exceed −0.10 pp</span></div>
 <div><b>${val(100*work,2)}%</b><span>Share of full solver work · at most 50%</span></div><div><b>1.707× &amp; 1.759×</b><span>Throughput · at least 1.5× for each fit</span></div></div>
 <p>${val(method.ms,2)} vs ${val(full.ms,2)} milliseconds per maze. Relative to stopping everyone early, extra depth repaired 681 decisions and spoiled six. The difference from running every maze to full depth was one fewer correct decision in 65,536.</p>
 <p class="gap sub">Higher accuracy than 16 or 18 short attempts survived adjustment for the three secondary comparisons. The comparison with a simpler error predictor did not. The table shows adjusted intervals for these three tests. Select a row to see its unadjusted interval.</p></div></details>`
}
function highlights(){
 const s=S.baseline,t=S.budget;
 const rows=['released_terminal','continued_terminal','continued_archive','continued_mode','continued_full'];
 const r=named(t,'private_16000'),ctrl=named(t,'width8'),pair=t.comparisons.find(c=>c.a===r.id&&c.b===ctrl.id);
 const comparison=`<div class="card pad"><div class="kicker">Maze · Secondary comparison</div><h3 class="gap">What does the editor add?</h3>
 <p>After eight ordinary attempts, four workers each revise one answer using their own earlier predictions. All eight originals remain eligible.</p>
 <div class="mini"><div><b>${pct(ctrl.strict)}</b><span>Eight originals</span></div><b>→</b><div><b>${pct(r.strict)}</b><span>With revision</span></div></div>
 <p class="sub">${num(pair.wins)} gains, ${num(pair.losses)} losses · ${signed(pair.delta)} pp<br>${ci(pair)}</p>
 <p class="gap">The private and paired editors tied. The extra drafts helped. We still need evidence that exchanging histories adds value.</p>
 <a href="#study/budget/pair/${t.comparisons.indexOf(pair)}" class="text">Inspect the matched comparison →</a></div>`;
 return head('Two results to keep in view','These experiments use different mazes. Interpret each result against its own controls.')+
 `<div class="dual"><section class="card pad"><div class="kicker">Maze · Retrospective comparison</div><h3 class="gap">Where does 98.625% come from?</h3>
 <p>That is our full-depth system. Here are five ways to solve the same 8,192 mazes with eight attempts of 168 steps each.</p>
 <div class="gap">${rows.map((key,i)=>{
  const v=named(s,key),description=['Released EBR · final answers','Continued EBR · final answers','Continued · energy on 24 grids','Continued · most frequent grid','Continued · our trained reader'][i];
  return `<a class="stepRow" href="#study/baseline/row/${key}"><span>${description}</span><b>${pct(v.strict)}</b><span class="text">›</span></a>`
 }).join('')}</div>
 <p class="sub">The last three methods choose from identical grids. The original full-depth run averaged 171.64 ms per maze. The replay measured ${val(named(s,'continued_full').ms,2)} ms.</p></section>${comparison}</div>`
}
function failureBreakdown(s){
 const rows=s.rows.filter(r=>Number.isFinite(r.available)&&r.total&&r.count!=null);
 if(!rows.length)return '';
 const counts=rows.map(r=>Math.round(r.total*r.available/100));
 if(rows.some((r,i)=>Math.abs(r.total*r.available/100-counts[i])>.001))return '';
 const max=Math.max(1,...rows.map(r=>100*(r.total-r.count)/r.total));
 return `<details class="panel"><summary>Where do errors come from?</summary>
 <div class="pad"><p>Each failed decision falls into one of two groups. A better reader can help only when it has a correct answer to choose.</p>
 <div class="gap flex sub"><span><i class="swatch missing"></i>No solution proposed</span><span><i class="swatch missed"></i>Solution overlooked</span>${chip('availability')}</div>
 <div class="scroll"><table aria-label="Failure attribution"><thead><tr><th>Method</th><th>No solution</th><th>Overlooked</th><th>Decisions</th><th>Error rate · 0 to ${val(max,2)}%</th></tr></thead><tbody>
 ${rows.map((r,i)=>{
  const a=r.total-counts[i],b=counts[i]-r.count;
  return `<tr><td>${esc(r.name)}</td><td class="num">${num(a)}</td><td class="num">${num(b)}</td><td class="num">${num(r.total)}</td>
  <td><div class="lossbar" title="${pct(100*(a+b)/r.total)}"><i class="missing" style="width:${1e4*a/r.total/max}%"></i><i class="missed" style="width:${1e4*b/r.total/max}%"></i></div></td></tr>`
 }).join('')}</tbody></table></div><p class="sub gap">Counts use the recorded decisions for each method. Decision totals can vary across rows when one comparison includes more reader fits. Bars divide each count by its own total.</p></div></details>`
}


function timingChart(s){
 const rows=s.rows.filter(r=>Number.isFinite(r.ms)&&Number.isFinite(r[s.metric]));
 if(rows.length<2)return;
 const x=rows.map(r=>r.ms),y=rows.map(r=>r[s.metric]);
 const x0=Math.min(...x),x1=Math.max(...x),y0=Math.min(...y),y1=Math.max(...y);
 const pos=(v,min,max)=>5+90*(v-min)/(max-min||1);
 const point=(r,i)=>`<button class="point" data-point="${i}" style="left:${pos(x[i],x0,x1)}%;bottom:${pos(y[i],y0,y1)}%" title="${esc(r.name)} · ${val(r.ms,2)} ms · ${pct(r[s.metric])}" aria-label="${esc(r.name)}">${i+1}</button>`;
 const ref=rows.findIndex(r=>r.id===s.primary[0]);
 $('#timing').innerHTML=`<details class="panel"><summary>How does solve rate change with runtime?</summary><div class="pad"><p>Higher points solve more puzzles. Points toward the left are faster. Select a method from the chart or its key.</p>
 <div class="trade"><div>
 <div class="sub">${measures[s.metric]} ↑</div>
 <div class="plane">${[0,.25,.5,.75,1].map(f=>`<span class="gridline" style="bottom:${5+90*f}%"><span>${val(y0+(y1-y0)*f,2)}%</span></span>`).join('')}
 ${[0,.5,1].map(f=>`<span class="axislabel" style="left:${5+90*f}%">${val(x0+f*(x1-x0),2)}</span>`).join('')}
 ${rows.map(point).join('')}</div>
 <div class="sub right">Milliseconds per puzzle →</div></div>
 <div class="key">${rows.map((r,i)=>`<button data-point="${i}"><b>${i+1}</b> ${esc(r.name)}</button>`).join('')}</div></div>
 <div class="readout" id="timeread" aria-live="polite"></div><p class="sub gap">Only methods with comparable end-to-end measurements appear here. The axes zoom in on observed values. Some points overlap. Small timing differences may reflect run-to-run variation.</p></div></details>`;
 const pick=i=>{
  const r=rows[i];
  $$('[data-point]').forEach(n=>{const on=+n.dataset.point===i;n.classList.toggle('chosen',on);n.setAttribute('aria-pressed',String(on))});
  $('#timeread').innerHTML=`<b>${esc(r.name)}</b> <span>${pct(r[s.metric])} · ${val(r.ms,3)} ms per puzzle</span><a class="text" href="#study/${s.id}/row/${r.id}">Inspect method ↑</a>`
 };
 $$('[data-point]').forEach(n=>n.onclick=()=>pick(+n.dataset.point));pick(Math.max(ref,0))
}
render();
