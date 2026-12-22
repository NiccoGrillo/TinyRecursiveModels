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
const statusLink=()=>`<a href="#jobs" class="status flex"><i class="dot"></i>Earlier campaign · ${D.totals.completed} completed${D.totals.active.length?' · '+D.totals.active.length+' active':''} ↗</a>`;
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
function item(s){return `<a class="item" href="#study/${s.id}">${mark(s.task)}<div><span class="sub">${shortDate(s.date)} · ${s.task} · ${s.model}</span><h4>${esc(s.guide.title)}</h4></div><span class="arrow">→</span></a>`}
let focus='frontier',homeTab='core';
const taskMeasure=s=>s.task==='Maze'?'Valid shortest route':'Exact board';
const group=s=>num(s.n)+(s.task==='Maze'?' mazes':' puzzles');
const namePair=(s,c)=>`${esc(s.guide.reference)} · ${pct(named(s,c.b)[s.metric])} → ${esc(s.guide.test)} · ${pct(named(s,c.a)[s.metric])}`;
const contrastTitle={mixed:'Which solver weights?',budget:'Editor training length',editor:'Sharing predictions',baseline:'Full-depth selection',reader:'Early selection',frontier:'Selective depth',allocation:'Allocating extra steps',depth:'Low-score priority',ablations:'Spatial information',transfer:'Transferring the reader',initial:'Starting states',hints:'Temporary input hints',sudoku:'Choosing a blank',sudokureader:'Choosing a board'};
function officialLinks(){
 const results=D.official.groups.filter(g=>g.id!=='history'&&g.rows[0].exact!=null);
 if(!results.length)return '';
 return `<section class="officialLinks"><h3>Full test sets · ${shortDate(D.official.checked)}</h3>
 <p class="sub">Highest exact score in each evaluation. The scoreboard gives the training setup, all baselines and costs. Public test data have been examined in earlier research.</p>
 <div>${results.map(g=>{
  const best=g.rows.reduce((x,y)=>x.exact>=y.exact?x:y);
  const base=named(g,g.reference);
  return `<a class="compactLink" href="#scoreboard/${best.id}"><span class="kicker">${esc(g.dataset)} · ${num(g.n)} puzzles</span><strong>${esc(best.name)} →</strong><span>${pct(best.exact)} exact · ${val(best.ms,2)} ms / puzzle</span><small>Baseline · ${esc(base.name)} · ${pct(base.exact)}</small></a>`
 }).join('')}</div></section>`
}
const N=D.normalized;
const C3=D.cooperative;
const c3name={linked:"Four histories",private:"Own history",single:"One history"};
const c3summary=()=>C3.jobs.length?C3.jobs.flatMap(j=>j.fits).filter(f=>f.final).length+' of 6 fits complete':'Protocol locked';

const sixArms={full:'C6 · seven histories',private:'Private gate',ungated:'Always apply'};
const sixJob=k=>C3.c6.jobs.filter(j=>j.arm===k).at(-1);
const sixMines=()=>[0,1,2,3].map(i=>sixJob('mine'+i));
const sixCount=k=>sixMines().reduce((n,j)=>n+((j.done||j.progress)?.[k]||0),0);
const sixLink=()=>`<a class="nLink" href="#cooperative/c6"><div><span class="kicker">C6 · Generated Maze · ${esc(C3.c6.checked.slice(0,16))} UTC</span><strong>When should a worker keep its own solution?</strong><span>Seven retained attempts · a learned gate at step six · three matched fits</span></div><div><b>90 private rescues · 80 with peers · 72 original</b><span>Development results →</span></div></a>`;
function sixTraining(arm){
 const j=sixJob(arm),r=j?.trace||[],p=r.at(-1),state=j?esc(j.state.toLowerCase()):'Awaiting submission';
 const lines={full:'Reads all seven histories. Learns the correction and its strength.',private:'Uses its own early predictions in all seven slots. Same training signal.',ungated:'Reads all seven histories. Applies its full correction without predicting a gate.'};
 const peak=Math.max(1,...r.map(v=>v.loss));
 return `<article class="card nCard"><div class="kicker">${j?'Job '+j.id+' · ':''}${state}</div><h3>${sixArms[arm]}</h3><p>${lines[arm]}</p>
 <p><b>${num(p?.step||0)} / 3,600</b> updates · ${val((j?.seconds||0)/60,1)} min</p>
 ${r.length>1?`<svg role="img" aria-label="Training objective by update" width="100%" viewBox="0 0 300 67"><path stroke="#dce4df" d="M4 4H296 M4 60H296"/><polyline stroke="#0b6d59" fill="none" stroke-width="1.7" points="${r.map(v=>(4+292*v.step/3600)+','+(60-55*v.loss/peak)).join(' ')}"/></svg><p class="sub">Last mean loss ${val(p.loss)} · ${num(p.unique)} distinct mazes seen</p>`:''}</article>`
}
function sixLateTraining(){
 if(!Object.keys(sixArms).every(k=>sixJob(k)?.state==='COMPLETED'))return '';
 const summaries=Object.keys(sixArms).map(k=>{
  const rows=sixJob(k).trace.filter(r=>r.step>2400),sum=f=>rows.reduce((n,r)=>n+r[f],0);
  return {visits:sum('misses'),hits:sum('keep'),net:sum('gains')-sum('losses'),closed:sum('keep_closed')+sum('need_closed'),keep:sum('keep_gate')/sum('keep'),need:sum('need_gate')/sum('need')}
 });
 const [full,own,always]=summaries;
 return `<div class="callout"><b>Did the gate learn when to intervene?</b>
 <p>During the final third of training (updates 2,401–3,600), the original EBR solved ${num(full.hits)} of ${num(full.visits)} difficult visits. Relative to that total, the net change was ${num(full.net)} for C6 with seven histories, ${num(own.net)} for the private gate and ${num(always.net)} for always applying the correction.</p>
 <p>C6 applied an average strength of ${val(full.keep,4)} when EBR would succeed and ${val(full.need,4)} when it would fail. It closed completely on ${num(full.closed)} of these visits. These averages show little separation. The development results above show the same pattern on unseen mazes.</p></div>`
}
function sixTable(){
 const arms=Object.keys(sixArms).filter(k=>sixJob(k)?.trace?.length);
 if(!arms.length)return '';
 const stop=Math.min(...arms.map(k=>sixJob(k).trace.at(-1).step));
 const rows=arms.map(k=>{
  const r=sixJob(k).trace.filter(p=>p.step<=stop),sum=f=>r.reduce((n,p)=>n+p[f],0);
  const mean=g=>sum(g)?val(sum(g+'_gate')/sum(g),3):'—';
  return `<tr><th>${sixArms[k]}</th><td>${num(sum('misses'))}</td><td>${num(sum('keep'))}</td><td>${num(sum('recoveries'))}</td><td>${num(sum('gains'))}</td><td>${num(sum('losses'))}</td><td>${num(sum('gains')-sum('losses'))}</td><td>${mean('keep')}</td><td>${mean('need')}</td></tr>`
 }).join('');
 return `<div class="nByline"><h3>Training only · updates 1–${num(stop)} for ${arms.length} logged fits</h3><button class="quiet" id="c6CSV">Training records ↓</button></div>
 <p>Each row counts the same visits so far, including repeated mazes. All seven earlier attempts failed on these visits. We compare the eighth attempt with an untouched EBR using identical noise. A gain creates a new answer. A loss destroys an existing one. The final two columns average the gate when the release succeeded or failed. Values closer to zero favor keeping its trajectory.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Fit</th><th>Visits</th><th>EBR solves</th><th>Worker solves</th><th>Gains</th><th>Losses</th><th>Net</th><th>Gate if solved</th><th>Gate if failed</th></tr></thead><tbody>${rows}</tbody></table></div>
 <p>Weights change throughout training. Counts reflect the logged batches only. Different loss terms also make the training curves unsuitable for ranking policies. Use the independent development set for that decision.</p>`
}

const sixLabels={release:'Original EBR',full:'C6 · seven histories',private:'Private gate',ungated:'Always apply',retry:'C3 retry',all_adapted:'Eight adapted',first4:'First four',single:'One repeated',endpoint:'Final only',hide:'Hide all'};
function sixComparison(key){
 const {results:r,contrasts:x}=C3.c6;
 const secondary=key.startsWith('vs-'),arm=key.replace('vs-','');
 const a=secondary?x.arms[arm].rescue:r.contrasts[arm].conditional_worker;
 const b=secondary?x.arms[arm].returned:r.contrasts[arm].returned;
 const show=p=>`${num(p.gains)} gains and ${num(p.losses)} losses on ${num(p.n)} mazes. Difference ${signed(p.change_pp)} percentage points (95% interval ${p.ci95_pp?.map(signed).join(' to ')||'unavailable'}).`;
 return `<b>${secondary?sixLabels[arm]+' minus original EBR':'C6 with seven histories minus '+sixLabels[arm]}</b>
 <p>${a?'Eighth attempt when the first seven failed · '+show(a):'Eight adapted starts use different initial attempts, so the rescue counts are incomparable.'}</p>
 <p>Final answer returned by the reader · ${show(b)}</p>
 <p>${key==='release'?'This was the first planned comparison. The rescue interval includes zero, so the study stopped at development.':'Exploratory comparison. The first planned comparison failed.'} Intervals use 50,000 paired resamples of whole mazes for one training seed. They do not account for trying several methods.</p>`
}
function sixResultRows(){
 const r=C3.c6.results;
 return Object.entries(sixLabels).map(([k,name])=>{
  const m=r.methods[k],t=r.timing[k];
  return {policy:name,opportunities:m.conditional_worker?.n,rescues:m.conditional_worker?.hits,
    eighth_pct:m.worker?.pct,available:m.available.hits,missed:m.reader_miss.hits,returned:m.returned.hits,
    strict_pct:m.returned.pct,exact_pct:m.exact.pct,steps:t.total_solver_steps,depth:t.measured_depth,ms_per_maze:t.ms_per_layout}
 })
}

function coverageReview(){
 const a=C3.c6.coverage.public.metrics;
 const line=k=>{
  const e=a.exact.split_at_42[k],s=a.strict.split_at_42[k];
  const diff=r=>signed(r.net_pp)+' ['+r.ci95_pp.map(signed).join(', ')+']';
  return `<tr><th>${k}</th><td>${pct(e.split_pct)}</td><td>${diff(e)}</td><td>${pct(s.split_pct)}</td><td>${diff(s)}</td></tr>`
 };
 return `<section class="card nCard wide" id="coverage">
 <div class="kicker">22 December 2026 · Original Maze-Hard · Exploratory replay</div>
 <h2>Do different solvers find different answers?</h2>
 <p>We reused eight attempts at step 42 from each of three Energy-Based Reasoners (EBR). Each trained from scratch for 50,000 updates on the original 1,000 training mazes. We checked whether <b>any</b> of eight candidates solved each of the 1,000 public test mazes. The selection step is still unmeasured for these combinations.</p>
 <div class="callout"><b>Two independently trained solvers covered more mazes.</b><p>Four attempts from each fit increased the share of sets containing the exact answer by 2.35 percentage points. All six pairings improved. Whether the reader can return those answers is the next question.</p></div>
 <p>Each row spends 8 × 42 = 336 solver updates. The split rows use two independently trained models. Exact requires the supplied answer. Strict accepts any shortest path with all other cells preserved. Changes are in percentage points versus one solver with eight attempts, with paired 95% intervals in brackets.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Starts by fit</th><th>Exact available</th><th>Change in exact</th><th>Strict available</th><th>Change in strict</th></tr></thead>
 <tbody><tr><th>8 from one</th><td>${pct(a.exact.split_at_42['4+4'].base_pct)}</td><td>Reference</td><td>${pct(a.strict.split_at_42['4+4'].base_pct)}</td><td>Reference</td></tr>${line('7+1')}${line('4+4')}</tbody></table></div>
 <details><summary>How reliable is this comparison?</summary><p>For each ordered pair of the three fits, we retained the first seven or four outputs of the first fit. The remaining positions came from the other fit on the same maze. The 4+4 policy gained 167 exact opportunities and lost 26 across 6,000 paired decisions. All six decisions for each layout stayed together in 50,000 bootstrap resamples. Averaging every four-start subset from both fits gave ${pct(a.exact.split_at_42['4+4'].all_subsets_pct)} exact coverage.</p>
 <p>The intervals condition on these weights and random draws. Different training seeds also used different noise streams. The public test has been inspected before. We have no measured end-to-end timing or returned score for this replay. Compare against published accuracy only after the reader selects one answer.</p></details>
 <p><b>Next test.</b> Match random noise slot by slot. Keep one trained reader fixed within a comparison. Time eight same-model starts versus the two splits. Count actual returned answers and the good candidates overlooked by selection. Use fresh generated layouts for replication once the policy is frozen.</p>
 <p>${href('experiments/cooperative/COVERAGE_REVIEW.md','Review and proposed controls')} · ${evidenceLink('c6_coverage','Replay data')} · <a class="text" href="#program/reader">Original reader study →</a></p></section>`
}
function repeatsReview(){
 const x=C3.c6.coverage.development.methods;
 const row=(k,name)=>{const a=x[k].missed;return `<tr><th>${name}</th><td>${a.repeat_invalid}</td><td>${a.new_invalid}</td><td>${a.new_valid}</td><td>${pct(100*a.new_valid/(a.new_invalid+a.new_valid))}</td></tr>`};
 return `<div id="repeatStudy"><h3>Did the private model avoid repeating mistakes?</h3>
 <p>Take only the 272 development mazes where all seven attempts failed. A repeat is a grid identical to any of those seven answers. Every repeat in this group is wrong.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Eighth attempt</th><th>Repeat</th><th>Different and wrong</th><th>Different and valid</th><th>Valid among different</th></tr></thead><tbody>${row('release','Original EBR')}${row('private','Private gate')}${row('full','Seven histories')}</tbody></table></div>
 <p><b>The private model produced 39 more distinct answers, split into 18 more valid routes and 21 more errors.</b> It cannot inspect any of the seven other answers during a solve. Its training emphasizes cases the team missed. This could teach it to approach those cases differently.</p>
 <details><summary>How did particular answers change?</summary><p>On 26 mazes EBR repeated an earlier wrong grid and private solved the maze. Five switched in reverse. On mazes where both proposed something different from the first seven, private gained five solutions and lost eight. That gives +21 − 3 = 18 extra rescues.</p>
 <p>Both models still failed on 169 mazes. In 24 of those, private replaced a repeated mistake with a different mistake, and in six it did the reverse. More varied predictions can explain part of the pattern even without a learned strategy for recognizing duplicates.</p></details></div>`
}
function sixResults(){
 const r=C3.c6.results,extra=C3.c6.contrasts.arms;
 const table=rows=>`<div class="nScroll"><table class="nTable"><thead><tr><th>Policy</th><th>Rescues / 272</th><th>Eighth alone</th><th>Available</th><th>Misses</th><th>Returned</th><th>Strict</th><th>Exact</th><th>Steps</th><th>Depth</th><th>ms / maze</th></tr></thead><tbody>${rows.map(m=>`<tr><th>${m.policy}</th><td>${num(m.rescues)}</td><td>${pct(m.eighth_pct)}</td><td>${num(m.available)}</td><td>${num(m.missed)}</td><td>${num(m.returned)}</td><td>${pct(m.strict_pct)}</td><td>${pct(m.exact_pct)}</td><td>${m.steps}</td><td>${m.depth}</td><td>${val(m.ms_per_maze,2)}</td></tr>`).join('')}</tbody></table></div>`;
 const rows=sixResultRows();
 const pairs=Object.entries(sixLabels).filter(([k])=>k!=='full').map(([k,v])=>[k,'C6 vs '+v]).concat([['vs-private','Private gate vs original EBR'],['vs-ungated','Always apply vs original EBR']]);
 return `<div id="c6Results">
 <div class="nByline"><h3>Development · 65,536 unseen mazes · one seed</h3><button class="quiet" id="sixScoresCSV">Results ↓</button></div>
 <div class="callout"><b>The private model found the most missing solutions.</b>
 <p>Seven attempts already covered 65,264 mazes. On the remaining 272, the unchanged eighth EBR solved 72. Full C6 solved 80 and the private gate solved 90. The reader returned every rescue from these three models. The evidence falls short of the requirement for scaling C6.</p></div>
 <p>We kept the first seven answers and the eighth starting noise fixed. The baseline uses the original EBR in slot eight. C6 sees seven histories, Private gate sees only its own early predictions and Always apply uses the histories without a gate. All three corrections trained for 3,600 updates on the same 4,252 mazes. Eight adapted replaces the whole team.</p>
 <p><b>Rescues</b> count valid eighth answers on the 272 failures. <b>Eighth alone</b> uses all 65,536 mazes. <b>Available</b> counts mazes with a valid answer anywhere in the team. Subtract the reader’s <b>misses</b> to get <b>returned</b>. Strict accepts any shortest route. Exact requires the stored route. Both percentages use all mazes.</p>
 ${table(rows.slice(0,6))}
 <p>The private model solved fewer mazes on its own than the original EBR. Its solutions were more useful to this team. It added 31 rescues and lost 13, for 18 extra available routes. The reader missed nine available answers versus six for the baseline, leaving 15 extra correct returns.</p>
 <details><summary>Four changes to what C6 can see at evaluation</summary>
 <p>Weights stay fixed. Keeping only the first four histories raises rescues from 80 to 88. This suggests the last three histories deserve scrutiny. Hiding all peers at inference differs from training without peers.</p>${table(rows.slice(6))}</details>
 <p>Times include solving and selection on a GH200. We timed 32 warmed batches of 16 per method across the two jobs. Depth counts serial solver steps in this implementation. Independent attempts can in principle run together.</p>
 <label class="sub">Compare paired outcomes &nbsp;<select id="sixPair">${options(pairs,'release')}</select></label>
 <div class="callout" id="sixDifference" aria-live="polite">${sixComparison('release')}</div>
 <details><summary>How selective was the gate?</summary>
 <p>A strength of zero leaves the solver untouched. A strength of one applies the full correction. For each fitted gate, the first two means refer only to the 272 difficult cases, grouped by the unchanged solver’s outcome. The middle 90% covers all 65,536 gate values.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Gate</th><th>EBR solved · 72</th><th>EBR failed · 200</th><th>Middle 90%</th><th>Closed / 65,536</th></tr></thead><tbody>
 ${['full','private'].map(k=>{const g=r.gates[k],x=extra[k].strength;return `<tr><th>${sixLabels[k]}</th><td>${val(g.release_success.mean,5)}</td><td>${val(g.release_failure.mean,5)}</td><td>${val(x.q05,5)} to ${val(x.q95,5)}</td><td>${g.all.closed}</td></tr>`}).join('')}</tbody></table></div>
 <p>Both gates acted almost like constant multipliers. The correction itself can still vary by maze and cell. A matched fixed-strength fit would isolate the value of the gate.</p></details>
 <p>${evidenceLink('c6_results','Verified development results')} · ${evidenceLink('c6_contrasts','Exploratory comparisons')} · The 262,144 confirmation mazes remain unscored.</p></div>`
}

function c6Progress(){
 const study=C3.c6,screened=sixCount('rows'),miss=sixCount('misses'),controls=sixCount('covered'),probe=study.jobs.find(j=>j.version==='p1'),replay=study.jobs.find(j=>j.version==='p2');
 const jobrow=j=>{const p=j.done||j.progress;return `<tr><th>${j.id}</th><td>${esc(j.state.toLowerCase())}</td><td>${num(p?.rows||0)} / 131,072</td><td>${num(p?.original_failed)}</td><td>${num(p?.misses)}</td><td>${num(p?.covered)}</td><td>${val(j.seconds/60,1)}</td></tr>`};
 const evals=study.jobs.filter(j=>j.arm.startsWith('dev'));
 return `<section class="card nCard wide" id="c6"><div class="kicker">C6 · Generated Maze · seed 17 · ${esc(study.checked)} UTC</div>
 <h2>When should a worker keep its own solution?</h2>
 <p>On the <a class="text" href="#cooperative/c5">C5 test</a>, the first seven attempts failed together on 273 of 65,536 mazes. In the eighth slot the original Energy-Based Reasoner (EBR) solved 76 of those 273. C5 kept 13 of the 76 and found four others, leaving it with 17. It had seen only 159 distinct mazes of that kind during training. C6 changes both what the worker learns from and how strongly it can intervene.</p>
 <div class="nSeeds"><article class="card nCard"><div class="kicker">1 · Keep seven answers</div><h3>Look for a missing route</h3><p>Four attempts use EBR continued for 12,000 updates. Three use the private C3 solver adapted for another 6,000, with guidance off. Keep the final answers and probability grids at steps 18, 30 and 42.</p></article>
 <article class="card nCard"><div class="kicker">2 · Start independently</div><h3>Choose a strength at step six</h3><p>The eighth attempt starts from the original EBR. A small network reads early predictions and the visible histories. Zero leaves the solver untouched. One applies the entire learned energy correction. Intermediate values reduce its strength.</p></article>
 <article class="card nCard"><div class="kicker">3 · Finish and select</div><h3>Measure what the team gains</h3><p>The correction acts during steps 7–30. The final 12 steps use the original energy. The frozen reader returns one of eight answers. Measure new routes, lost routes and the reader’s decision separately.</p></article></div>
 ${sixResults()}
 ${repeatsReview()}
 <h3>Building the new training set</h3>
 <p>These are generated 30 × 30 mazes with shortest paths of at least 110 vertices. Several equally short routes can exist. A valid answer marks one shortest route and leaves every other cell unchanged. Exact agreement is stricter because it accepts only the stored route. This experiment is separate from the public Maze benchmark.</p>
 <div class="callout"><b>${num(screened)} / 524,288 layouts screened · ${num(miss)} missed by all seven</b>
 <p>These are training examples. The count measures the supply of difficult cases. The development comparison above uses separate layouts.</p></div>
 <p>Run the first four starts for every training maze. If all four fail, run the three adapted attempts. Also run them for a random control chosen in advance from each block of 256 mazes. Retain every seven-failure case and the ${num(controls)} covered controls seen so far. We never use the eighth attempt to decide which examples to keep.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Isambard job</th><th>State</th><th>Screened</th><th>First four failed</th><th>All seven failed</th><th>Covered controls</th><th>Minutes</th></tr></thead><tbody>${sixMines().map(jobrow).join('')}</tbody></table></div>
 <p>${study.training?'The four data files matched an independent reconstruction. Every reference passed a shortest-path check, and no training layout overlapped any of 394,264 earlier layouts under rotations or reflections.':'Before fitting, independently reproduce each file, check reference paths and exclude any overlap with 394,264 prior wall layouts, including rotations and reflections.'}</p>
 <h3>How the gate learns</h3>
 <p>Six of the eight examples in every batch are failures of all seven starts. The other two already have a solution. During training only, we replay the eighth attempt without intervention, from the same state and with identical noise.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Case</th><th>Learning target</th><th>Coefficient</th></tr></thead><tbody>
 <tr><th>Seven failed, EBR succeeds</th><td>Preserve the independent solution and favor a closed gate.</td><td>0.40</td></tr>
 <tr><th>Seven and EBR failed</th><td>Learn a valid path and reward the gate for new rescues.</td><td>0.55</td></tr>
 <tr><th>Already covered</th><td>Stay close to the original EBR without imitating a peer.</td><td>0.05</td></tr></tbody></table></div>
 <p>The numbers weight separate mean losses. A separate gate loss has coefficient 0.25. We never give the deployed worker correctness labels or the future EBR answer.</p>
 <div class="nSeeds">${Object.keys(sixArms).map(sixTraining).join('')}</div>
 ${sixTable()}
 ${sixLateTraining()}
 <details><summary>Architecture, optimizer and hardware checks</summary><p>The gate pools per-cell means and variances for the two groups of earlier starts. It also reads the specialist’s early probabilities and proposed change. A rescaled sigmoid clipped to [0,1] can close exactly. The 65,133 parameters include 3,265 gate parameters omitted from the ungated computation. All EBR weights stay fixed.</p>
 <p>Use 3,600 AdamW updates, warm up for 200 to 0.00035 and decay by cosine to 0.000035. Clip gradient norm at one. Use the last moving average with decay 0.995. All three models see the same training layouts and randomness. C6 also halves C5’s initial target for the perturbation size, so comparison with the historical C5 fit alone cannot isolate the gate.</p>
 <p>Job ${probe.id} checked all three variants on one GH200 in ${probe.seconds} seconds with zero optimizer updates. Open and closed rows shared each batch. Closed rows reproduced the original EBR trajectory and all active branches received gradients.</p>
 ${replay?.done?`<p>Job ${replay.id} tested the evaluation software on 32 training mazes with untrained corrections. All ten methods produced identical grids, reader scores and choices when run separately or with shared intermediate results. This check measured reproducibility only.</p>`:''}</details>
 <h3>What the development comparison measures</h3>
 <p>We run every policy on the same 65,536 fresh mazes. <b>Rescue rate</b> asks how often the eighth attempt solves a maze when all seven earlier attempts missed it. <b>Returned solve rate</b> asks how often the frozen reader actually returns a valid route across all 65,536 mazes. The reader scores one copy of each distinct grid. It sees neither the answer key nor the validity flags. It can miss a good route even when one is available.</p>
 <details><summary>Ten policies, three training runs and one frozen reader</summary>
 <p>The first nine policies keep the same seven initial attempts. We change only the eighth attempt, using matched random draws. Only the first three rows below require new training.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Policy</th><th>What the eighth attempt uses</th><th>Question</th></tr></thead><tbody>
 <tr><th>C6 · seven histories</th><td>Its early predictions and all seven histories. It learns a correction and a gate.</td><td>Can it retain existing successes and find new ones?</td></tr>
 <tr><th>Private gate</th><td>Trained with its own early predictions in all seven input slots.</td><td>Does seeing peers improve on the same training without them?</td></tr>
 <tr><th>Always apply</th><td>Trained on all histories with the gate removed.</td><td>Do the gate and its training loss help?</td></tr>
 <tr><th>Original EBR</th><td>The unmodified release with the same starting noise as C6.</td><td>Is any correction worthwhile?</td></tr>
 <tr><th>C3 retry</th><td>An independent attempt by the adapted C3 solver.</td><td>Would another adapted attempt work as well?</td></tr>
 <tr><th>One repeated</th><td>C6 sees the first history seven times.</td><td>Does the variety of histories matter?</td></tr>
 <tr><th>Final only</th><td>C6 sees step 42 repeated in place of earlier observations.</td><td>Does the history add information beyond the end state?</td></tr>
 <tr><th>First four</th><td>C6 sees its own predictions in place of the last three histories.</td><td>Do the adapted histories help this time?</td></tr>
 <tr><th>Hide all</th><td>C6 sees only its own predictions at evaluation.</td><td>What happens if we remove peer input after training?</td></tr>
 <tr><th>Eight adapted</th><td>Replace the entire team with eight independent C3 attempts.</td><td>How do speed and returned solutions compare at equal total steps?</td></tr>
 </tbody></table></div>
 <p>Changing the histories after training measures sensitivity. The separately trained private gate is the stronger test of whether learning from other attempts helps. The eight-adapted comparison has a different first seven, so its rescue rate is not comparable.</p></details>
 <h3>What would warrant scaling?</h3>
 <p>Compare C6 first with original EBR and then with the private gate. For each comparison, require at least 20 mazes where only one of the two eighth attempts succeeds, a paired 95% interval for the rescue advantage wholly above zero and more valid answers returned overall. Test against Always apply next to judge the gate itself. Once a rescue comparison fails, later comparisons are descriptive.</p>
 <p>Each policy spends 8 × 42 = 336 solver steps. C6 needs two waves, or 84 sequential steps if the first seven can run together. Our implementation executes the two initial checkpoints separately, giving 126 sequential steps. Eight adapted attempts run in one wave of 42. We time each policy separately, from GPU inputs through reader selection, in batches of 16. Reserve 262,144 new layouts for confirmation after passing development, then replicate a promising configuration on a second training seed.</p>
 ${evals.map(j=>`<p>Development job ${j.id} · ${esc(j.state.toLowerCase())} · ${num(j.progress?.batches||0)} / 2,048 batches</p>`).join('')}
 <p>${href('experiments/cooperative/C6_MINE.md','Collection protocol')} · ${href('experiments/cooperative/C6_LOCK.md','Training and decision rules')} · ${href('experiments/cooperative/c6_model.py','Gate')} · ${href('experiments/cooperative/c6_objective.py','Loss')} · ${evidenceLink('c6','Job records')}</p></section>`
}

const c3link=()=>sixLink()+`<a class="nLink" href="#cooperative"><div><span class="kicker">C3 · Generated Maze · 22 December 2026</span><strong>Can another attempt help the solver change its mind?</strong><span>Four protected answers · four new attempts · two chances to revise</span></div><div><b>99.619% with own history</b><span>Held-out results →</span></div></a>${C3.c4?.verification?`<a class="nLink" href="#cooperative/c4"><div><span class="kicker">C4 · Generated Maze · seed 17</span><strong>How much can a better choice of advice recover?</strong><span>Four new attempts · one decision per attempt · six possible actions</span></div><div><b>${C3.c4.jobs.at(-1).done.screen.failed.methods.router.returned.hits} / 560 returned</b><span>Development results →</span></div></a>`:''}${C3.c5?`<a class="nLink" href="#cooperative/c5"><div><span class="kicker">C5 · Generated Maze · 22 December 2026 · seed 17</span><strong>Can an eighth attempt solve what the first seven missed?</strong><span>Conditional energy · three matched fits · 65,536 test layouts</span></div><div><b>17 vs 76 rescues</b><span>Held-out results →</span></div></a>`:''}`;
function c3item(j,seed){
 const f=j.fits.find(f=>f.seed===seed),p=f?.points.at(-1),v=f?.points||[],steps=f?.steps||0;
 const levels=v.map(q=>q.nll),lo=Math.min(...levels),hi=Math.max(...levels);
 const status=f?.final?'Final weights saved':f?.ready?'GPU checks passed':j.state==='RUNNING'?(seed===53&&!j.fits[0].final?'Runs after seed 17':'Starting checks'):j.state.toLowerCase();
 const window=v.at(-5)||v[0],secs=p&&window&&p.step>window.step?(p.seconds-window.seconds)/(p.step-window.step):null;
 const plot=v.length<2?'':`<svg class="nLoss" viewBox="0 0 300 68" role="img" aria-label="Loss per recipient, plotted by update"><path stroke="#dce4df" d="M4 6H296 M4 60H296"/><polyline fill="none" stroke="#0b6d59" stroke-width="1.7" points="${v.map(q=>(4+292*q.step/steps)+','+(6+54*(hi-q.nll)/(hi-lo||1))).join(' ')}"/></svg><div class="sub">Training loss per grid · ${val(levels[0],2)} → ${val(levels.at(-1),2)}</div>`;
 const detail=v.filter(q=>q.dev).map(q=>`<p>Step ${num(q.step)} on the same 256 natural development mazes. Correct selections with guidance ${q.dev['natural_'+j.arm].selected}, without it ${q.dev.natural_off.selected}. Both use the adapted solver.</p>`).join('');
 return `<article class="card nCard"><div class="spread"><h3>${esc(c3name[j.arm])}</h3>${tag(j.state.toLowerCase())}</div><div class="sub">Job ${esc(j.id)} · seed ${seed} · ${esc(j.version)}</div>
 <progress max="6000" value="${steps}" aria-label="Updates for ${esc(c3name[j.arm])}"></progress><b>${num(steps)} / 6,000 updates</b>
 <p>${esc(status)}${secs&&steps>=100&&steps<6000&&j.state==='RUNNING'?' · about '+Math.ceil((6000-steps)*secs/60)+' min of fitting left for this seed':''}</p>
 ${plot}${p?`<details><summary>Latest training interval</summary><p>${p.counts.empty_solved} of ${p.counts.source_empty} sampled cases where all originals failed ended with a correct selection. New attempts displaced ${p.counts.losses} correct selections in ${p.counts.layouts} sampled cases.</p>
 <p>Across the fit so far, ${num(p.unique)} distinct layouts appeared. The most frequent appeared ${num(p.max_reuse)} times. Peak allocated memory was ${val(p.peak_bytes/1e9,1)} GB. Elapsed fitting time was ${val(p.seconds/60,1)} minutes.</p>${detail}</details>`:''}</article>`
}
function c3dev(seed) {
 const fits=C3.jobs.filter(j=>j.fits.some(f=>f.seed===seed));
 const points=j=>j.fits.find(f=>f.seed===seed).points.filter(p=>p.dev);
 const steps=[...new Set(fits.flatMap(j=>points(j).map(p=>p.step)))].sort((a,b)=>a-b);
 if(!steps.length)return '';
 return `<article class="card nCard wide"><div class="kicker">Development · seed ${seed} · descriptive</div><h3>Does using the controller change what gets solved?</h3>
 <p>The same trained solver runs twice at each checkpoint, once normally and once with both interventions disabled. Both versions use matched noise and the same frozen reader. Turning off guidance still leaves the energy layers that trained alongside it.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Solver</th><th>Update</th><th>Natural · on / off</th><th>Hard rescues · on / off</th><th>Mixed losses · on / off</th></tr></thead><tbody>
 ${steps.flatMap(t=>fits.map(j=>{const p=points(j).find(x=>x.step===t);if(!p)return '';
 const d=p.dev,n=d['natural_'+j.arm],h=d['enriched_'+j.arm],o=d.enriched_off;
 return `<tr><th>${esc(c3name[j.arm])}</th><td>${num(t)}</td><td>${n.selected} / ${d.natural_off.selected}</td><td>${h.empty_solved} / ${o.empty_solved}</td><td>${h.losses} / ${o.losses}</td></tr>`
 })).join('')}</tbody></table></div>
 <p>Natural counts correct selections on a fixed slice of 256 ordinary development mazes. Hard rescues count successes on another 128 where all four protected answers failed. Mixed losses count correct choices that became wrong on 128 layouts with both correct and incorrect originals. The diagnostic sets have been used before. All counts use strict success.</p></article>`
}
function c4Probe(p){
 if(!p)return '';
 const m=p.matched_vs_crossed;
 return `<details open><summary>Does C3 react to different advice for the same maze?</summary>
 <p>We took the trained four-history model at seed 17 and ran it on ${p.layouts} development mazes. For each maze we generated two fresh sets of four histories, A and B. The recipients started from the same state and used the same future noise. Comparing with a repeat of A checks numerical reproducibility. Reordering A checks sensitivity to donor order.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Advice compared with A</th><th>First write differs</th><th>Second differs</th><th>Final grid differs</th><th>Strict gains / losses</th></tr></thead><tbody>
 ${Object.entries({repeat:'Exact replay',permuted:'Reorder A',first_B:'B at first read',second_B:'B at second read',B:'B at both reads',off:'No writes'}).map(([k,name])=>{const s=p.sensitivity[k];return `<tr><th>${name}</th><td>${s.write_1_changed_workers}</td><td>${s.write_2_changed_workers}</td><td>${s.changed_grids}</td><td>+${s.gains} / −${s.losses}</td></tr>`}).join('')}</tbody></table></div>
 <p>These are counts out of ${num(p.workers)} workers. A write differs if any actual input component changed after reduced-precision rounding. The last column credits the changed condition. The first read also changes what the worker sees at the second read.</p>
 <p>We then held the four protected answers fixed and changed only which histories guided the workers. For each of the two protected sets, compare reading its own history with reading the other set’s history. Out of ${p.paired_panels} paired decisions the matching advice changed ${m.answer_changes} final answers, gaining ${m.selected.gains} strict solutions and losing ${m.selected.losses}. This checks whether advice helps with that particular set of protected answers. These are development diagnostics.</p></details>`
}
const c4names={router:'Learned choice',off:'No write',self:'Fixed private write',private:'Private choices',single:'One donor repeated',endpoint:'Final snapshots only',uniform:'Random action',scrambled:'Shuffle donor scores'};
function c4Rows(part){
 const s=C3.c4.jobs.at(-1).done.screen[part];
 const r=s.replay;
 return `<p>${part==='failed'?'None of the four original attempts solved these mazes. Success requires a new worker to find a shortest route and the reader to choose it.':part==='mixed'?'At least one original attempt succeeded and at least one failed. A solution is always available, so this set tests whether the reader still picks a correct answer.':'We take the first 256 development mazes without filtering on the original attempts. This group measures the cost of intervening on ordinary inputs.'} ${s.layouts} different mazes × two continuations. Each row used the same four protected grids, recipient states, future noise and final reader. Strict success requires a shortest route with every other cell preserved. Available means at least one of the eight grids qualifies.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Condition</th><th>Returned</th><th>Available</th><th>Worker rate</th><th>Learned gains / losses</th><th>Difference</th><th>95% interval, pp</th></tr></thead><tbody>
 ${Object.keys(c4names).map(k=>{const a=s.methods[k],c=s.contrasts[k]?.returned;return `<tr><th>${c4names[k]}</th><td>${num(a.returned.hits)} / ${num(a.returned.n)}</td><td>${num(a.available.hits)}</td><td>${pct(a.worker.pct)}</td><td>${c?'+'+c.gains+' / −'+c.losses:'—'}</td><td>${c?ppA(c.change_pp):'—'}</td><td>${c?.ci95_pp?c.ci95_pp.map(v=>val(v,2)).join(' to '):'—'}</td></tr>`}).join('')}</tbody></table></div>
 <p>For each comparison, subtract the named method’s solve rate from the learned choice’s rate to get the difference in percentage points. “No write” uses the same adapted solver with no intervention. “Fixed private write” always chooses the worker’s own history. “Private choices” replaces all four donor histories with the worker’s own observations and lets the router decide. “Random action” draws uniformly from all six actions. We resampled layouts 50,000 times keeping the two draws together. Constant differences have no informative interval. Worker rate covers all four new attempts. Of ${s.layouts} mazes, ${r.varied_layouts[0]} had any difference in returned success across all 1,296 combinations on at least one draw. On ${r.varied_both[0]} there was a difference on both draws.</p>
 ${c4Opportunity(part,s)}
 <details><summary>How often did the worker choose a donor?</summary>
 <p>Selections are made before future randomness, once per worker. The private control replaces all donors with the worker's own history. Single repeats the same donor in all four roles. Endpoint repeats each donor's last snapshot three times. These reuse the same learned weights. The shuffled control reassigns the four donor scores, including their associated action codes, leaving no-write and private scores untouched.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Condition</th><th>No write</th><th>Own history</th><th>Four other slots</th></tr></thead><tbody>
 ${Object.entries(s.actions).map(([k,a])=>`<tr><th>${c4names[k]}</th><td>${a[0]}</td><td>${a[1]}</td><td>${a.slice(2).join(' · ')}</td></tr>`).join('')}</tbody></table></div></details>`
}
function c4Opportunity(part,s){
 const v=C3.c4.verification?.panels[part];if(!v)return '';
 const b=v.returned,a=v.available,n=v.continued_panels;
 return `<h3>Where can the writer make a difference?</h3>
 <p>Consider one maze with one draw of future noise. We can replay every worker’s six choices while holding this noise fixed. We ask how often changing a choice could turn a failure into success. Counts below cover ${num(n)} such cases.</p>
 <div class="nSeeds"><article class="card nCard"><h3>1 · Improve one attempt</h3><p>In <b>${num(v.panels_with_worker_gain)} cases</b>, at least one worker that failed with no write could succeed with a write. In ${num(v.already_covered_panels_with_worker_gain)} of them another attempt had already found a valid answer.</p></article>
 <article class="card nCard"><h3>2 · Find a missing solution</h3><p>Without writes, ${n-a.off_success} cases had no solution among the eight answers. Trying all combinations could add <b>${a.could_rescue} newly solved ${a.could_rescue===1?'case':'cases'}</b>. In ${a.no_joint_solution}, no action produced a solution.</p></article>
 <article class="card nCard"><h3>3 · Return a solution</h3><p>With no write, the reader missed ${v.off_reader_misses} available ${v.off_reader_misses===1?'solution':'solutions'}. With hindsight the best combination could return <b>${b.hindsight_success} / ${n}</b>, up to ${b.could_rescue} more than no write. A poor choice could spoil ${b.could_harm} existing successes.</p></article></div>
 <p>Hindsight can choose differently after seeing each random continuation. The learned router must commit before it sees either. Restricting hindsight to actions with no write or the fixed private write changes the maximum from ${b.hindsight_success} to ${b.hindsight_success-b.peer_slot_required} correct returns. Donor slots also have their own learned codes, so this count alone cannot show whether the information in a donor history matters.</p>
 <details><summary>Does the evidence matter when we hold the actions fixed?</summary>
 <p>This follow-up checks two steps in order. Start from the actions chosen by a control. Restore real donor histories at the same slots with the same codes, worker prefixes and noise. Then allow the router to change its actions. Each gain and loss is measured against the previous step. The stored records support this direction of comparison only.</p>
 ${Object.entries(v.decomposition).map(([k,t])=>{const x=t.returned,w=t.worker.restore_evidence;return `<p><b>${c4names[k]}</b> · ${x.control} correct with the control → ${x.restored} with real histories (+${x.restore_evidence.gains}, −${x.restore_evidence.losses}) → ${x.deployed} after changing ${num(t.changed_decisions)} of ${num(4*v.layouts)} worker decisions (+${x.change_actions.gains}, −${x.change_actions.losses}). Restoring evidence alone helped ${w.gains} and hurt ${w.losses} individual worker outcomes.</p>`}).join('')}
 <p>The writer can respond to a history even when it makes no difference to the final answer. These small counts provide little evidence for which choice is better.</p></details>
 <details><summary>What happens when the noise changes?</summary><p>For each worker, pick the action with the highest average returned success over all 216 ways the other three could act. Break ties in action order, starting with no write. This diagnostic uses the outcome labels on one draw. It returned ${s.replay.cross_draw.same[0]} when scored on the same draw and ${s.replay.cross_draw.fresh[0]} when those choices were applied to the other draw. We sum both directions. No write returned ${b.off_success}. The two draws share each layout and its starting states.</p></details>`
}
const fiveNames={bank:'Shared training examples',full:'C5 · seven histories',private:'Private specialist',standard:'Standard weighting'};
const fiveJob=k=>C3.c5?.jobs.filter(j=>j.arm===k&&j.state!=='CANCELLED').at(-1);


const routeNames={linked:'C3 · four histories',single:'C3 · one history',private:'C3 · own history',native:'Continued EBR × 8',off:'Four-history fit · guidance off',marginal:'Four-history fit · mean history',swap:'Four-history fit · spatial swap'};
const eighthNames={release:'Original EBR',full:'C5 · seven histories',private:'C5 · own history',standard:'C5 · equal weighting',retry:'Another adapted C3',all_adapted:'Eight adapted C3 starts',first4:'First four histories',hide:'Hide all seven',single:'Repeat first history',endpoint:'Endpoints only'};
const evidenceLink=(id,label)=>href('experiments/cooperative/evidence/'+id+'.json',label);
function heldOutC3(){
 const s=C3.score;
 return `<section class="card nCard wide" id="c3Results"><div class="kicker">22 December 2026 · Independent test · 32,768 generated mazes · two seeds</div>
 <h2>Training different solvers helped. Sharing four histories did not.</h2>
 <p>The starting point is the public Maze Energy-Based Reasoner (EBR) continued for 12,000 updates on 32,768 generated layouts. The baseline uses that checkpoint eight times. The three C3 fits keep the first four starts and adapt the next four for another 6,000 updates on a 40,960-layout pool with extra weight on difficult mazes. A frozen reader chooses one of eight final grids. The same 32,768 unseen mazes were run once per seed, giving 65,536 decisions.</p>
 <p><b>Strict</b> accepts any shortest path with all other cells preserved. Each maze admits several such paths. <b>Exact</b> requires the stored reference. <b>Rescued</b> counts correct returns on the 2,280 decisions where all four originals failed. A <b>miss</b> means a correct candidate existed but the reader chose incorrectly.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Eight attempts</th><th>Strict</th><th>Correct</th><th>Seed 17</th><th>Seed 53</th><th>Rescued</th><th>Misses</th><th>Exact</th><th>ms / maze</th></tr></thead><tbody>
 ${Object.entries(routeNames).map(([k,name])=>{const m=s.methods[k],t=m.strict.overall;return `<tr><th>${name}</th><td>${pct(t.selected_pct)}</td><td>${num(t.selected)}</td>${[17,53].map(i=>`<td>${pct(m.strict.by_fit[i].selected_pct)}</td>`).join('')}<td>${num(t.rescues)}</td><td>${t.missed_available}</td><td>${pct(m.exact.overall.selected_pct)}</td><td>${val(m.timing.overall.ms_per_layout,2)}</td></tr>`}).join('')}</tbody></table></div>
 <p>Each row costs 336 solver steps at measured depth 84. On a GH200 the timed runs include both batches of four starts and selection after warmup. Times average all 4,096 batches of 16. Independent starts could run at depth 42. The last three rows reuse the four-history weights while changing the information available at inference.</p>
 <p><b>Primary comparison.</b> Four histories gained 20 correct returns and lost 33 versus one history. The change was −0.020 percentage points, with a paired 95% interval from −0.041 to +0.002. Disabling both messages changed strict correctness on only six decisions. The reader overlooked just eight available solutions with full guidance.</p>
 <p><b>Practical comparison.</b> Combining four continued and four privately adapted attempts beat eight continued attempts by 2.151 points on strict success. Reference agreement fell 2.754 points. This comparison includes additional training and a different mix of checkpoints. The two fits are paired by maze across 50,000 bootstrap resamples.</p>
 <p>${evidenceLink('c3_results','Scores and intervals')} · ${evidenceLink('c3_flow','Effect of guidance')} · <a class="text" href="#cooperative/c5">Jump to C5 →</a></p></section>`
}
function compareEighth(k){
 const r=C3.c5.score.contrasts[k],a=r.conditional_worker,t=r.returned;
 const change=p=>`${num(p.gains)} gains and ${num(p.losses)} losses across ${num(p.n)} mazes. Difference ${signed(p.change_pp)} percentage points (95% interval ${signed(p.ci95_pp[0])} to ${signed(p.ci95_pp[1])}).`;
 return `<p><b>Seven-history C5 minus ${eighthNames[k]}</b></p>
 <p>${a?'When all seven failed, C5 had '+change(a):'The eight-start comparison has different initial attempts, so conditional rescue rates are incomparable.'}</p>
 <p>For the final answer C5 had ${change(t)}</p>
 <p>${k==='private'?'The primary comparison failed. Scaling the current intervention is ruled out by the test protocol.':'This comparison is exploratory. The primary comparison against the private fit failed.'} Intervals resample whole mazes 50,000 times for this one training seed.</p>`
}
function heldOutC5(){
 const {score:s,overlap:o,exposure:e}=C3.c5;
 const row=k=>{const m=s.methods[k],t=s.timing[k];return `<tr><th>${eighthNames[k]}</th><td>${num(m.conditional_worker?.hits)}</td><td>${pct(m.worker?.pct)}</td><td>${num(m.available.hits)}</td><td>${m.reader_miss.hits}</td><td>${num(m.returned.hits)}</td><td>${pct(m.returned.pct)}</td><td>${pct(m.exact.pct)}</td><td>${t.measured_depth}</td><td>${val(t.ms_per_layout,2)}</td></tr>`};
 const table=keys=>`<div class="nScroll"><table class="nTable"><thead><tr><th>Policy</th><th>Rescues / 273</th><th>Eighth alone</th><th>Available</th><th>Misses</th><th>Returned</th><th>Strict</th><th>Exact</th><th>Depth</th><th>ms / maze</th></tr></thead><tbody>${keys.map(row).join('')}</tbody></table></div>`;
 return `<div id="c5Scores"><h3>Independent test · 65,536 new mazes · one training seed</h3>
 <p>These are different layouts from C3. Each has multiple shortest paths. The original seven attempts contained a valid shortest route for 65,263 mazes. This left <b>273 opportunities</b> for the eighth to add a missing answer. We keep the original seven grids, the eighth start’s noise and the reader fixed except in the eight-adapted comparison.</p>
 <div class="callout"><b>The unchanged eighth attempt still works best.</b><p>C5 alone solved 3,060 more mazes than the original EBR alone. It gained 3,119 on mazes the team already covered and lost 59 net on the ones the team missed. The reader returned all 17 of C5’s rescues.</p></div>
 <p><b>Rescues</b> count valid eighth answers on the 273 opportunities. <b>Eighth alone</b> uses all layouts. <b>Available</b> counts mazes with at least one valid grid, <b>misses</b> count available solutions passed over, and <b>returned</b> counts correct selections. Strict accepts any shortest route preserving all other cells. Exact requires a particular reference grid.</p>
 ${table(['release','full','private','standard','retry','all_adapted'])}
 <p>The original EBR row uses the public checkpoint in slot eight. Another adapted C3 uses the same solver as slots five through seven. Eight adapted starts replaces the entire set, so there is no shared rescue denominator. Every row uses 336 solver updates. Depth counts measured serial updates. Timings cover 32 synchronized batches of 16 on one GH200 after warmup, including the reader. These are batch averages, not single-request latencies.</p>
 <label class="sub">Compare seven-history C5 against &nbsp;<select id="c5Pair">${options(Object.entries(eighthNames).filter(([k])=>k!=='full'),'private')}</select></label>
 <div class="callout" id="c5Difference">${compareEighth('private')}</div>
 <h3>What changed when the same model saw different histories?</h3>
 <p>We replay the trained C5 weights with the same noise. First four replaces histories five through seven with the specialist’s own predictions. Hide all seven makes every input private. Repeat first broadcasts the first trajectory to all slots. Endpoints replaces each history with its final probabilities repeated three times.</p>
 ${table(['full','first4','hide','single','endpoint'])}
 <p>Among 63 release successes lost to C5, 55 C5 answers matched a wrong grid from the last three attempts, including 32 that also matched one of the first four. Replacing just the last three histories restored 48 of the 63. Removing all seven restored 44. These subsets overlap.</p>
 <details><summary>How often do independent attempts repeat the same mistake?</summary>
 <p>Among the 273 opportunities, the table considers only wrong eighth attempts. An answer must match all 900 cells to count. The middle columns indicate which group produced an identical grid.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Policy</th><th>Wrong</th><th>First four only</th><th>Last three only</th><th>Both groups</th><th>Neither</th><th>Any match</th></tr></thead><tbody>${['full','release','private','retry','first4','hide'].map(k=>{const v=o.methods[k];return `<tr><th>${eighthNames[k]}</th><td>${v.wrong}</td><td>${v.first_four_only}</td><td>${v.last_three_only}</td><td>${v.both}</td><td>${v.neither}</td><td>${pct(v.pct_of_wrong)}</td></tr>`}).join('')}</tbody></table></div>
 <p>Both C5 and the original EBR failed on 193 of these mazes. C5 repeated an existing error on 157, the release on 137. Agreement can arise independently. Changing inputs after training can itself cause unusual behavior. These counts establish sensitivity to histories and leave the mechanism open.</p></details>
 <h3>Did the loss give C5 enough practice?</h3>
 <p>The sampling replay reproduced every training log window. All seven failed on ${num(e.miss_visits)} visits to just ${e.distinct_misses_seen} distinct training mazes. In ${num(e.zero_miss_batches)} of 3,600 batches there was no rescue to learn. Weighting raised these examples’ share of normalized loss coefficients from ${pct(e.fits.standard.miss_coefficient_pct)} to ${pct(e.fits.full.miss_coefficient_pct)}. Gradient shares can differ.</p>
 <p>${href('experiments/cooperative/HELD_OUT.md','Full interpretation')} · ${evidenceLink('c5_results','Scores and timing')} · ${evidenceLink('c5_diagnostic','Paired rescues')} · ${evidenceLink('c5_overlap','Error overlap')} · ${evidenceLink('c5_exposure','Sampling replay')} · <a class="text" href="#plan">Future tests →</a></p></div>`
}

function c5Training(){
 const trials=['full','private','standard'].map(fiveJob);
 const ready=trials.filter(j=>j?.trace?.length);
 if(!ready.length)return '';
 const last=Math.min(...ready.map(j=>j.trace.at(-1).step));
 const sums=(j,start,end)=>{
  const t=(j?.trace||[]).filter(p=>p.step>start&&p.step<=end);
  if(!t.length)return '';
  const count=k=>t.reduce((a,p)=>a+p[k],0);
  const a=count('recoveries'), h=count('gains'), l=count('losses');
  const w=count('worker_hits')-count('release_hits'),signed=v=>v>0?'+'+num(v):num(v);
  return `<tr><th>${fiveNames[j.arm]}</th><td>${num(start+1)}–${num(t.at(-1).step)}</td><td>${num(count('rows'))}</td><td>${signed(w)}</td><td>${signed(w-h+l)}</td><td>${signed(h-l)}</td><td>${num(count('misses'))}</td><td>${num(a)}</td><td>${num(a-h+l)}</td><td>+${num(h)} / −${num(l)}</td><td>${num(count('changed'))}</td></tr>`;
 };
 const completed=ready.filter(j=>j.done&&j.trace.at(-1).step===3600);
 const total=(j,k)=>j.trace.reduce((s,p)=>s+p[k],0);
 const [full,priv]=trials;
 const both=[full,priv].every(j=>completed.includes(j));
 const completedView=both?`<div class="callout" id="c5Fitted"><b>Training evidence only · all 3,600 updates</b>
 <p>Across ${num(total(full,'rows'))} training visits, the eighth attempt solved ${num(total(full,'worker_hits'))} with peer histories and ${num(total(priv,'worker_hits'))} with its own history. An unchanged release solved ${num(total(full,'release_hits'))} with the same starting noise.</p>
 <p><b>The ordering reverses when it matters for coverage.</b> On the ${num(total(full,'misses'))} visits where the first seven failed, the peer model solved ${num(total(full,'recoveries'))}, the private model ${num(total(priv,'recoveries'))}, and the unchanged release ${num(total(full,'recoveries')-total(full,'gains')+total(full,'losses'))}. Compared with that release, the trained peer model added ${num(total(full,'gains'))} rescues and lost ${num(total(full,'losses'))}.</p>
 <p>These are repeat visits scored as the models learned. The independent test uses the final averaged weights on unseen mazes. It will also check whether the reader chooses the right route.</p></div>`:'';
 return `${completedView}<details id="c5Online"><summary>During training, how often does a new answer help?</summary>
 <p>The table compares the same training batches through update ${num(last)}, the latest common update for the ${ready.length} fits with records. Each row is counted when encountered, before that update, including repeat visits. We replay the original released solver in the eighth slot using exactly the same noise. A gain or loss counts only if all seven earlier attempts failed. “Changed grids” counts all eighth-grid changes over the entire interval, including redundant changes. These counts mix different stages of learning and cannot measure generalization.</p>
 <p><b>Read the three net columns together.</b> Subtract the unmodified release’s eighth-attempt wins from the trained worker’s. That difference splits into cases where the other seven already had a solution and cases where they all failed. Only the second part can increase the group’s coverage. A better worker can therefore leave the group worse off.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Fit</th><th>Updates</th><th>Visits</th><th>Net eighth solves</th><th>Already covered</th><th>Net new solutions</th><th>Seven failed</th><th>New rescues</th><th>Release rescues</th><th>Gain / loss</th><th>Changed grids</th></tr></thead><tbody>
 ${Array.from({length:Math.ceil(last/600)},(_,i)=>ready.map(j=>sums(j,i*600,Math.min(last,(i+1)*600))).join('')).join('')}</tbody></table></div></details>`
}
function c5Progress(){
 const study=C3.c5;if(!study)return '';
 const bank=fiveJob('bank'),g=bank?.done,arms=['full','private','standard'],jobs=arms.map(fiveJob);
 const card=(k,i)=>{
  const j=jobs[i],t=j?.trace||[],p=t.at(-1), max=Math.max(1,...t.map(v=>v.nll));
  return `<article class="card nCard"><div class="kicker">${j?'Job '+j.id+' · '+esc(j.state.toLowerCase()):'Awaiting a slot'}</div><h3>${fiveNames[k]}</h3>
   <p>${[
   'Reads all seven histories. Gives extra training weight to examples the seven missed.',
   'Uses copies of its own early predictions in all seven slots. Uses the identical extra weighting.',
   'Reads the same seven histories as C5. Each example in the same enriched batch receives equal weight.'][i]}</p>
   <p><b>${num(p?.step||0)} / 3,600</b> updates · ${val((j?.seconds||0)/60,1)} min</p>
   ${j?.audit?`<p>Calibration RMS change ${val(j.audit.projected,4)} at scale ${j.audit.gain}. The terminal loss reached the history encoder and energy projection.</p>`:''}
   ${t.length>1?`<svg width="100%" viewBox="0 0 300 65" role="img" aria-label="Mean terminal negative log likelihood over training updates"><path stroke="#dce4df" d="M4 4H296 M4 60H296"/><polyline fill="none" stroke="#0b6d59" stroke-width="1.7" points="${t.map(v=>(4+292*v.step/3600)+','+(60-55*v.nll/max)).join(' ')}"/></svg><p class="sub">Training loss at step 42 · ${val(p.nll,2)} · ${num(p.unique)} layouts sampled</p>`:''}</article>`
 };
 return `<section class="card nCard wide" id="c5"><div class="kicker">C5 · Generated Maze · seed 17 · ${esc(study.checked)} UTC</div>
 <div class="nByline"><h2>Can an eighth attempt solve what the first seven missed?</h2>${jobs.some(j=>j?.trace?.length)?'<button class="quiet" id="c5CSV">Training records ↓</button>':''}</div>
 <p>In C4, changing advice could improve a worker in 14 of 560 difficult cases. In 13, another attempt already had the answer. That leaves only one new solution. This time we train one specialist on failures of a fixed team, and test whether showing it the team’s work helps.</p>
 <div class="nSeeds"><article class="card nCard"><h3>1 · Keep seven answers</h3><p>Four attempts use a released Energy-Based Reasoner (EBR) continued for 12,000 updates. Three use the C3 private solver trained for 6,000 more updates with its controller switched off at inference. Keep every final grid and each cell’s probabilities at steps 18, 30 and 42.</p></article>
 <article class="card nCard"><h3>2 · Change the search</h3><p>The eighth attempt starts from the original EBR release. After six steps it compares its own early predictions with the seven histories. Its small network changes how the solver scores the current state at steps 7–30. For the last 12 steps the original scoring function takes over.</p></article>
 <article class="card nCard"><h3>3 · Measure new solutions</h3><p>The same frozen reader chooses one of the eight final grids. First measure how often the eighth found a valid route when the other seven failed. Then check whether the reader actually returned it, and how many previously solved mazes were lost.</p></article></div>
 ${heldOutC5()}
 <h3>Training and controls</h3><p>One seed, three separately trained specialists, identical starting weights and 3,600 batches of eight layouts per fit. Compare C5 with private to test access to other histories. Compare it with standard weighting to test extra attention to failures. The curves track the unweighted loss of the eighth attempt at the end of its solve. We judge gains on separate test mazes.</p>
 <div class="nSeeds">${arms.map(card).join('')}</div>
 ${c5Training()}
 <p>Shared examples · ${bank?`job ${bank.id} · ${esc(bank.state.toLowerCase())}`:'waiting'}. We use 4,591 training mazes. Keep four frozen answers per maze, then repeat the three additional C3 attempts with new noise. ${g?`Of the 1,519 mazes where all four failed, all seven failed at least once on <b>${num(g.distinct_misses)}</b> and twice on <b>${num(g.both)}</b>. Of the ${num(g.misses[0])} first-draw failures, ${pct(100*g.both/g.misses[0])} persisted when only the three retries changed. Because the four original answers stay fixed, this measures repeatability under partial resampling.`:'Both draws train the same specialist. Their failure counts are recorded after collection.'}</p>
 <div class="callout"><b>Independent test · ${num(study.fresh.rows)} new mazes · scored on 22 December</b><p>Each maze admits multiple shortest paths. We score any valid shortest route preserving all other cells, plus exact agreement with a single stored reference. Wall layouts were checked against ${num(study.fresh.excludes)} earlier layouts including rotations and reflections. This generated dataset is separate from the public 1,000-maze benchmark.</p></div>
 ${study.jobs.filter(j=>j.arm.startsWith('eval')).map(j=>`<p>Evaluation job ${esc(j.id)} · ${esc(j.state.toLowerCase())} · ${num(j.progress?.batches||0)} of ${num(j.progress?.total_batches||4096/Number(j.bank))} batches</p>`).join('')}
 <details><summary>How the specialist changes the energy</summary>
 <p>A lower energy is a state the solver prefers. Ordinary EBR takes a noisy step downhill, then normalizes the state. C5 retrieves four spatial summaries from each earlier trajectory. Each site combines them with local changes in symbol probabilities and the specialist’s readings from steps 2, 4 and 6.</p>
 <p>At step six it produces eight numbers per site. For the next 24 updates those numbers weight eight learned features of the <em>current</em> state. The sum changes the energy and hence the direction of descent. A fixed bonus based only on the seven earlier answers would have zero derivative with respect to the current state. The live features are essential.</p>
 <p>Each writer and its projection have 61,868 trainable parameters in total. Calibrate the common scale once on training inputs. Aim for a root mean square (RMS) change of 0.05 in the first updated state after rounding and normalization. Keep the underlying solver weights fixed. The private control has the same parameter shapes. Its 18 history-difference inputs are zero, so 576 connections receive no task gradient.</p></details>
 <details><summary>Training examples, loss and controls</summary>
 <p>Sample four layouts where all four original attempts failed, two with mixed outcomes and two where all four succeeded. For each layout choose one of the two sets of three additional retries. C5 and private give weight 1 if both teams succeeded, 5 if only the other team failed, 13 if only the visible team failed and 17 if both failed. The standard model uses weight 1 throughout.</p>
 <p>For supervision choose the nearest verified grid by number of differing cells, considering the reference, the specialist itself, an untouched release using the same noise and the seven prior grids. Minimize summed negative log likelihood at step 42 plus one tenth of the loss at step 30. AdamW warms up for 200 updates to 0.00035 and decays to 0.000035. We evaluate the final moving average with decay 0.995.</p>
 <p>Two additional controls fill slot eight with the unmodified release or another C3 worker. A practical competitor runs eight C3 workers together. The main comparison needs at least 20 layouts where full and private disagree on rescue and a positive lower bound for a 95% paired interval. The study also checks whether a conditional gain harms the overall answer rate.</p></details>
 <details><summary>Compute and job history</summary>
 <p>Eight attempts of 42 steps cost 336 solver updates. The two logical waves have depth 84. On one GPU the implementation runs the two different first-wave checkpoints separately, giving 126 sequential steps. Eight independent C3 attempts can run at depth 42. We time complete calls at batch 16 and count cached comparisons separately.</p>
 <p>Jobs 9794936, 9795125 and 9795126 were replaced before starting, using zero GPU time. A code review found that frozen data collection also disabled the solver’s required startup gradient check. The new job enables that check. The scheduling limit counts pending jobs too.</p></details>
 <p>${href('experiments/cooperative/C5_REVIEW.md','Earlier experiments and alternatives')} · ${href('experiments/cooperative/C5_LOCK.md','Protocol')} · ${href('experiments/cooperative/c5_model.py','Model')} · ${href('experiments/cooperative/evidence/c5.json','Training records')} · ${href('experiments/cooperative/evidence/c5_fresh.json','Layout audit')}</p></section>`
}

function c4Progress(){
 const study=C3.c4;if(!study)return '';
 const j=study.jobs.at(-1),v=j.trace||[],last=v.at(-1),d=j.done;
 const max=Math.max(1,...v.map(x=>x.loss));
 return `<section class="card nCard wide" id="c4"><div class="kicker">C4 · Generated Maze · seed 17 · ${esc(study.checked)} UTC</div>
 <div class="nByline"><h2>Training a worker to choose its advice</h2>${v.length?'<button class="quiet" id="c4CSV">Writer training ↓</button>':''}</div>
 <p>We freeze the solver learned by C3’s private arm at update 6,000. A donor is one of the four original attempts. Each of these takes 42 steps using a frozen Energy-Based Reasoner (EBR) continued for 12,000 updates. Four new workers each take 42 steps using the frozen private solver. At step 6 each worker chooses no write, its own history, or one of the four earlier histories. The new writer changes up to 72 input positions for steps 7–18. The router predicts whether each change will improve the final choice. We keep the original four attempts and the existing energy-free reader. The solver uses additional generated mazes, outside the standardized benchmark.</p>
 <div class="nSeeds"><article class="card nCard"><h3>1 · Learn the writes</h3><p>${num(last?.step||0)} / 3,200 updates. Each batch has four layouts, including two where all four donors failed. During this stage we assign the actions randomly. The curve tracks the training objective.</p>
 ${v.length>1?`<svg width="100%" viewBox="0 0 300 68" role="img" aria-label="Writer objective by training update"><path stroke="#dce4df" d="M4 6H296 M4 60H296"/><polyline fill="none" stroke="#0b6d59" stroke-width="1.7" points="${v.map(p=>(4+292*p.step/3200)+','+(60-54*p.loss/max)).join(' ')}"/></svg><p class="sub">${val(v[0].loss,2)} → ${val(last.loss,2)} · Training only</p>`:''}</article>
 <article class="card nCard"><h3>2 · Learn the choice</h3><p>Freeze the writer. Replay all actions for 2,048 training mazes under two noise draws. Estimate the change in group success relative to using the worker’s own history. Each maze stays together when fitting the two folds that supply teammate decisions.</p>${j.signal?`<p><b>${num(j.signal.varied_layouts[0])} / 2,048</b> mazes had any difference in returned success across the alternatives.</p>`:''}</article>
 <article class="card nCard"><h3>3 · Test on reserved layouts</h3><p>Compare the learned choice with private advice and with reassigned scores. Look for at least 12 net additional correct returns out of 560 against each, gains on both draws, and at least 20 informative layouts. Check the cost on mixed and ordinary cases.</p></article></div>
 <details><summary>Which data, weights and losses were used?</summary>
 <p>Start from the seed-17 private solver and remove the C3 controller. Keep its adapted energy layers, the original decoder, embeddings and existing reader frozen. A history is the probability of each symbol at each site at steps 18, 30 and 42 for donors or 2, 4 and 6 for workers. Eight learned queries and local differences between those probabilities determine the update.</p>
 <p>The writer has ${num(j.parameters)} parameters. Sample from 40,960 training layouts with replacement. Each batch contains two failures of all donors, one mixed case and one uniformly chosen layout. The loss is the negative log probability of a nearest valid grid at step 42 plus 0.15 times the loss at step 18. Correct attempts get one quarter weight and the off action gets zero. AdamW warms up for 200 updates to 0.0005 then decays to 0.00005. Freeze the final moving average with decay 0.99.</p>
 <p>The router${d?' has '+num(d.router_parameters)+' parameters and':''} trains for 24 epochs at batch 64. Use 1,024 layouts where the four donors failed, 512 mixed and 512 where all succeeded. These come from the writer’s fitting pool. For each action, estimate the benefit over writing from the worker’s own history. Half of the target averages over the 216 possible teammate choices. Half uses teammate predictions from a head trained on the opposite fold. Only the routing head is trained on separate folds. It predicts three quantities, weighted 1 for returned success, 0.5 for availability and 0.15 for worker success. At inference only predicted returned success chooses the action.</p>
 <p>For evaluation, the failed and mixed groups use different rows from a reserved set of 8,192 layouts. The ordinary group comes from the development file. These groups have been used in earlier studies. No held-out C3 test cases were used.</p></details>
 <p>Job ${esc(j.id)} · ${esc(j.state.toLowerCase())} · ${val(j.seconds/60,1)} minutes on one GH200 · four-hour ceiling. ${j.audit?'GPU checks passed for the unchanged solver, gradient replay, source access and action reconstruction.':''} ${j.collection?`Most recent replay stage · ${esc(j.collection.part)} · ${num(j.collection.layouts)} / ${num(j.collection.total)} layouts.`:''}</p>
 ${d?`${study.verification?`<div class="callout"><b>The current set of choices falls short of the screening threshold.</b><p>On the 280 mazes where all four donors failed, the learned router returned ${d.screen.failed.methods.router.returned.hits} correct answers across 560 continuations. Even perfect hindsight could return only ${d.screen.failed.replay.oracle_success[0]}, far short of the ${12+Math.max(...['private','scrambled'].map(k=>d.screen.failed.methods[k].returned.hits))} needed to clear both comparisons. These are familiar development sets. This one seed cannot establish equivalence or benchmark performance.</p></div>`:''}
 <div class="nByline"><h3>What changed after training?</h3><label>Development set <select class="quiet" id="c4Split"><option value="failed">All four donors failed</option><option value="mixed">Some donors succeeded</option><option value="natural">Ordinary development</option></select></label></div>
 <div id="c4Compare"></div><p>With live donors, the system took ${val(d.cost.ms,2)} ms per maze averaged across 256 mazes on one GH200 at batch eight after a warmup, including donor energy computation and ranking. Two waves of 42 steps give depth 84 and 336 total solver updates. The training replay is excluded from deployment.</p>`:'<p><b>No final C4 comparison yet.</b> This is a one-seed development screen. The fresh C3 test remains separate.</p>'}
 ${c4Probe(j.probe)}
 <p>${study.verification?`<b>Next test</b> · Train the writer to generate a solution when the other attempts fail. Give a private writer the same training budget and compare both with independent restarts. Look for more newly solved cases on fresh noise before fitting another router.</p><p>${href('experiments/cooperative/C4_RESULTS.md','Results and interpretation')} · ${href('experiments/cooperative/c4_verify.py','Verification')} · `:''}${href('experiments/cooperative/C4_LOCK.md','Training protocol')} · ${href('experiments/cooperative/c4_model.py','Writer')} · ${href('experiments/cooperative/c4_learn.py','Router training')} · ${href('experiments/cooperative/evidence/c4.json','Job records')}</p></section>`
}

function cooperative(id){
 content.innerHTML=breadcrumb('main','Main results','C3 · Generated Maze')+intro('Architecture study · Generated Maze · 22 December 2026','Can a solver use a second opinion twice?','A solver may commit to an unhelpful route early. We give four new attempts a chance to reconsider while they are still solving. The test asks whether having several earlier attempts to consult helps more than having just one.',`<a class="action" href="#program">Original-data study →</a>`)+
 `<div class="callout"><b>${c3summary()} · both evaluations verified</b><p>This experiment uses additional generated mazes and verified training routes. The separate public Maze-Hard study starts from random weights on the original 1,000 training layouts.</p></div>
 ${heldOutC3()}
 <div class="nByline"><h2>One maze through the system</h2>${href('experiments/cooperative/LOCK.md','Protocol frozen before training')}</div>
 <div class="nSeeds"><article class="card nCard"><div class="kicker">01 · Preserve</div><h3>Keep four complete attempts</h3><p>Four independent starts of a frozen Energy-Based Reasoner (EBR) each take 42 steps. Save their answers and the probabilities assigned to each symbol at every position after steps 18, 30 and 42. A history is this sequence for one attempt.</p></article>
 <article class="card nCard"><div class="kicker">02 · Revise or explore</div><h3>Give four new starts two reads</h3><p>After steps 6 and 24, a small transformer can temporarily change how the solver sees up to 72 of 900 cells. It learns where and how strongly to intervene. The solver keeps its reasoning state and finishes with 12 ordinary steps.</p></article>
 <article class="card nCard"><div class="kicker">03 · Choose</div><h3>Return one of eight answers</h3><p>A frozen reader scores each grid against the maze. It ignores solver energy so changes in energy calibration cannot drive the result. Preserving the originals protects the set of available answers. The reader can still make a worse choice.</p></article></div>
 <details class="primer"><summary>What does a read change, and what is learned?</summary>
 <p>At step 6 the controller sees its own symbol probabilities from steps 2, 4 and 6. At step 24 it sees steps 20, 22 and 24. It also sees the change in its hidden state, the input and a random vector identifying this start. Each of four attention heads can weight entire histories or take a zero message. A head uses the same weight for that history across the board, then retrieves local features at matching positions.</p>
 <p>The controller adds a vector to chosen cell embeddings for steps 7–18 and again for 25–30. Steps 19–24 and 31–42 use the original input. Nothing forces disagreement, a copy, a restart or a particular puzzle move. Preservation, revision and exploration describe possible effects of the update. They are not three labeled actions.</p>
 <p>The script executes two waves with a serial depth of 84 solver steps. Total work is 8 × 42 = 336 descents per maze, plus two batched controller calls and the reader. Independent retries could run at depth 42. The held-out timer includes both waves and selection.</p>
 ${href('experiments/cooperative/controller.py','Controller')} · ${href('experiments/cooperative/rollout.py','Solver integration')}</details>
 <div class="nGrid wide"><article class="card nCard"><div class="kicker">Motivation · earlier study</div><h2>One history looked promising</h2>
 <p>On 16,384 different generated mazes, the earlier frozen solver accepted one temporary intervention. Strict success averaged <b>98.425%</b> with private guidance, <b>98.654%</b> with one history and <b>98.453%</b> with two. The preplanned two-history comparison failed. The one-history lead was identified after scoring.</p>
 <p>C3 adds a second read and adapts the recipient solver alongside the controller. It also changes the reader and training signal. Compare C3 variants on the same new examples before drawing conclusions.</p>${href('experiments/recovery_generator/OUTCOMES.md','Earlier comparison')} · <a class="text" href="#program/revision">Separate C2 editor →</a></article>
 <article class="card nCard"><div class="kicker">Current experiment · matched controls</div><h2>Only the available histories change</h2>
 <p><b>Own history.</b> Each new attempt consults itself. This measures what the same trained controller and adaptable solver can do without communication.</p>
 <p><b>One history.</b> Each new attempt is assigned a different original attempt. It reads that same one both times. This is the primary baseline.</p>
 <p><b>Four histories.</b> Every new attempt can choose among all four original attempts at both reads. We train each variant separately, matching initialization, layouts, random draws, parameters and schedule.</p></article></div>
 <div class="nByline"><h2>Training on Isambard</h2><button class="quiet" id="c3CSV">Training records ↓</button></div>
 <p class="nIntro">Each job fits seed 17, then 53 on one GPU. Switch seeds to inspect the two independent continuations. ${C3.checked?'Snapshot at '+esc(C3.checked)+' UTC.':''}</p>
 <label class="sub">Solver seed &nbsp;<select id="c3Seed">${options([['17','17'],['53','53']],'17')}</select></label>
 <div class="nSeeds" id="c3Fits"></div>
 <p class="nNote">The plots show mean negative log probability of a complete target grid over the latest logged training interval. Lower means closer to the training target. Targets can differ across variants and the sampled batches deliberately contain many failures. Do not rank methods by this plot. Estimates use the recent rate, which can include development checks. They exclude the held-out comparison and queue time.</p>
 <div class="callout"><b>All six C3 fits reached 6,000 updates.</b><p>On 128 difficult development mazes per seed, the four-history model rescued 114 with seed 17 and 104 with seed 53. Turning its guidance off gave exactly the same totals. On seed 53 it led the private model by four rescues. The gap was three with both controllers off. The difference between trained solvers could explain much of that lead. This is why <a class="text" href="#cooperative/c4">C4 freezes the solver</a>.</p></div>
 <div id="c3Dev"></div>
 <section class="card nCard wide"><div class="kicker">C3 · Interpreting the development checks</div>
 <h2>Why can different workers produce the same score?</h2>
 <p>After 6,000 updates on seed 17, all three systems rescued 114 of the 128 mazes where all four protected attempts failed. On the full enriched set of 256 mazes, the four-history system produced 914 correct individual worker answers out of 1,024. With the guidance writes switched off it produced 913. Both returned 242 correct answers. Equal totals can hide different rescues and losses.</p>
 <p>Training can improve the solver’s weights even when it later ignores its peers. An edit that helps one worker can also be redundant if another worker solves the maze. We counted actual edits after rounding, changed answers, newly available solutions and the final reader's gains and losses separately. ${href('experiments/cooperative/flow.py','Diagnostic code')}</p></section>
 <section class="card nCard wide"><div class="kicker">C4 · Design · one decision per worker</div>
 <h2>Can a worker predict whose advice will help?</h2>
 <p>Imagine the same worker six steps into solving the same maze. It can leave its input alone, use its own history or take advice from one of four earlier attempts. The router predicts which of these six choices will improve the final answer. At deployment it follows one choice and finishes at step 42.</p>
 <div class="nSeeds"><article class="card nCard"><h3>1 · Read separately</h3><p>Learn where to look in each history. Keep each donor’s evidence separate until the worker has scored the choices. Apply the chosen change at steps 7–18, then finish with the original input.</p></article>
 <article class="card nCard"><h3>2 · Compare endings</h3><p>During training, replay all six actions from exactly the same state and with identical future noise. Four workers produce 24 endings. Combining them gives 1,296 possible sets, each with the same four protected answers.</p></article>
 <article class="card nCard"><h3>3 · Test the choice</h3><p>Measure whether knowing the donor improves the returned answer on new draws. Scramble which score belongs to which donor while keeping all candidate actions. If the gain survives, the benefit may come from the updates themselves.</p></article></div>
 <p>At each position the writer sees the difference between the selected history and the worker’s own predictions. Eight learned queries also look for evidence elsewhere in that history. The deployed worker executes only one continuation. During training, the 1,296 combinations come from the same maze and count as one observation.</p>
 ${href('experiments/cooperative/C4.md','Design and decisions')} · ${href('experiments/cooperative/ARCHITECT.md','Architect')} · ${href('experiments/cooperative/CRITIC.md','Critic')} · ${href('experiments/cooperative/joint_credit.py','Joint replay')}</section>
 ${c4Progress()}
 ${c5Progress()}
 ${coverageReview()}
 ${c6Progress()}
 <details class="primer"><summary>Which model, data, supervision and optimizer?</summary>
 <p>Start from the public Maze EBR continued for 12,000 updates on 32,768 generated layouts. The scoring network is the matching 9,600-update reader trained without energy. The four original attempts, the reader and the recipient input and output layers stay fixed. Only the recipient energy layers and 279,729-parameter controller learn.</p>
 <p>For each of 6,000 updates draw four layouts from a pool of 40,960 with replacement. Two have no successful original, one has a mix of successes and failures, and one is uniform. The hard subsets contain 1,519 and 1,358 layouts for seeds 17 and 53. Frequent reuse is why a fresh evaluation matters.</p>
 <p>During training, a verifier certifies complete paths. A worker learns from the closest correct grid among the reference and valid attempts. If all originals failed, the loss puts more weight on getting at least one recipient right. Removing each new answer in turn reveals which ones rescued the choice or spoiled it. Those workers get stronger supervision. The model never receives these labels at inference.</p>
 <p>AdamW peaks at 0.00035 for the controller and 0.000003 for the energy layers after 300 warmup steps. Cosine decay ends at one tenth of peak. We evaluate the final moving average with decay 0.995. Checkpoints on 256 natural development mazes and 256 deliberately difficult or mixed cases are diagnostic only.</p>
 ${href('experiments/cooperative/credit.py','Training loss')} · ${href('experiments/cooperative/c3train.py','Trainer')}</details>
 <section class="card nCard wide"><div class="kicker">C3 · Held-out decision · complete</div><h2>Did sharing find a solution or just change the choice?</h2>
 <p>All three training jobs completed successfully. We verified all six checkpoint hashes. Jobs 9787148 (seed 17) and 9793902 (seed 53) use the original protocol. Both jobs covered the full set. The four-history model failed the comparison with one history on both seeds.</p>
 ${C3.c5?`<p>Last check ${esc(C3.c5.checked)} UTC · ${C3.c5.c3.map(j=>`seed ${j.seed} · ${esc(j.state.toLowerCase())} · ${num(j.batches||0)} / 2,048 batches`).join(' · ')}</p>`:''}
 <p>Test the two fits on the same ${num(C3.fresh.rows)} new generated mazes. All admit multiple shortest routes. <b>Strict success</b> requires a shortest route with every other token preserved. <b>Exact</b> requires the particular stored grid. <b>Availability</b> means any of the eight attempts achieved strict success.</p>
 <p>Compare four histories with one first, then with private guidance. For a positive claim, both fits must improve in strict success and the 95% interval must lie above zero. Resample whole mazes 50,000 times keeping the two fits paired. A gain in generation also requires better availability. Report lost answers as well as rescues.</p>
 <p>Run ordinary retries too. Disable guidance, partially shuffle the links between positions or average histories in the trained four-history system as diagnostics. These changes test sensitivity. A separately trained average-history model would be needed to isolate the value of keeping each attempt intact.</p>
 ${href('experiments/cooperative/evidence/fresh.json','Layout audit')} · ${href('experiments/cooperative/evaluate.py','Evaluation code')}</section>`;
 const show=()=>{$('#c3Fits').innerHTML=C3.jobs.map(j=>c3item(j,Number($('#c3Seed').value))).join('')||'<p>Waiting for a free job slot.</p>';$('#c3Dev').innerHTML=c3dev(Number($('#c3Seed').value))};
 $('#c3Seed').onchange=show;show();
 if($('#c4CSV'))$('#c4CSV').onclick=()=>csv('c4-writer-training',C3.c4.jobs.at(-1).trace);
 if($('#c4Split')){const update=()=>{$('#c4Compare').innerHTML=c4Rows($('#c4Split').value)};$('#c4Split').onchange=update;update()}
 if($('#c5CSV'))$('#c5CSV').onclick=()=>csv('c5-training',C3.c5.jobs.flatMap(j=>(j.trace||[]).map(r=>({job:j.id,arm:j.arm,...r}))));
 $('#c5Pair').onchange=()=>{$('#c5Difference').innerHTML=compareEighth($('#c5Pair').value)};
 $('#sixPair').onchange=()=>{$('#sixDifference').innerHTML=sixComparison($('#sixPair').value)};
 $('#sixScoresCSV').onclick=()=>csv('c6-development',sixResultRows());
 if($('#c6CSV'))$('#c6CSV').onclick=()=>csv('c6-training',C3.c6.jobs.flatMap(j=>(j.trace||[]).map(r=>({job:j.id,arm:j.arm,...r}))));
 if(id==='c6')$('#c6')?.scrollIntoView();
 if(id==='coverage')$('#coverage')?.scrollIntoView();
 if(id==='repeats')$('#repeatStudy')?.scrollIntoView();
 if(id==='c5')$('#c5')?.scrollIntoView();
 if(id==='c4')$('#c4')?.scrollIntoView();
 $('#c3CSV').disabled=!C3.jobs.some(j=>j.fits.some(f=>f.points.length));
 $('#c3CSV').onclick=()=>csv('c3-training',C3.jobs.flatMap(j=>j.fits.flatMap(f=>f.points.map(({counts,dev,...p})=>({checked:C3.checked,job:j.id,arm:j.arm,seed:f.seed,...p,...counts})))));
}

const benchMaze=k=>named(D.official.groups.find(g=>g.id==='maze'),k);
const repMaze=k=>named(ROB.maze.natural,k);
const paperScore=id=>esc(D.published.find(p=>p.id===id).score);
const nStates=()=>[...new Set(N.jobs.map(j=>j.state))].map(s=>N.jobs.filter(j=>j.state===s).length+' '+s.toLowerCase()).join(' · ');
const nLink=()=>`<a class="nLink" href="#program"><div><span class="kicker">Original data · Maze-Hard · ${esc(a3time().slice(0,16))} UTC</span>
 <strong>${N.score?'Maze-Hard · Three solvers and five selection rules':N.evaluate?'Three-seed EBR results and reader audit':'Three fresh EBR training runs'}</strong><span>1,000 training mazes · 50,000 updates per seed · no extra puzzles</span></div>
 <div><b>${N.score?'1,000 test mazes':esc(nStates())}</b><span>Protocol & progress →</span></div></a>`;
const nRate=(name,row)=>`<tr><th scope="row">${esc(name)}</th><td>${pct(row.exact)}</td><td>${pct(row.strict)}</td><td>${val(row.ms,2)}</td></tr>`;
function nTable(rows){return `<div class="nScroll"><table class="nTable"><thead><tr><th>Rule</th><th>Exact</th><th>Strict</th><th>ms</th></tr></thead><tbody>${rows.map(a=>nRate(...a)).join('')}</tbody></table></div>`}
const switchLabels={continued_full:'Full reader',continued_mode:'Voting',continued_archive:'Lowest energy',continued_gain:'Selective depth',two:'Two continued solvers',mixed:'Public + continued solver',consensus:'Consensus',identity:'Original view',no_energy:'Frozen EBR reader'};
function transitions(){
 const which=$('#nCohort').value, transfer=which==='transfer',d=N.transitions[which];
 const p=d.pairs[Number($('#nComparison').value)],m=p.matrix;
 const [b,a]=[p.baseline,p.tested].map(k=>switchLabels[k]);
 const labels=['Failed strict','Other shortest','Exact grid'];
 const delta=(x)=>x===0?'0':(x<0?'−':'+')+num(Math.abs(x));
 const net=p.net_exact_from_failures+p.net_exact_from_ties;
 const text=transfer?'Four frozen readers score the same eight FPRM views independently. We count each fixed-rule decision four times, once per reader.':which==='fresh'?'Two continued EBR fits each made a decision on every maze.':'Two deployments per layout on the same public test file. Earlier studies examined these layouts.';
 const same=p.baseline==='two'?'Four public and four continued attempts replace four attempts from each of two continued EBR fits. The candidate sets change. Both read at step 42.':p.tested==='continued_gain'?'The selective method chooses which puzzles to continue. Only those continued to full depth can use all 24 grids.':transfer?'Each selection uses the predictions described in the FPRM transfer experiment below. The original view simply takes the untransformed answer.':'All rules choose among the same 24 candidate grids after 42, 84 and 168 steps.';
 const detail=d.reader&&p.tested===d.pairs[0].tested?`<p><b>What can ranking still fix?</b> Among ${num(p.total)} decisions, the reader missed ${num(d.reader.strict.overlooked)} available strict solutions and ${num(d.reader.exact.overlooked)} available exact grids. No candidate satisfied strict scoring in ${num(d.reader.strict.absent)} decisions. The reference was absent in ${num(d.reader.exact.absent)}.</p>`:'';
 $('#nMatrix').innerHTML=`<p class="sub">${num(d.layouts)} layouts · ${num(p.total)} paired decisions. ${text} ${same}</p>
 <div class="nGrid"><div><h4>Rows · ${b} &nbsp; / &nbsp; Columns · ${a}</h4>
 <div class="nScroll"><table class="nTable moves"><thead><tr><th>Decisions</th>${labels.map(l=>`<th>${l}</th>`).join('')}</tr></thead>
 <tbody>${m.map((row,i)=>`<tr><th scope="row">${labels[i]}</th>${row.map((v,j)=>`<td class="${i===j?'tie':i*j?'switch':i>j?'loss':'win'}" title="${labels[i]} → ${labels[j]}">${num(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
 <p class="sub">For example, the top right cell counts ${num(m[0][2])} decisions where ${b.toLowerCase()} failed the strict test and ${a.toLowerCase()} matched the reference. The diagonal counts unchanged grades, even if the answer changed.</p></div>
 <div><h4>What changed when we used ${a.toLowerCase()}?</h4>
 <p><b>Strict success</b> gained ${num(p.strict_gain)} decisions and lost ${num(p.strict_loss)}. Net change <b>${delta(p.strict_gain-p.strict_loss)}</b>.</p>
 <p><b>Exact match</b> changed by <b>${delta(net)}</b> decisions. Switches between a failed grid and the reference contributed ${delta(p.net_exact_from_failures)}. Switches between two valid routes contributed ${delta(p.net_exact_from_ties)}.</p>${detail}</div>
 </div><div class="nByline"><span class="sub">Descriptive analysis of previous runs · repeated decisions share puzzles</span>${href('experiments/normalized/evidence/transitions.json','Counts by fit')}</div>`
}
function switchOptions(){
 const pairs=N.transitions[$('#nCohort').value].pairs;
 $('#nComparison').innerHTML=options(pairs.map((p,i)=>[i,switchLabels[p.baseline]+' → '+switchLabels[p.tested]]),0);
 transitions()
}
function switchPanel(){return `<section class="card nCard nSwitch">
 <div class="kicker">Error analysis · archived decisions</div><h3>Did we find a valid route or choose a different valid one?</h3>
 <p>Every original Maze-Hard puzzle has several shortest routes. “Other shortest” means a valid grid that differs from the reference. “Failed strict” includes an incorrect route or a change outside it. A better grade here can come from selecting an existing answer.</p>
 <div class="nSelectors"><label>Evaluation set<select id="nCohort"><option value="fresh">EBR · 3,072 generated mazes</option><option value="public">EBR · 1,000 public test mazes</option><option value="transfer">FPRM · 8,192 generated mazes</option></select></label>
 <label>Baseline → tested method<select id="nComparison"></select></label></div>
 <div id="nMatrix" aria-live="polite"></div></section>`}
function home(){
 const f=repMaze('continued_full'),a=repMaze('continued_gain'),m=repMaze('continued_mode');
 const t=S.transfer,b=S.budget;
 const pick=k=>named(t,k), arm=k=>named(b,k);
 const missed=Math.round(ROB.maze.natural.available_pct.strict*f.total/100)-f.counts.strict;
 content.innerHTML=intro('Maze-Hard   /   Research overview','Learning which attempts to trust','A solver tries several routes through the same maze. A reader scores the proposed grids. A separate model can decide which puzzles deserve more steps. Can we also learn to repair an answer when every attempt fails?',`<a class="action" href="#scoreboard">Benchmark scores →</a>`)+
 nLink()+c3link()+`${N.score?`<section class="card nCard wide"><div class="kicker">Original data · Public Maze-Hard · 21 December 2026</div>
 <div class="nByline"><h2>Which reader helps after standard EBR training?</h2><a href="#program" class="text">All five methods and training curves →</a></div>
 <p>Each of three solvers trained on the original 1,000 mazes for 50,000 updates. On 1,000 separate test mazes, each supplied 24 grids from eight attempts read at steps 42, 84 and 168. Our multiscale reader and a local patch reader received the same training examples from ten checkpoints and selected from the same grids.</p>
 <p><b>Reference exact match</b> averaged ${pct(N.score.rows[0].mean.exact)} with multiscale features, ${pct(N.score.rows[1].mean.exact)} with local patches and ${pct(N.score.rows[3].mean.exact)} with minimum energy. Multiscale versus local changed ${N.score.metrics.exact.gains} wrong choices to right ones and ${N.score.metrics.exact.losses} right choices to wrong ones across 3,000 decisions. ${N.score.passes?'The registered comparison favors multiscale processing.':'The registered comparison does not establish a multiscale advantage.'}</p></section>`:''}<section class="nOverview">
 ${coverageReview()}
 <div class="nByline"><h2>Earlier results with extra training data</h2><a href="#robustness/natural" class="text">All methods & paired tests →</a></div>
 <p class="nIntro">On <b>3,072 new generated mazes</b>, two independently continued Energy-Based Reasoners (EBR) each made eight attempts per maze. That gives 6,144 decisions. The first two comparisons share those starts. These experiments used <b>extra training data</b>.</p>
 <div class="nGrid">
 <article class="card nCard"><div class="kicker">01 &nbsp; Choose an answer</div>
 <h3>${signed(f.strict-m.strict)} points in strict success</h3>
 <p>Voting picks the most frequent full grid. The reader learns which grids look correct from the input maze and proposed answer. Both see the same 24 grids.</p>
 ${nTable([['Voting',m],['Lowest energy',repMaze('continued_archive')],['Reader',f]])}
 <p>Of ${num(f.total-f.counts.strict)} reader failures, ${num(f.total-f.counts.strict-missed)} had no valid candidate. Only ${missed} could be fixed by better ranking alone.</p>
 <a href="#robustness/natural" class="text">See what changed on the same puzzles →</a></article>
 <article class="card nCard"><div class="kicker">02 &nbsp; Allocate extra steps</div>
 <h3>${val(100*(1-a.ms/f.ms),1)}% less execution time</h3>
 <p>After 42 steps a predictor estimates the benefit of continuing each maze. Only five of every sixteen go to 168 steps. The same reader chooses the final answer.</p>
 ${nTable([['Full depth',f],['Selective',a]])}
 <p>Mean solver steps fell from ${num(f.total_steps)} to ${num(a.total_steps)}. Exact match gained 7 and lost 9 decisions. We saw no strict switches. Equivalence remains unproven.</p>
 <a href="#study/frontier" class="text">See the separate depth experiment →</a></article>
 </div>
 <p class="nNote"><b>Exact</b> requires matching the entire reference grid. <b>Strict</b> accepts any shortest route if all other cells stay unchanged. <b>ms</b> is synchronized time per maze on a GH200 at batch 16, including selection. One percentage point means one extra success per hundred decisions.</p>
 <details class="primer"><summary>How were these models trained? What does each one see?</summary>
 <div class="primerFlow"><div><h4>Energy-Based Reasoner (EBR)</h4><p>We continued the public weights for 12,000 updates on 32,768 generated training layouts. EBR refines a state by following its learned energy gradient. Eight independent noise draws produce different attempts. Read each at 42, 84 and 168 updates. The full run costs 8 × 168 = 1,344 solver steps.</p></div>
 <div><h4>Reader and baselines</h4><p>The reader trained for 9,600 updates on predictions from 16,384 additional layouts, with correctness labels. It combines local patterns with larger regions. It only returns an existing grid. Lowest energy uses EBR’s own scalar. Voting counts duplicates and breaks ties by confidence, then order.</p></div>
 <div><h4>Selective depth</h4><p>The allocation model estimates the chance of fixing a mistake minus the risk of losing a correct answer. Continuing five mazes per batch of sixteen saves 51.6% of solver updates. Time savings depend on hardware and batch size.</p><a class="text" href="#study/frontier/training">Training records →</a></div></div></details>
 </section>${switchPanel()}
 <div class="nGrid">
 <article class="card nCard"><div class="kicker">03 &nbsp; Transfer · 8,192 new generated mazes</div><h3>Does this work with another solver?</h3>
 <p>We froze four readers trained on EBR outputs without energy and applied each to the same eight 400-step attempts of a released Fixed-Point Reasoning Model (FPRM). We rotated and reflected each puzzle, then mapped predictions back. This uses maze symmetries and 3,200 solver steps.</p>
 ${nTable([['Original view',pick('identity')],['Consensus',pick('consensus')],['Frozen reader',pick('no_energy')]])}
 <p>Consensus rewards agreement with the average predicted probabilities. The reader finds more valid routes, yet it often selects a different shortest route from the reference. The original view wins on exact match. We lack a separate timing for each selection rule.</p>
 ${linkStudy('transfer','Examine frozen transfer')}</article>
 <article class="card nCard"><div class="kicker">04 &nbsp; Revise · 16,384 new generated mazes</div><h3>Can a peer help repair a mistake?</h3>
 <p>A private editor revises one attempt from its own history. A paired editor also sees another attempt. Each trained for 16,000 updates on extra data. Four of eight attempts provide predictions at steps 18, 30 and 42. Each editor adds four new grids. A frozen reader chooses among the original and revised grids. Both editors use the same continued EBR attempts.</p>
 ${nTable([['No editor',arm('width8')],['Private',arm('private_16000')],['Paired',arm('paired_16000')]])}
 <p>Each editor won 26 strict decisions against the other. The tie leaves the value of sharing unresolved. We have no separate deployment timings for these longer fits. C3 now tests how to use earlier attempts while the solver is still working.</p>
 <a href="#cooperative" class="text">Explore C3 →</a> · <a href="#study/budget" class="text">Earlier test →</a></article></div>
 <section class="wide"><h2>Keep the comparisons separate</h2><div class="nGrid">
 <div class="card nCard"><h3>Original Maze-Hard benchmark</h3><p>On the 1,000 public test mazes, the released EBR weights with five attempts reached ${pct(benchMaze('release_five').exact)} exact in our earlier evaluation. With additional training data, voting scored ${pct(benchMaze('continued_mode').exact)} and the reader ${pct(benchMaze('continued_full').exact)} on identical grids. Only that last pair isolates selection at inference.</p>
 <a class="text" href="#scoreboard/continued_full/exact/continued_mode">Our full test →</a> · <a class="text" href="#papers/ebr-maze-exact-5x16">Published recipe →</a></div>
 <div class="card nCard"><h3>Sudoku is a separate search study</h3><p>A frozen Tiny Recursive Model uses Sudoku symmetries and a policy for trying digits in an uncertain blank. It tested how to generate alternatives. It provides no evidence yet for a general learned editor. The public comparison uses 422,786 boards and 26 rounds for each two-view policy.</p><a class="text" href="#scoreboard/hybrid/exact/views">Compare both policies →</a></div>
 </div></section>${rbLink()}
 <div class="nByline"><a class="action" href="#archive">Explore all earlier comparisons →</a><a href="#log" class="text">Browse by date →</a><a href="#plan" class="text">Future tests →</a></div>`;
 $("#nCohort").onchange=switchOptions;$("#nComparison").onchange=transitions;switchOptions()
}
function afterLabel(mode){
 const job=(N.downstream||[]).filter(j=>j.mode===mode).at(-1);
 return job?`Job ${esc(job.id)} · ${esc(job.state.toLowerCase())} · ${num(job.seconds)} s used of 5 h`:'Prepared for Isambard'
}
function nJob(j){
 const point=j.points.at(-1),start=j.points.at(-6)||j.points[0];
 const speed=start&&point[1]>start[1]?(point[0]-start[0])/(point[1]-start[1]):0;
 const eta=speed&&j.state==='RUNNING'&&j.steps>=500?Math.ceil((50000-j.steps)/speed/60):null;
 let plot='';
 if(j.points.length>1){
  const losses=j.points.map(p=>p[2]),low=Math.min(...losses),high=Math.max(...losses);
  const x=p=>4+292*p[0]/j.steps,y=p=>6+54*(high-p[2])/(high-low||1);
  plot=`<svg class="nLoss" viewBox="0 0 300 68" role="img" aria-label="Training loss against updates through ${j.steps}"><path stroke="#dce4df" d="M4 6H296 M4 60H296"/><polyline fill="none" stroke="#0b6d59" stroke-width="1.7" points="${j.points.map(p=>x(p)+','+y(p)).join(' ')}"/></svg><div class="sub">Training loss · ${val(losses[0])} → ${val(losses.at(-1))} · range ${val(low)}–${val(high)}</div>`
 }
 return `<article class="card nCard"><div class="spread"><h3>Seed ${j.seed}</h3>${tag(j.state.toLowerCase())}</div><div class="sub">Isambard job ${esc(j.id)} · ${esc(j.version)}</div>
 <progress max="50000" value="${j.steps}" aria-label="Completed updates for seed ${j.seed}"></progress>
 <b>${num(j.steps)} / 50,000 updates</b>
 <p>${j.final?'Final weights saved':eta?'About '+num(eta)+' min left at recent speed':j.state==='PENDING'?'Waiting for a GPU':j.state==='RUNNING'?'Measuring update speed…':'See job record'}</p>
 ${plot}<details><summary>Allocation and checkpoints</summary>
 <p>${num(j.seconds)} seconds used · ${j.minutes} min maximum · 1 GH200. ${j.saved.length?'Saved at '+j.saved.map(num).join(', ')+'.':'No saved weights yet.'}</p>
 <p>${point?'Peak allocated '+val(point[3]/2**30,2)+' GiB. ':''}${speed?val(speed,2)+' recent updates/s.':''}${j.end?' Exit '+esc(j.exit)+'.':''}</p>
 ${j.final?'Final SHA-256 <code>'+esc(j.final)+'</code>':''}</details></article>`
}
function nMeasured(){
 if(!N.evaluate)return '';
 const rows=N.evaluate.rows;
 const title=r=>r.starts===1?'First sample':'Lowest energy of five';
 return `<div class="nByline"><h3>Our independent runs</h3>${href('experiments/normalized/evidence/evaluate.json','Verified measurements')}</div>
 <p>The numbers below use final weights from the three jobs above, with no reader or additional training data. Each fit sees the same 1,000 public test mazes. Values are the mean and sample standard deviation over the three training seeds. The test set has been examined before.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Our EBR</th><th>Depth / total</th><th>Exact</th><th>Any shortest</th><th>Strict</th><th>ms / maze</th></tr></thead><tbody>
 ${rows.map(r=>`<tr><th>${title(r)}</th><td>${r.depth} / ${num(r.total_steps)}</td>${['exact','shortest','strict','ms'].map(k=>`<td>${val(r.mean[k],2)}${k==='ms'?'':'%'} ± ${val(r.sample_sd[k],2)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
 ${N.available?`<h3>How often did the energy score miss a solution?</h3>
 <p>Across 3,000 decisions on 1,000 mazes, the five attempts included an exact match ${pct(N.available.metrics.exact.available_pct)} of the time. The energy rule missed ${num(N.available.metrics.exact.missed)} of those matches. Availability uses labels after prediction and is an upper bound on choosing among those five answers.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Scoring rule</th><th>Available</th><th>Missed</th><th>Gains / losses</th><th>Change in points [95% interval]</th></tr></thead><tbody>
 ${['exact','strict'].map(k=>{const a=N.available.metrics[k];return `<tr><th>${k==='exact'?'Reference exact':'Strict shortest'}</th><td>${pct(a.available_pct)}</td><td>${a.missed}</td><td>${a.gains} / ${a.losses}</td><td>${signed(a.delta_pp)} [${a.ci95.map(x=>signed(x)).join(', ')}]</td></tr>`}).join('')}</tbody></table></div>
 <p>Gains and losses compare the lowest-energy selection with simply returning the first attempt. Both intervals include zero. These descriptive intervals resample mazes 50,000 times keeping the three solver fits together. ${href('experiments/normalized/evidence/availability.json','Paired counts')}</p>`:''}
 <p>Warmed, synchronized execution on a GH200 at batch 1,000. Time covers device input to chosen device answer. Batch time is divided by 1,000. Earlier timings at batch 16 use a different execution setup.</p>
 <details><summary>Each seed, number solved and peak memory</summary>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Method</th><th>Seed</th><th>Exact</th><th>Shortest</th><th>Strict</th><th>ms / maze</th><th>Peak GB</th></tr></thead><tbody>
 ${rows.flatMap(r=>r.by_seed.map(x=>`<tr><th>${title(r)}</th><td>${num(x.seed)}</td><td>${x.counts.exact}</td><td>${x.counts.shortest}</td><td>${x.counts.strict}</td><td>${val(x.ms,2)}</td><td>${val(x.peak_bytes/1e9,2)}</td></tr>`)).join('')}</tbody></table></div></details>`
}
function nAudit(){
 const r=N.reader;if(!r)return '';
 const choice={final_ema:'Use the final weights',uniform_ten_ema:'Use a uniform mix of the ten checkpoints',out_of_fold:'Generate predictions on folds left out of training'};
 return `<h3>${esc(choice[r.recommendation])}</h3>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Seed</th><th>Final mixed</th><th>Mixed at any checkpoint</th><th>Effective layouts</th><th>Mixed at step 168, final</th></tr></thead><tbody>
 ${r.reports.map(p=>`<tr><th>${num(p.seed)}</th><td>${num(p.final.distinct_layouts)}</td><td>${num(p.mixture.distinct_layouts)}</td><td>${val(p.mixture.effective_layouts,1)}</td><td>${num(p.checkpoints.at(-1).last.mixed)}</td></tr>`).join('')}</tbody></table></div>
 <p>At the final checkpoint at least 990 of 1,000 training mazes per fit already have the exact answer in all 24 slots. The earlier checkpoints supply mistakes the reader can learn to distinguish. The ten checkpoints receive equal weight in training. Each reader is paired with its final solver for evaluation.</p>
 <p>A mixed maze has at least one exact and one different proposal among eight starts at steps 42, 84 and 168. A different answer can still be a shortest route. Effective layouts discount repetition when the same mazes supply most of the mixed cases. The mixture needs 250 distinct and 200 effective layouts in every fit.</p>
 <details><summary>Training contrasts at each checkpoint</summary>
 <p>Each entry counts distinct training mazes with at least one exact and one different proposal at that checkpoint. Each column has 1,000 possible layouts.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Solver updates</th>${r.reports.map(p=>`<th>Seed ${num(p.seed)}</th>`).join('')}</tr></thead><tbody>
 ${r.reports[0].steps.map((t,i)=>`<tr><th>${num(t)}</th>${r.reports.map(p=>`<td>${num(p.checkpoints[i].all.mixed)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>${href('experiments/normalized/evidence/reader.json','Full audit')}</details>`
}
const armLabel={full:'Multiscale',local:'Local patches',scalar:'Counts only',energy:'Lowest energy',vote:'Whole-grid vote'};
const a3time=()=>N.score_job?.checked||N.selector_job?.checked||N.checked;
const meanA=v=>v.reduce((a,b)=>a+b,0)/v.length;
const ppA=v=>(v>0?'+':'')+val(v,3)+' pp';
function selectorTraining(){
 const t=N.selector;if(!t)return '';
 const curves=t.fits, kinds=['full','local','scalar'], job=N.selector_job;
 const domain=Math.max(...curves.flatMap(f=>f.points.map(p=>p.loss)))*1.02;
 const selected=f=>`<tr><th>${f.seed} · ${armLabel[f.kind]}</th><td>${num(f.reserved.exact)}</td><td>${num(f.reserved.energy)}</td><td>${num(f.reserved.available)}</td><td>+${f.reserved.gain} / −${f.reserved.loss}</td><td>${val(f.train_seconds,1)} s</td><td>${val(f.peak_bytes/2**30,2)}</td></tr>`;
 return `<section class="card nCard wide" id="a3train"><div class="kicker">A3 · Reader training · ${esc(job.end.replace('T',' '))} UTC</div>
 <div class="nByline"><h2>How nine readers learned from ten checkpoints</h2><button class="quiet" id="a3CSV">Training curves ↓</button></div>
 <p>Each of the three original EBR solvers supplies its own set of predictions at 5,000, 10,000, …, 50,000 training updates. We fit three small scorers separately per solver. Each sees a mixture of easy and difficult decisions. The ten snapshots make training examples. At test time only the final solver runs.</p>
 <p>We use the same 800 training mazes for all readers. In each update, sample one maze per checkpoint. For that maze the reader scores all 24 outputs of a single checkpoint. Training rewards matching the supplied answer. Each scorer sees every maze at every checkpoint 12 times. Within each seed, all three follow the same sample order. The other 200 layouts stay out of reader fitting at every checkpoint.</p>
 <div class="nSeeds">${kinds.map(k=>`<article class="card nCard"><h3>${armLabel[k]}</h3><span class="sub">${num(curves.find(f=>f.kind===k).parameters)} parameters</span>
 <svg viewBox="0 0 300 106" width="100%" role="img" aria-label="Training loss against 9,600 updates for all three seeds">
 <path stroke="#dce4df" d="M25 9H296 M25 48H296 M25 88H296"/><g fill="#64736a" font-size="10"><text x="0" y="13">${val(domain,1)}</text><text x="9" y="90">0</text><text x="25" y="102">0</text><text x="263" y="102">9,600</text></g>
 ${curves.filter(f=>f.kind===k).map((f,i)=>`<polyline fill="none" stroke="${['#0b6d59','#b66527','#5952a9'][i]}" stroke-width="1.8" points="${f.points.map(p=>(25+271*p.step/9600)+','+(88-79*p.loss/domain)).join(' ')}"><title>Fit ${f.seed} · last loss ${val(f.points.at(-1).loss)}</title></polyline>`).join('')}</svg></article>`).join('')}</div>
 <p class="sub"><b style="color:#0b6d59">● 17</b>　<b style="color:#b66527">● 53</b>　<b style="color:#5952a9">● 107</b>　Average training loss per 300 updates, common vertical scale. Lower is better on the training objective. The ranking terms need a mix of correct and incorrect answers. Loss alone cannot identify the best test reader.</p>
 <details><summary>Training recipe, supervision and compute</summary>
 <p>Start from a preference for lower solver energy. On distinct whole answers, combine binary classification, a pairwise ranking loss weighted 0.6 and a penalty for assigning little probability to exact matches weighted 0.35. No path checker supplies labels. AdamW warms up for 400 updates to 0.001 then decays to 0.00008. Use the final moving average with decay 0.99 at 9,600 updates.</p>
 <p>One GH200 ran all nine fits sequentially in job ${job.id}, ${val(job.seconds/60,1)} minutes including setup and checks. Collecting all 30 training banks had already cost ${val(N.reader.reports.reduce((s,p)=>s+p.elapsed_seconds,0)/3600,2)} GPU hours. This is separate from the original EBR training and from benchmark timing. The table shows synchronized fit seconds and peak allocated GiB.</p>
 ${href('experiments/normalized/A3_TRAIN.md','Frozen protocol')} · ${href('experiments/normalized/train_selector.py','Trainer')} · ${href('experiments/normalized/evidence/selector.json','Fit records')}</details>
 <details><summary>Internal check on 200 reader-reserved mazes per solver</summary>
 <p>The EBR solvers saw these mazes during training. Each row covers 2,000 panels, ten correlated snapshots for each of the 200 mazes. Correct means the exact reference was selected. Available means at least one of the 24 options matched. Gains and losses compare the reader with picking the lowest energy among the same options.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Seed · reader</th><th>Correct</th><th>Energy</th><th>Available</th><th>Gains / losses</th><th>Fit time</th><th>GiB</th></tr></thead><tbody>${curves.map(selected).join('')}</tbody></table></div>
 <div class="nByline"><h3>Which checkpoints supplied the difficult choices?</h3><label>Solver seed <select id="a3Seed" class="quiet"><option>17</option><option>53</option><option>107</option></select></label></div>
 <p>Each row represents the same 200 mazes at a different stage of EBR training. Mixed counts mazes that offer both the reference and another grid. The four selection columns give the number of reference matches. The closer each rule comes to available, the fewer correct choices it missed.</p>
 <div id="a3ByStep"></div></details></section>`
}
function showA3Seed(){
 const fits=N.selector.fits.filter(f=>f.seed===Number($('#a3Seed').value));
 const r=fits[0].reserved.by_step;
 $('#a3ByStep').innerHTML=`<div class="nScroll"><table class="nTable"><thead><tr><th>Solver update</th><th>Mixed</th><th>Available</th><th>Energy</th><th>Multiscale</th><th>Local</th><th>Counts</th></tr></thead><tbody>
 ${r.mixed.map((n,i)=>`<tr><th>${num((i+1)*5000)}</th><td>${n}</td><td>${r.available[i]}</td><td>${r.energy[i]}</td>${fits.map(f=>`<td>${f.reserved.by_step.exact[i]}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
}
function selectorScore(){
 const s=N.score;if(!s)return '';
 const primary=s.metrics.exact,ci=primary.paired_ci95_pp, d=s.deployment.fits;
 const edge=m=>m.paired_ci95_pp?'['+m.paired_ci95_pp.map(v=>val(v,3)).join(', ')+']':'No variability';
 const cost=(arm,i)=>arm==='full'?d[i].timing.full_end_to_end.ms:d[i].timing.additive_ms[arm];
 const badge=s.passes?'The multiscale reader clears both criteria.':'The local reader had the higher mean. The multiscale reader failed the registered test.';
 return `<section class="card nCard wide" id="a3results"><div class="kicker">A3 · Maze-Hard · 1,000 public test mazes · ${esc(N.score_job.end.replace('T',' '))} UTC</div>
 <div class="nByline"><h2>Which reader returns the exact answer?</h2><button class="quiet" id="a3Scores">Per-seed results ↓</button></div>
 <p>Each of the three Energy-Based Reasoners (EBR) trained from scratch on 1,000 original mazes for 50,000 updates. Each learned scorer trained for 9,600 updates on predictions from ten saved solver checkpoints. <a class="text" href="#program/reader">Inspect training and diagnostic results →</a> We freeze the final moving average. On each test maze it starts eight times and offers a complete answer after 42, 84 and 168 steps of each attempt. We seal all 24 answers and all decisions before scoring. Each row selects one of the same answers.</p>
 <p><b>Multiscale</b> sees several neighborhood sizes and three spatial blocks. <b>Local patches</b> retains one 3 × 3 patch per position, global summaries and the same projection work. <b>Counts only</b> uses input–output symbol counts without position. All three also receive energy and time and use the exact same training schedule. The last two rules need no training. Voting counts repeated complete answers and resolves ties by lower energy.</p>
 <div class="callout"><b>Multiscale minus local · ${ppA(primary.change_pp)} · ${primary.gains} gains and ${primary.losses} losses</b>
 <p>${badge} The 95% paired interval is ${edge(primary)} percentage points. For seeds 17, 53 and 107 the changes are ${primary.by_seed_pp.map(ppA).join(', ')}. We required a positive lower bound and a gain for each seed.</p></div>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Rule</th><th>Exact ± SD</th><th>Strict</th><th>Any shortest</th><th>Exact missed</th><th>Scoring ms</th><th>Total ms</th></tr></thead>
 <tbody>${s.rows.map(r=>`<tr><th>${armLabel[r.id]}</th><td>${pct(r.mean.exact)} ± ${val(r.sample_sd.exact,2)}</td><td>${pct(r.mean.strict)}</td><td>${pct(r.mean.shortest)}</td><td>${num(primary.rates[r.id].overlooked)}</td><td>${val(meanA(d.map(f=>f.timing.scoring[r.id].ms)),3)}</td><td>${val(meanA(d.map((_,i)=>cost(r.id,i))),2)}${r.id==='full'?'':'*'}</td></tr>`).join('')}</tbody></table></div>
 <p><b>Exact</b> requires matching all 900 reference cells. <b>Any shortest</b> accepts another shortest route under the published grader. <b>Strict</b> also requires preserving every cell outside the route. Exact answers were available in ${num(primary.available)} of 3,000 fit–maze decisions (${pct(primary.available_pct)}). The missed column counts how often a rule failed to choose one of those answers. On the other ${num(primary.absent)} decisions selection alone cannot recover the reference.</p>
 <p class="sub">Means over three fits. SD is the sample standard deviation in percentage points across fits. All methods use depth 168 and 1,344 solver steps. Times are synchronized milliseconds per maze on one GH200 at batch 16 including final padding. Scoring uses saved device candidates. Multiscale is timed end to end. * Other totals add measured generation to separately measured scoring. The published five-start setup below uses a different horizon and batch size.</p>
 <h3>What did the comparison establish?</h3>
 <p>The local rule made <b>108 gains and 10 losses</b> against energy, a net 3.27 points. It improved on energy for each solver. This comparison is exploratory. The simple counts model reached 88.40%, so much of the benefit is possible without inspecting the arrangement of cells. The local rule led on average. Whether that advantage persists across training runs remains open.</p>
 <p>Seed 17 alone favored multiscale by 0.5 points. Seed 107 favored local by 1.6 points. The 95% interval describes uncertainty over mazes for <b>these three fixed fits</b>. With only three training seeds we have limited information about variability across new runs. Multiscale had six strict gains and 22 strict losses against local. Choosing between two valid paths accounts for only one net exact gain.</p>
 <details><summary>When was a correct answer available?</summary>
 <p>We replayed the recorded outcomes without making new model calls. Each cell below counts the 3,000 fit–maze decisions where any of the eight starts met the criterion at that step. The final column allows all three times. This is the best possible result if we already knew the correct choice.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Criterion</th><th>42 only</th><th>84 only</th><th>168 only</th><th>All readings</th></tr></thead><tbody>
 ${['exact','strict'].map(k=>{const o=N.opportunity.opportunity[k];return `<tr><th>${k==='exact'?'Reference':'Strict shortest'}</th>${[...o.at_time,o.by_time[2]].map(n=>`<td>${num(n)}</td>`).join('')}</tr>`}).join('')}</tbody></table></div>
 <p>Only five additional decisions gained a strict solution after step 42. A reader might still need later evidence to recognize the best grid. A separately timed early-only evaluation is needed before claiming speed savings. The local reader missed 37 available strict solutions. In 114 further cases the bank contained none, so even a perfect selector would need a solver that generates new options.</p>
 ${href('experiments/normalized/evidence/opportunity.json','Independent replay')} · ${href('experiments/normalized/verify_selection.py','Verification code')}</details>
 <details><summary>What changed against each baseline?</summary>
 <p>Compare the multiscale reader to each named rule. Gains and losses count the 3,000 paired decisions. Intervals use 50,000 resamples of the 1,000 mazes with all three fits held together. Only exact match against local is the registered primary comparison. A route switch changes the grid while both answers are strict successes.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Baseline</th><th>Exact gains / losses</th><th>Exact Δ</th><th>95% interval, pp</th><th>Strict Δ</th><th>Route switches</th></tr></thead>
 <tbody>${Object.values(s.comparisons).map(c=>`<tr><th>${armLabel[c.baseline]}</th><td>+${c.metrics.exact.gains} / −${c.metrics.exact.losses}</td><td>${ppA(c.metrics.exact.change_pp)}</td><td>${edge(c.metrics.exact)}</td><td>${ppA(c.metrics.strict.change_pp)}</td><td>${num(s.details.reduce((sum,o)=>sum+o.changes[c.baseline].both_strict,0))}</td></tr>`).join('')}</tbody></table></div></details>
 <details><summary>All 15 results, timing and memory</summary>
 <p>Each score below is a count out of 1,000. The same seeds identify the solver and its own reader training examples. Peak memory is the maximum allocated for the full deployment, with all three scoring networks resident. Other methods show the larger peak from generation or their own cached scoring.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Seed · rule</th><th>Exact</th><th>Strict</th><th>Any shortest</th><th>Depth / total</th><th>ms</th><th>GiB</th></tr></thead><tbody>
 ${s.rows.flatMap(r=>r.by_seed.map((v,i)=>{const t=d[i].timing;return `<tr><th>${v.seed} · ${armLabel[r.id]}</th><td>${v.counts.exact}</td><td>${v.counts.strict}</td><td>${v.counts.shortest}</td><td>168 / 1,344</td><td>${val(cost(r.id,i),2)}${r.id==='full'?'':'*'}</td><td>${val((r.id==='full'?t.full_end_to_end.peak_bytes:Math.max(t.generation.peak_bytes,t.scoring[r.id].peak_bytes))/2**30,2)}</td></tr>`})).join('')}</tbody></table></div>
 <p>Job ${N.score_job.id}, ${val(N.score_job.seconds/60,1)} minutes. First-batch predictions replayed exactly for all seeds. The public file has been examined before. The findings still need independent replication. The container warned that persistent kernel caching was unavailable. Timings follow a warmup. ${href('experiments/normalized/evidence/score.json','Full benchmark record')} · ${href('experiments/normalized/selector_eval.py','Evaluator')}</p></details></section>`
}

function program(id){
 content.innerHTML=breadcrumb('main','Main results','Original-data study')+intro('Research protocol · '+a3time()+' UTC','Can the reader help on the original 1,000 mazes?','The benchmark has 1,000 training mazes and a separate public test of 1,000. We train three solvers from random weights to measure what selection adds without generating extra training layouts.',`<a href="#papers/ebr-maze-exact-5x16" class="action">Published setup →</a>`)+
 `${selectorScore()}<div class="nByline"><h2>A1 · Train three independent solvers</h2><button class="quiet" id="nCSV">Training records ↓</button></div>
 <p class="nIntro">Each run trains a 1.77 million parameter Energy-Based Reasoner (EBR) for 50,000 optimizer updates at batch 64. One update processes one reasoning segment per batch row. A puzzle can span up to six segments. The solver receives only the original training file.</p>
 <div class="nSeeds">${N.jobs.map(nJob).join('')}</div>
 ${N.restore.length?`<div class="callout"><b>First checkpoints verified · ${N.restore.length} seeds</b><p>At step 5,000 we verified the file digests and loaded the model, moving average, optimizer state, clipping history and data sampler on CPU. The saved files include the reasoning state and random generators. Training continued uninterrupted. Exact replay after a GPU restart remains untested. ${href('experiments/normalized/evidence/restore.json','Checkpoint checks')}</p></div>`:''}
 <p class="nNote">Snapshot at ${esc(N.checked)} UTC. Estimates use up to the last 500 updates and exclude queue time. Loss is measured on training batches. No test scores enter these traces or checkpoint choices.</p>
 <details class="primer"><summary>Which training settings match the paper? What differs?</summary>
 <p>We use the authors’ recommended fast Maze-Hard preset. The model has two transformer blocks, width 256 and four heads. The first segment takes 7–15 steps, later ones 15–21. Only the last seven carry gradients. Muon and AdamW use a 500-update warmup to 0.0001, with weight decay 0.1. Training adds noise at scale 0.4. The moving average retains 99.9% of the previous weights per update.</p>
 <p>Fused attention, vectorized sampling and adaptive gradient clipping come from the fast release. The older public checkpoint used different implementation settings. We chose the seeds and disabled periodic test evaluation. We retain intermediate checkpoints every 5,000 updates to audit training examples. Only final moving-average weights qualify for scoring.</p>
 ${href('experiments/normalized/LOCK.md','Protocol frozen before launch')} · ${href('experiments/normalized/solver.py','Training driver')} · ${href('experiments/normalized/evidence/jobs.json','Progress records')}</details>
 <section class="card nCard"><div class="kicker">A2 · Benchmark replication · ${afterLabel('evaluate')}</div><h2>How does EBR perform by itself?</h2>
 <p>Run the same final weights on all 1,000 test mazes, using 16 segments of 21 steps each. Keep the first sample, then ask whether choosing the lowest energy among five helps. The first table gives the <b>paper’s averages over three training seeds</b>. Both scores use the same five draws. We time a one-attempt deployment separately because changing the batch shape changes its random draws. We record each fit, the mean, sample standard deviation, peak memory and measured time.</p>
 <div class="nScroll"><table class="nTable"><thead><tr><th>Paper policy</th><th>Depth</th><th>Total steps</th><th>Exact</th><th>Any shortest</th></tr></thead><tbody>
 ${[1,5].map(k=>`<tr><th><a class="text" href="#papers/ebr-maze-exact-${k}x16">${k===1?'First sample':'Lowest energy of five'} →</a></th><td>336</td><td>${num(k*336)}</td><td>${paperScore('ebr-maze-exact-'+k+'x16')}</td><td>${paperScore('ebr-maze-path-'+k+'x16')}</td></tr>`).join('')}</tbody></table></div>
 <details class="primer"><summary>Why did two benchmark jobs stop?</summary>
 <p>Jobs 9774297 and 9781505 ran out of GPU memory before scoring. The second tried a less fragmented memory allocator. Job 9781756 keeps that allocator and releases intermediate solver states earlier. EBR records seven recent moves by default. At inference only the last two are used to measure convergence.</p>
 <p>This change keeps all 5,000 trajectories in one batch, samples the same noise shapes and runs all 336 descents. The original and shorter retention windows produced identical grids, energies, gradient norms, convergence estimates and random-generator states on a synthetic CPU example. The full GPU run with seven moves never produced predictions for comparison.</p>
 ${href('experiments/normalized/retain.py','Evaluation change')} · ${href('experiments/normalized/test_benchmark.py','Parity test')}</details>
 ${nMeasured()}
 <p><b>Why three scores?</b> All ${num(N.ties.train.rows+N.ties.test.rows)} original mazes admit multiple shortest routes. Always taking the first distance-reducing move in the order down, left, right, up reproduces every reference. Exact match rewards that convention. Any shortest accepts a route of optimal length. Strict also requires unchanged cells off the route. We will separate switches between two valid paths from fixes of invalid paths. The checker only grades outputs.</p>
 ${href('experiments/normalized/evidence/ties.json','Dataset audit')} · <a class="text" href="#scoreboard/release_five">Earlier public-checkpoint evaluation →</a></section>
 <section class="card nCard wide"><div class="kicker">A3 · Training data audit · ${afterLabel('reader')}</div>
 <h2>Will the reader have mistakes to learn from?</h2>
 <p>After training, we generate 24 proposals for each of the 1,000 <b>training</b> mazes at each of ten saved checkpoints. We count how many mazes have both a reference match and a wrong answer. We also check how often the contrast exists at the same reasoning depth.</p>
 <p>Prefer final weights if every seed supplies at least 250 distinct mixed mazes. Otherwise test an equal mixture of the ten checkpoints. If that still offers too little diversity, use predictions from solvers trained on folds excluding each scored maze. These thresholds guide data collection. They do not measure statistical significance.</p>
 ${nAudit()}
 <p class="sub">Both follow-up jobs require successful completion of all three solvers and matching final weight records. Each processes the three seeds in turn. No selector is trained during this audit.</p>
 ${href('experiments/normalized/contrast.py','Training audit')} · ${href('experiments/normalized/benchmark.py','Benchmark evaluator')}</section>
 <div class="nGrid wide"><article class="card nCard"><div class="kicker">A3 · Selector design</div>
 <h3>Give each selector the same 24 answers</h3><p>Each of eight starts yields a grid after 42, 84 and 168 steps. Maximum depth is 168 and total work is 1,344 solver steps. Each rule receives the identical ordered candidates. Voting and lowest energy need no additional training.</p>
 <p>Our reader combines several neighborhood sizes with three spatial processing layers. Its closest control sees a single 3 × 3 patch at each position and processes it independently before whole-grid pooling. A cheaper control sees only symbol statistics, time and energy. All receive identical proposals, training draws, update budgets and exact labels.</p>
 <p><b>How close is the control?</b> The reader has 44,260 parameters and the local scorer has 44,644. Each uses 37.86 million multiply-accumulates in its learned projections per grid. Pooling, memory traffic and timing can still differ. The training recipe was fixed before fitting any reader.</p>${href('experiments/normalized/SELECTION.md','Selector definitions')}</article>
 <article class="card nCard"><div class="kicker">A3 · Decision rule</div><h3>Separate better ranking from extra training</h3>
 <p>Use whole-grid exact match first. Pair methods by puzzle, average within each puzzle across the three fits, then resample whole puzzles 50,000 times. Require a positive lower bound of a two-sided 95% interval and improvement in every fit. Show strict and any-shortest outcomes alongside it.</p>
 <p>Also give the baseline solver the extra GPU time spent generating reader examples and training the reader. Measure end-to-end execution with selection. Compare selective depth with full depth and count both wins and losses.</p>
 <p>The test set has been examined before. A generalization claim needs an independent replication on fresh layouts. ${href('experiments/normalized/paired.py','Paired analysis')}</p>
 ${href('experiments/normalized/CRITIQUE.md','Independent review')}</article></div>
 ${selectorTraining()}<section class="card nCard wide"><div class="kicker">B · Generality · planned</div><h2>Change the solver and keep the maze</h2>
 <p>Give each reader the input grid, a proposed answer and the fraction of reasoning completed. Remove solver-specific energy. Apply the same frozen EBR reader to FPRM and TRM on Maze-Hard. Then separately fit a reader per solver. Compare against confidence and voting within each candidate set. Report ordinary input orientation separately from the eight rotations and reflections. Equal step counts across solvers can have different runtimes.</p>${linkStudy('transfer','What the first FPRM result showed')}</section>
 ${c3link()}<section class="card nCard wide" id="n-revision"><div class="kicker">C2 · Answer editor · untrained prototype</div><h2>Can two failed attempts yield a new solution?</h2>
 <p>Suppose two attempts agree at one cell and disagree elsewhere. A local vote loses track of which distant predictions came together. The new editor keeps four learned summaries per attempt and symbol. Each location can ask which summaries matter, then update its own symbol probabilities twice. It can propose a symbol missing from all final guesses. No maze moves or Sudoku deductions are coded into this operation.</p>
 <p>Keep all original grids. Append one revision per attempt and let a separate frozen reader choose. Compare a private editor, one that sees local evidence averaged across attempts and one that keeps each attempt intact. Shuffle which cells came from the same attempt as a further test. Match training and compare with spending the same time on ordinary additional reasoning.</p>
 <p><b>What would count?</b> Record newly available correct grids when none of the originals worked. Separately count how often the reader returns those solutions and how many old successes it loses. A benefit over private and averaged evidence is essential before crediting access to coherent alternatives. Only synthetic implementation checks have run.</p>
 ${href('experiments/normalized/REVISION.md','Design and controls')} · ${href('experiments/normalized/revision.py','Prototype')} · <a href="#study/budget" class="text">Earlier paired editor →</a></section>`;
 if(N.selector){$('#a3Seed').onchange=showA3Seed;showA3Seed()}
 if(N.selector)$('#a3CSV').onclick=()=>csv('a3-reader-training',N.selector.fits.flatMap(f=>f.points.map(p=>({seed:f.seed,kind:f.kind,...p}))));
 if(N.score)$('#a3Scores').onclick=()=>csv('maze-reader-public',N.score.rows.flatMap(r=>r.by_seed.map((v,i)=>{const t=N.score.deployment.fits[i].timing;return {seed:v.seed,method:r.id,n:v.n,exact_pct:v.exact,strict_pct:v.strict,shortest_pct:v.shortest,depth:168,total_steps:1344,scoring_ms:t.scoring[r.id].ms,additive_ms:t.additive_ms[r.id],direct_ms:r.id==='full'?t.full_end_to_end.ms:''}})));
 $('#nCSV').onclick=()=>csv('maze-original-training',N.jobs.flatMap(j=>(j.points.length?j.points:[[]]).map(p=>({checked:N.checked,id:j.id,seed:j.seed,state:j.state,elapsed:j.seconds,...Object.fromEntries(N.columns.map((key,i)=>[key,p[i]??'']))}))));
 if(id==='revision')$('#n-revision').scrollIntoView();
 if(id==='reader')$('#a3train')?.scrollIntoView()
}
function archive(){
 const core=['frontier','mixed','budget','hints','editor','baseline','reader','transfer','sudoku'];
 const other=sorted.filter(s=>!core.includes(s.id)).map(s=>s.id);
 const keys=(homeTab==='core'?core:other).filter(k=>S[k]&&mainpair(S[k]));
 if(!keys.includes(focus))focus=keys[0];
 const cards=keys.map(k=>[S[k],mainpair(S[k])]);
 const xmin=Math.min(-.4,...cards.map(([,c])=>c.low??c.delta))-.10, xmax=Math.max(.2,...cards.map(([,c])=>c.high??c.delta))+.1;
 const pos=x=>100*(x-xmin)/(xmax-xmin);
 const forest=cards.map(([s,c])=>{
   const a=named(s,c.a),b=named(s,c.b),g=s.guide;
   const cell=(label,score,name)=>`<span class="rate"><em>${label}</em><b>${pct(score)}</b><small>${esc(name)}</small></span>`;
   return `<button type="button" class="forestRow ${s.id===focus?'selected':''}" data-pick="${s.id}" aria-pressed="${s.id===focus}" aria-controls="focus" title="${esc(g.ask+' · '+ci(c)+' pp')}">
   <span class="lhs"><small>${s.task} · ${s.model}</small><b>${esc(contrastTitle[s.id]||g.title)}</b><small>${taskMeasure(s)} · ${num(s.n)}</small></span>
   ${cell('Baseline',b[s.metric],g.reference)}${cell('Tested',a[s.metric],g.test)}
   <span class="score ${effect(c)}"><em>Change</em>${signed(c.delta)} pp
   <span class="track"><span class="zero" style="left:${pos(0)}%"></span>${c.low==null?'':`<span class="ci" style="left:${pos(c.low)}%;width:${pos(c.high)-pos(c.low)}%"></span>`}<i style="left:${pos(c.delta)}%"></i></span></span></button>`
 }).join('');
 const pending=sorted.filter(s=>s.status==='Running');
 const activePlan=D.plans[0];
 content.innerHTML=intro('Archive   /   '+shortDate(D.stamp),'Earlier comparisons','We test how a solver generates several answers, chooses one and revises mistakes. Maze rewards a valid shortest route. Sudoku requires every digit to match the solution.',`<a href="#scoreboard" class="action">Official scoreboard →</a>`)+
 `<div class="scope"><div><strong>Which models?</strong> Most Maze tests use the Energy-Based Reasoner (EBR) after 12,000 extra training updates. We also test the Fixed-Point Reasoning Model (FPRM) on Maze and the Tiny Recursive Model (TRM-MLP) on Sudoku. These are our own evaluation sets.</div><a class="text" href="#papers">Published baselines →</a></div>
 ${rbLink()}<details class="primer"><summary>How do the solver, reader and editor work together?</summary>
 <div class="primerFlow"><div><h4>1 · Make candidate answers</h4><p>The solver repeatedly updates an internal state. One attempt starts from a particular initial state or view of a puzzle. A step is one update during that attempt. We can read a proposed board at several steps.</p></div>
 <div><h4>2 · Optionally revise a draft</h4><p>In the editor experiments only, a separate network reads an attempt’s earlier predictions and proposes a new answer. The paired editor also sees another attempt. The originals remain eligible.</p></div>
 <div><h4>3 · Choose one answer</h4><p>The reader is a trained scoring network. It ranks the candidates and returns one. Simpler methods choose the most frequent answer or the lowest energy, EBR’s own score. The evaluation then checks the chosen grid.</p></div></div>
 <p class="sub">A checkpoint stores trained weights. A fit is one training run. A deployment uses one particular combination of weights. For example, two solver fits evaluated with four readers each give eight separate decisions per maze. Only one reader runs in each deployment.</p></details>
 <div class="feature"><section class="card">
   <div class="charthead"><div class="spread"><h2>Matched experiments</h2>${tabset([['core','Main comparisons'],['controls','Control studies']],homeTab,'home')}</div>
   <p class="sub">${homeTab==='core'?'Both methods in a row see the same puzzles. The baseline is the reference for that comparison. Select a row for its design, training and interpretation. Control studies test simpler explanations for the main results.':'These additional experiments test simpler explanations for a result. For example, is a low confidence score enough to decide which mazes need more steps? Each row has its own baseline.'}</p>
   <p class="sub"><b>Change = tested score − baseline score</b> in percentage points (pp). For example, 97% to 98% is +1 pp. Compare scores within a row.</p></div>
   <div class="forest"><div class="axis"><span>Task · solver · sample</span><span>Baseline</span><span>Tested</span><span class="right">Change (pp)</span></div>${forest}</div>
   <div class="chartfoot">A dot shows the difference. Its line shows the confidence interval. The dashed line marks zero. The same scale applies to every row in this tab (${xmin.toFixed(2)} to +${xmax.toFixed(2)} pp). Changes use unrounded scores. <button class="text" data-term="pp">About percentage points</button></div></section>
   <aside id="focus" class="card focus" aria-live="polite"></aside></div>
   ${officialLinks()}${highlights()}
   <div class="dual"><section>${head('Latest results','Verified comparisons by date','<a class="text" href="#log" data-latest>All experiments →</a>')}<div class="card">${sorted.filter(s=>s.rows.length).slice(0,4).map(item).join('')}</div></section>
   <section>${head('Next decision','Research plan','<a class="text" href="#plan">Future tests →</a>')}
   <div class="card pad"><h3>${esc(activePlan.title)}</h3><p class="muted">${esc(activePlan.why)}</p><p><a class="text" href="#plan/${activePlan.id}">See the comparison →</a></p></div>
   ${pending.length?`<div class="wide">${head('Awaiting results','All evaluations must finish before scoring.')}<div class="card">${pending.map(item).join('')}</div></div>`:`<div class="callout wide"><b>Reading the evidence</b><p class="sub">Some studies reuse puzzles. Others draw new ones. Gains from different rows cannot be added together. <a class="text" href="#reference">Browse definitions →</a></p></div>`}</section></div>`;
 updateFocus()
}
function updateFocus(){
 const s=S[focus],c=mainpair(s),a=named(s,c.a),b=named(s,c.b),g=s.guide;
 $$('.forestRow').forEach(n=>{n.classList.toggle('selected',n.dataset.pick===focus);n.setAttribute('aria-pressed',String(n.dataset.pick===focus))});
 $('#focus').innerHTML=`<div class="kicker">${s.task} · ${s.model} · ${shortDate(s.date)}</div><h2>${esc(g.title)}</h2>
 <div class="sub">${taskMeasure(s)} · ${group(s)}<br>${esc(g.population)}</div>
 <div class="focusbox">
 <div class="metric">${signed(c.delta)} <small>pp</small></div>
 <div class="sub">${ci(c)}${c.low!=null?' pp':''}${s.id==='frontier'?'<br>Required lower limit above −0.10 pp':''}</div>
 <div class="micro"><span>Baseline · ${esc(g.reference)}</span><strong>${pct(b[s.metric])}</strong></div>
 <div class="micro"><span>Tested · ${esc(g.test)}</span><strong>${pct(a[s.metric])}</strong></div>
 ${a.ms!=null&&b.ms!=null?`<div class="micro"><span>Milliseconds per puzzle</span><strong>${val(b.ms,2)} → ${val(a.ms,2)}</strong></div>`:''}</div>
 ${linkStudy(s.id,'Open protocol, training & results')}<p class="verdict">${esc(g.takeaway)}</p>
 ${[['Baseline',g.baseline],['What changed',g.treatment],['Training',g.learned]].map(([k,v])=>`<div class="brief"><b>${k}</b><p>${esc(v)}</p></div>`).join('')}`
}
const filter={date:'',task:'',status:'',q:''};
const indexText=s=>[s.model,s.backbone,...Object.values(s.guide),s.title,s.question,s.finding,s.change,s.training,s.id,...s.terms,...s.terms.map(k=>T[k]?.name),...s.rows.map(r=>r.name),...s.jobs].join(' ').toLowerCase();
function log(){
 content.innerHTML=intro('Experiment journal','Results by date','Browse experiments by their evaluation date in UTC. Select a study for the protocol, plots and individual outcomes.',statusLink())+
 nLink()+c3link()+rbLink()+officialLinks()+`<h2 class="wide">Internal comparisons</h2><div class="filter"><input type="search" id="query" placeholder="Find an experiment or job…" aria-label="Search experiments" value="${esc(filter.q)}">
 ${[['date','All dates',dates],['task','Both tasks',['Maze','Sudoku']],['status','All outcomes',[...new Set(D.studies.map(s=>s.status))]]].map(([key,title,values])=>`<select aria-label="Filter by ${key}" data-filter="${key}">${options([['',title],...values.map(v=>[v,key==='date'?shortDate(v):v])],filter[key])}</select>`).join('')}
 <button data-reset="log" class="text reset">Clear filters</button></div><div class="sub" id="matches" aria-live="polite"></div><div id="results"></div>`;
 const refilter=()=>{
 const rows=sorted.filter(s=>['date','task','status'].every(k=>!filter[k]||filter[k]===s[k])&&indexText(s).includes(filter.q.toLowerCase().trim()));
 $('#matches').textContent=rows.length+' of '+sorted.length+' studies · Each row shows baseline → tested. Maze counts valid shortest routes and Sudoku counts exact boards. Changes use percentage points. The outcome describes the original question.';
 $('#results').innerHTML=dates.map(d=>{
 const batch=rows.filter(s=>s.date===d);
 return !batch.length?'':`<section><div class="dategroup"><h2>${shortDate(d)}</h2><span class="meta">${batch.length} ${batch.length===1?'study':'studies'}${d===D.stamp.slice(0,10)?' · Latest snapshot':''}</span></div><div class="card">
 ${batch.map(s=>{
 const c=mainpair(s);
 return `<a class="rowlink" href="#study/${s.id}"><span class="meta">${s.task} · ${s.model}<br>${group(s)}</span><div class="desc"><h3>${esc(s.guide.title)}</h3><p class="labelpair">${c?namePair(s,c):esc(s.guide.ask)}</p><p class="sub">${esc(s.guide.takeaway)}</p></div>${tag(s.status)}<span class="result right ${effect(c)}">${c?signed(c.delta):'—'}<small>${c?'Δ pp':'Pending'}</small></span><span class="go">→</span></a>`}).join('')}</div></section>`
 }).join('')||'<p class="empty">No experiment matches these filters.</p>'
 };
 $('#query').oninput=e=>{filter.q=e.target.value;refilter()};$$('[data-filter]').forEach(n=>n.onchange=()=>{filter[n.dataset.filter]=n.value;refilter()});refilter()
}
function plan(id){
 content.innerHTML=intro('Research queue','Future tests','Start with the original Maze-Hard training regime. Keep generated layouts for an independent replication and diagnostics.',statusLink())+
 nLink()+c3link()+`<section class="card nCard wide"><div class="kicker">22 December 2026 · C6 development complete · Generated Maze</div>
 <h2>Can the reader use complementary solutions?</h2>
 <p><b>First priority.</b> On the original 1,000 Maze-Hard test mazes, combining four attempts from each of two EBR fits raised exact availability from 92.63% to 94.98%. Test what reaches the reader’s final answer at the same solver work, with matched noise and timed execution. <a class="text" href="#cooperative/coverage">See the coverage audit →</a></p>
 <p><b>What changed.</b> Training included 2,213 distinct failures. On 272 fresh failures, the private gate rescued 90 against 80 with seven histories and 72 for the unmodified solver. Full C6 missed the first criterion for scaling. <a class="text" href="#cooperative/c6">Explore the development results →</a></p>
 <p><b>Architecture to test if selection works.</b> Retain one shared solver and give some attempts a small, separately trained correction. Compare training on failures of the first group with ordinary training, randomized assignment and a noise-only control. Retain the two independent solvers as the performance baseline. Measure how much extra training and memory each design costs.</p>
 <p><b>Separate replication.</b> Recheck private C6 with an independent fit and a constant strength near 0.66. Use fresh generated development data. Keep the existing confirmation set sealed.</p>
 <p><b>When to add workers.</b> First require positive paired rescue gains over the matched private fit and untouched release on fresh layouts, at least 20 discordant layouts per comparison and positive 95% lower bounds. Check actual returns, exact scores and timing. Replicate on a second fit before claiming generality. For one, two and four specialists use seven fixed attempts plus the extra workers, comparing to equal numbers of independent retries at 336, 378 and 462 solver updates. Count the gain from each additional attempt and its time. Keep public Maze-Hard evaluation separate.</p>
 <a class="text" href="#cooperative/c6">Evidence behind the proposal →</a></section>`+D.plans.map((p,i)=>`<article class="card pad plan" id="plan-${p.id}"><div class="index">${String(i+1).padStart(2,'0')}</div>
 <div><div class="spread"><h2>${esc(p.title)}</h2>${tag(['matchmaze','matchsudoku'].includes(p.id)?'Started':p.id==='forkcontrol'?(ROB.fresh?'Evaluated':'Running'):p.priority)}</div>${['matchmaze','matchsudoku'].includes(p.id)?`<p><a class="text" href="#scoreboard/${p.id==='matchmaze'?'release_five':'serial16'}">First benchmark runs and settings →</a> · The design below also includes follow-up controls.</p>`:p.id==='forkcontrol'?`<p><a class="text" href="#robustness/fresh">Inspect the matched forks →</a> · The new runs cover the random site, archive and unchanged single-view control. A forced top-digit comparison remains open.</p>`:''}<p>${esc(p.why)}</p><div class="bodycols">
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
 const q=box.value.toLowerCase().trim(), rows=[...sorted.map(s=>[s.guide.title+' · '+s.title,'Experiment · '+s.task+' · '+s.model+' · '+shortDate(s.date),indexText(s),'href="#study/'+s.id+'"']),
 ...D.official.groups.flatMap(g=>g.rows.map(r=>[r.name,'Official · '+g.dataset,r.rule+' '+r.training+' '+g.jobs.map(j=>j.id).join(' '),'href="#scoreboard/'+r.id+'"'])),
 ...Object.entries(rbTabs).map(([k,name])=>[name+' · Robustness','Frozen comparisons · '+ROB.checked,rbSetup[k]+' '+ROB.jobs.filter(j=>j.group===(k==='natural'||k==='induced_unique'?'maze':k)).map(j=>j.id).join(' '),'href="#robustness/'+k+'"']),
 ...D.published.map(r=>[r.model+' · '+r.dataset+' · '+r.score,'Published · '+r.setting,paperIndex(r),'href="#papers/'+r.id+'"']),
 ['Original-data Maze study','Protocol & jobs','EBR 50000 training seeds '+N.jobs.map(j=>j.id).join(' '),'href="#program"'],
 ['Maze-Hard · Two fits','How often is the correct answer available?','4+4 7+1 independent weights duplicate coverage','href="#cooperative/coverage"'],
 ['C6 · Generated Maze','Learning when to preserve','gate preservation rescue training '+C3.c6.jobs.map(j=>j.id).join(' '),'href="#cooperative/c6"'],
 ['C5 · Generated Maze','Conditional energy','energy specialist training eighth attempt '+(C3.c5?.jobs||[]).map(j=>j.id).join(' '),'href="#cooperative/c5"'],
 ['C4 · Generated Maze','One-seed screen','writer router post-cast action outcomes 9790543','href="#cooperative/c4"'],
 ['C3 · Generated Maze','Architecture study','controller revision linked temporary guidance '+C3.jobs.map(j=>j.id).join(' '),'href="#cooperative"'],
 ['Revision from coherent attempts','Prototype','linked private marginal swap revision','href="#program/revision"'],
 ['Earlier comparisons','Study archive','effect size controls confidence intervals','href="#archive"'],
 ...D.plans.map(p=>[p.title,'Future test',p.why+' '+p.rival,'href="#plan/'+p.id+'"']),
 ...D.terms.map(t=>[t.name,'Definition · '+t.category,t.summary+' '+t.body,'data-term="'+t.id+'"'])];
 const found=rows.filter(r=>r.slice(0,3).join(' ').toLowerCase().includes(q)).sort((a,b)=>Number(b[0].toLowerCase().includes(q))-Number(a[0].toLowerCase().includes(q)));
 $('#hits').innerHTML=found.slice(0,40).map(([name,label,,attr])=>{
 const el=attr.startsWith('href')?'a':'button';return `<${el} class="item" ${attr}><div><span class="sub">${esc(label)}</span><h4>${esc(name)}</h4></div><span class="arrow">→</span></${el}>`
 }).join('')||'<p class="empty">Nothing found. Try “reader” or “editor”.</p>'
 };
 box.oninput=fill;box.onkeydown=e=>{if(e.key==='Enter')$('#hits .item')?.click()};box.focus();fill()
}

const measures={strict:'Valid route',shortest:'Any shortest route',exact:'Exact match',available:'Available',ms:'ms / puzzle'};
const metricValue=(k,v)=>k==='ms'?val(v,2):pct(v);
const expRows=(s,rows)=>rows.map(r=>({study:s.id,date:s.date,task:s.task,solver:s.model,puzzles:s.n,metric:s.metric,baseline_id:r.b||s.primary[1],baseline_score:named(s,r.b||s.primary[1])[s.metric],change_pp:r.delta??(r[s.metric]==null?null:r[s.metric]-named(s,s.primary[1])[s.metric]),...r}));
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
  $('#evalTable').innerHTML=`<div class="scroll"><table aria-label="Evaluation by method"><thead><tr>${header('name','Method')}<th>Change (pp)<br>vs baseline</th>${columns.map(k=>header(k,measures[k])).join('')}<th>${measures[metric]}<div class="barlabel"><span>${min}</span><span>${max}${metric==='ms'?' ms':'%'}</span></div></th></tr></thead>
  <tbody>${rows.map(r=>{
   const expanded=open===r.id;
   const body=`<tr class="pick ${expanded?'picked':''}" data-row="${r.id}"><td><button class="method" aria-expanded="${expanded}"><span>${expanded?'−':'+'}</span><span>${esc(r.name)}<small class="rowrole">${r.id===rival.id?'Baseline':r.id===s.primary[0]?'Tested method':'Additional comparison'}</small></span></button></td>
   <td class="num">${r.id===rival.id?'Ref.':r[s.metric]==null?'—':signed(r[s.metric]-rival[s.metric])}</td>
   ${columns.map(k=>`<td class="num ${r[k]===(k==='ms'?Math.min:Math.max)(...vs(k))?'best':''}">${metricValue(k,r[k])}</td>`).join('')}<td>${bar(r)}</td></tr>`;
   if(!expanded)return body;
   const pairs=s.comparisons.filter(c=>c.a===r.id||c.b===r.id);
   return body+`<tr class="more"><td colspan="${columns.length+3}"><div class="bodycols"><div><h4>${esc(r.name)}</h4><p>${esc(r.detail)}</p><p>${esc(r.id===rival.id?s.guide.baseline:r.id===s.primary[0]?s.guide.treatment:'')}</p><button class="text" data-jump="training">Model origins and schedules ↑</button></div><div><h4>${measures[s.metric]}</h4><p>${r.count!=null&&r.total?num(r.count)+' / '+num(r.total)+' correct decisions · ':''}${pct(r[s.metric])}${r.seeds?.length?'<br>Individual results · '+r.seeds.map(pct).join(' · '):''}</p></div></div>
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
 ${s.comparisons.map((c,i)=>`<tr class="pick" data-contrast="${i}"><td><button class="method" aria-expanded="false"><span>+</span><span>${esc(named(s,c.a).name)} · ${pct(named(s,c.a)[s.metric])}<small class="sub" style="display:block">vs ${esc(named(s,c.b).name)} · ${pct(named(s,c.b)[s.metric])}${c.exploratory?' · Exploratory':''}</small></span></button></td>
 <td class="num ${effect(c)}">${signed(c.delta)}</td><td class="num">${c.low==null?'—':ci(c)}</td><td class="num">${num(c.wins)}</td><td class="num">${num(c.losses)}</td></tr>
 <tr class="more" hidden><td colspan="5"><div class="bodycols">${[c.a,c.b].map(k=>`<div><h4>${esc(named(s,k).name)}</h4><p>${esc(named(s,k).detail)}</p><a class="text" href="#study/${s.id}/row/${k}">Method settings ↑</a></div>`).join('')}</div><p>${esc(c.detail)}${c.conditional?` Among cases where the first four attempts failed, the difference was ${signed(c.conditional.change_pp)} pp, ${ci({low:c.conditional.low_pp,high:c.conditional.high_pp})}.`:''} <a class="text" href="#study/${s.id}/pair/${i}">Link to this comparison ↗</a>${c.seeds?.length?'<br>Changes by fit in pp · '+c.seeds.map(signed).join(' · '):''}</p></td></tr>`).join('')}</tbody></table></div>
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
 content.innerHTML=breadcrumb('main','Main results','Isambard')+intro('Compute ledger','Isambard runs','Internal campaign that began on 20 December. Snapshot taken '+timeLabel+'. Each job uses one GPU. Times come from Slurm. For active jobs the end time may be a reservation limit.',`<button class="quiet" id="jobsCsv">Export CSV ↓</button>`)+
 `${nLink()}${c3link()}${rbLink()}<div class="callout" style="margin-bottom:18px"><b>Official evaluations · separate accounting</b><p>${D.official.jobs.length} benchmark jobs at the ${D.official.checked} UTC check. These are separate from the earlier campaign totals. <a class="text" href="#scoreboard">Benchmark scores and jobs →</a></p></div>
 <div class="card pad">${kv({'Recorded jobs':t.job_count,'Completed':t.completed,'Active at snapshot':t.active.length,'Failed':t.failed.length,'Peak simultaneous':t.peak_running,'Elapsed GPU hours':val(t.elapsed_gpu_seconds/3600,2)})}</div>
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


const relatedPaper=s=>s.task==='Sudoku'?'trm-mlp-sudoku':s.model==='FPRM'?'fprm-maze-main':'ebr-maze-path-5x16';
function countNote(s,a,b){
 if(!a||!b)return s.guide.population;
 const extra={
 mixed:'For each maze, the first four attempts come from copy A or B in turn. Four independently trained readers each make a choice for each ordering. That gives eight decisions per maze.',
 budget:'One maze gives four decisions at each budget, one per combination of solver and editor type. The two budgets are compared on the same mazes.',
 editor:'One maze gives a decision from each of two separately trained solver and editor combinations. Each combination uses its own reader.',
 baseline:'Two solver copies each run with four readers. A fixed rule needs only one decision per solver and maze. When comparing the methods we average over readers within the same maze and solver.',
 transfer:'After generating eight views, each of four readers independently picks one answer. A fixed rule produces just one decision per maze.',
 sudoku:'Each puzzle has three random choices of where to branch. We compare the targeted choice to their average on that puzzle.',
 sudokureader:'The two training seeds produced identical success counts. Each puzzle counts once in the main comparison.',
 initial:'The two solver fits each produce one decision per layout. A history is the record of probabilities assigned to each symbol at successive steps.',
 hints:'The two solver fits each produce one decision per layout. A history is the record of probabilities assigned to each symbol at successive steps.'
 };
 const counts=a.total&&b.total?` The baseline was correct on ${num(b.count)} of ${num(b.total)} decisions. The tested method was correct on ${num(a.count)} of ${num(a.total)}. Each score is the correct fraction of decisions, with ${group(s)} in the comparison.`:'';
 return (extra[s.id]||'A fit is a separately trained set of weights. Each maze is evaluated with two solver fits and four reader fits per solver. Each combination produces one decision. A rule independent of the reader can repeat the same choice.')+counts
}
const stageCards=s=>`<div class="card stagebook">${s.stages.map((k,i)=>{
 const v=D.stages[k];
 return `<article class="stage"><div class="spread"><h3><span class="meta">${String(i+1).padStart(2,'0')}</span> ${esc(v.name)}</h3>${href(v.link,'Source')}</div>
 <p>${esc(v.origin)}</p><div class="bodycols"><div><h4>Training data</h4><p>${esc(v.data)}</p></div><div><h4>Schedule and cost</h4><p>${esc(v.schedule)}</p></div></div></article>`
 }).join('')}</div>`;
function study(id){
 const s=S[id];if(!s){log();return}
 const c=mainpair(s),hasData=!!c,curves=D.training[id]||[],g=s.guide;
 const card=(label,x,small,colour='')=>`<div><div class="caption">${esc(label)}</div><div class="val ${colour}">${x}</div><div class="sub">${esc(small)}</div></div>`;
 const a=c&&named(s,c.a),b=c&&named(s,c.b);
 const terms=s.terms;
 const studyJobs=[...D.jobs,...D.prior].filter(j=>s.jobs.includes(j.id));
 const nav=[['design','Experiment'],['training','Models & training'],...(hasData?[['eval','Evaluation'],['comparisons','Paired results']]:[]),['curves','Learning curves'],['evidence','Sources & runs']];
 content.innerHTML=breadcrumb('log','By date',shortDate(s.date))+
 `<div class="study"><div class="intro"><div class="studyTitle"><div class="flex"><div class="kicker">${s.task} · ${esc(s.backbone)} · ${shortDate(s.date)}</div>${tag(s.status)}</div>
 <h1>${esc(g.title)}</h1><p class="question">${esc(g.ask)}</p><p class="sub framing">${esc(g.learned)}</p></div><a href="#main" class="quiet">Main results ↗</a></div>
 <section class="card pad"><p class="finding">${esc(g.takeaway)}</p>
 ${hasData?`<div class="scoreboard">${card('Baseline',pct(b[s.metric]),g.reference)}${card('Tested',pct(a[s.metric]),g.test)}${card('Tested − baseline',signed(c.delta)+' pp',ci(c),effect(c))}${card(s.task==='Maze'?'Distinct mazes':'Distinct boards',num(s.n),taskMeasure(s))}</div>`:''}</section>
 <div class="sectionnav">${nav.map(([key,name])=>`<button data-jump="${key}">${name} ↓</button>`).join('')}</div>
 <section id="design"><div class="card pad protocol">
 <div class="bodycols"><div><h3>Baseline · ${esc(g.reference)}</h3><p>${esc(g.baseline)}</p></div><div><h3>Tested · ${esc(g.test)}</h3><p>${esc(g.treatment)}</p></div></div>
 <div class="bodycols"><div><h3>What stays the same</h3><p>${esc(g.fixed)}</p></div><div><h3>How one answer is produced</h3><p>${esc(g.inference)}</p></div></div>
 <div class="bodycols"><div><h3>Evaluation set · ${group(s)}</h3><p>${esc(s.data_note)}</p></div><div><h3>What counts as solved?</h3><p>${esc(s.score_note)}</p></div></div>
 <div class="callout"><b>How we ran the comparison</b><p>${esc(s.protocol)}</p><p>${esc(countNote(s,a,b))}</p></div>
 <div class="wide sub" style="margin-bottom:8px">Definitions for this experiment</div>${chips(terms.slice(0,8))}<details class="otherTerms"><summary>More definitions and metrics</summary>${chips(terms.slice(8))}</details></div></section>
 <section id="training">${head('Which weights and how much training?',g.learned,`<a class="text" href="#papers/${relatedPaper(s)}">Published protocol →</a>`)}
 ${stageCards(s)}<p class="sub gap">Each training update changes model weights. A solver step at test time changes the proposed solution while the weights stay fixed. A training pool can be larger than the number of examples actually sampled.</p></section>
 ${s.id==='frontier'&&hasData?efficiencyCriteria(s,c):''}
 ${s.id==='hints'&&hasData?hintSummary(s):''}
 ${hasData?`<section id="eval">${head(s.task+' evaluation · '+s.model,group(s)+' · '+taskMeasure(s)+'. Select any row for its settings, counts and comparisons.',`<div class="flex"><label class="sub">Bars <select id="metric"></select></label><button class="quiet" id="evalCsv">CSV ↓</button></div>`)}
 <div class="callout readtable"><b>How to read this table</b><p>${esc(g.learned)} ${esc(g.inference)}</p>
 <p>${esc(s.score_note)} The baseline is <strong>${esc(b.name)} (${pct(b[s.metric])})</strong>. The change column subtracts that score from every row in percentage points. Other comparisons below can use a different baseline.</p>
 <p>${s.rows.some(r=>r.available!=null)?'“Available” counts puzzles for which at least one candidate is correct, even if the system chooses a wrong answer. ':''}${s.rows.some(r=>r.ms!=null)?'Time is measured in milliseconds per puzzle. Lower is faster. ':''}A dash means no comparable measurement. <button class="text" data-jump="training">Review the training data ↑</button></p></div>
 <div class="card" id="evalTable"></div><div id="timing"></div>${failureBreakdown(s)}<div class="dual wide"><div class="callout"><h4>What we learned</h4><p>${esc(s.analysis)}</p></div><div class="callout warn"><h4>Limits of this result</h4><p>${esc(s.caveat)}</p></div></div></section>
 <section id="comparisons">${head('Paired comparisons',taskMeasure(s)+' · Each row names its own comparator. Subtract the second rate from the first. A gain means only the first method solved it. A loss means only the comparator did. The confidence interval (CI) measures uncertainty in that change in percentage points. An interval spanning zero leaves the direction uncertain.',`<button class="quiet" id="pairsCsv">CSV ↓</button>`)}
 <div class="card" id="pairs"></div></section>`:`<div class="callout warn wide">${esc(s.caveat)}</div>`}
 <section id="curves">${head('Learning curves · '+s.model,curves.length?'Recorded curves and development checks':'Training setup',curves.length?`<button class="quiet" id="curveCsv">Curve CSV ↓</button>`:'')}
 <div class="card pad"><p>${esc(s.training)}</p>${trainingNotes[s.id]?`<div class="callout gap"><b>Reading the curves</b><p>${esc(trainingNotes[s.id])}</p></div>`:''}
 ${curves.length?`<div class="gap"><select class="chartselect" id="curve" aria-label="Training chart"></select></div><div id="chartContainer"></div>`:''}</div></section>
 <section id="evidence">${head('Evidence & runs','Links open the research branch. The short code identifies the source file at build time.',`<a class="text" href="#jobs">Run ledger →</a>`)}
 <details class="panel" open><summary>Source files · ${Object.keys(s.sources).length}</summary>${Object.entries(s.sources).map(([k,p])=>sourceRow(k,p)).join('')}</details>
 ${studyJobs.length?`<details class="panel"><summary>Related Isambard jobs · ${studyJobs.length}</summary>${runs(studyJobs)}</details>`:''}</section>
 <div class="spread gap"><a class="text" href="#log">← All experiments</a><button class="text" data-jump="content">Back to top ↑</button></div></div>`;
 if(hasData){results(s);timingChart(s)}if(curves.length)chartsFor(s)
}
const paperIndex=r=>Object.values(r).filter(x=>typeof x==='string').join(' ').toLowerCase();
const external=(url,name)=>`<a class="text" target="_blank" rel="noopener noreferrer" href="${esc(url)}">${esc(name)} ↗</a>`;
const publication=r=>`<div class="citation">${external(r.url,r.source)}<p>${esc(r.locator)}</p><div class="tags">${Object.entries(r.links||{}).map(([k,v])=>external(v,k)).join('')}</div></div>`;
const paperFields=[['train','Training examples'],['schedule','Training duration and hardware'],['test','Held-out data and aggregation'],['inference','Inference and stopping rule'],['caveat','Limits of this comparison']];
function paperDetails(r){
 return `<div class="profile">
 <div class="spread"><h3>${esc(r.model)} · ${r.score} on ${esc(r.dataset)}</h3><a class="text" href="#papers/${r.id}">Link to this result ↗</a></div>
 <div class="bodycols">${paperFields.slice(0,4).map(([key,title])=>`<div><h4>${title}</h4><p>${esc(r[key])}</p></div>`).join('')}</div>
 <div class="callout warn"><b>${paperFields[4][1]}</b><p>${esc(r.caveat)}</p></div>
 ${publication(r)}</div>`
}
const compareSet=new Set();
function comparisonMatrix(){
 const picks=[...compareSet].map(id=>D.published.find(r=>r.id===id));
 const rows=[['score','Reported score'],['metric','Scoring rule'],['params','Parameters'],...paperFields,['source','Evidence']];
 dialog('Published protocols',`<p class="sub">Compare data and inference before interpreting scores. An epoch, a weight update and an inference step measure different things.</p>
 <div class="scroll"><table class="matrix"><thead><tr><th>Protocol</th>${picks.map(r=>`<th>${esc(r.model)} · ${esc(r.dataset)}<br>${esc(r.setting)}</th>`).join('')}</tr></thead>
 <tbody>${rows.map(([k,t])=>`<tr><th scope="row">${t}</th>${picks.map(r=>`<td>${k==='source'?publication(r):esc(r[k])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`);
}
function papers(id){
 const list=D.published;
 const names=[...new Set(list.map(r=>r.model))].sort();
 content.innerHTML=intro('Literature   /   '+new Set(list.map(r=>r.source)).size+' papers','Published baselines','These are scores reported by the authors. Open any row for training examples, optimizer steps or epochs, held-out data, inference loops and the original source. Check two or more rows to compare protocols.',`<button class="quiet" id="papersCsv">Export visible rows ↓</button>`)+
 `<div class="sub paperCross">Looking for our measurements on those files? <a class="text" href="#scoreboard">Official scoreboard →</a></div><div class="dual scopeCards"><article class="card pad"><div class="kicker">Maze · How our tests differ</div><h3>Which shortest route counts?</h3>
 <p>Maze-Hard uses 1,000 training and 1,000 test mazes. EBR’s five attempts score <a class="text" href="#papers/ebr-maze-exact-5x16">88.27% exact</a> or <a class="text" href="#papers/ebr-maze-path-5x16">94.77% for any shortest path</a> on the same outputs. Maze-Unique is a separate dataset.</p>
 <p>Our <a class="text" href="#study/baseline">98.625% result</a> uses 8,192 generated mazes, two separately evaluated EBR copies trained on extra layouts, a learned reader and a check that the rest of the grid is preserved.</p>
 <a class="text" href="#plan/matchmaze">Earlier Maze-Hard proposal →</a></article>
 <article class="card pad"><div class="kicker">Sudoku · How our tests differ</div><h3>Which boards and how many tries?</h3>
 <p>Sudoku-Extreme has 422,786 test boards. The common small-data setup starts with 1,000 training boards and transforms them. Some papers test a subset. <a class="text" href="#papers/infiloop-sdk">InfiLoop</a> can use a Sudoku checker to choose among runs at different depths.</p>
 <p>We used <a class="text" href="#study/sudoku">16,384 generated boards</a> or <a class="text" href="#study/sudokureader">32,768 training-file boards</a> held out from reader fitting. These internal cohorts have different difficulty and the solver’s exposure to the latter is unknown. The <a class="text" href="#scoreboard/serial16">official replay</a> now covers the entire test split.</p>
 <a class="text" href="#plan/matchsudoku">How to match Sudoku-Extreme →</a></article></div>
 <div class="filter wide"><input type="search" id="paperquery" aria-label="Search publications" placeholder="Find model, metric, schedule…">
 <select aria-label="Publication task" id="paperTask">${options([['','Both tasks'],['Maze','Maze'],['Sudoku','Sudoku']],'')}</select>
 <select aria-label="Publication model" id="paperModel">${options([['','All models'],...names.map(n=>[n,n])],'')}</select>
 <button id="resetPapers" class="text reset">Clear filters</button></div>
 <div class="spread paperTools"><p id="paperCount" aria-live="polite"></p><div class="flex"><button id="clearPicks" class="text">Clear selection</button><button class="action" id="compare">Compare selected</button></div></div>
 <div id="literature"></div>
 <div class="callout wide"><b>Reading the units</b><p>One epoch follows a paper’s sampling convention. A training update changes weights. A test-time loop reuses those weights and may call a block several times. A start is a new attempt on the same input. A seed usually denotes a separate training run. M means million parameters. Missing details are marked where the authors did not report them.</p></div>`;
 let visible=[];
 const refreshPicks=()=>{
  $('#compare').textContent='Compare selected ('+compareSet.size+')';
  $('#compare').disabled=compareSet.size<2;$('#clearPicks').hidden=!compareSet.size;
 };
 function draw(){
  const q=$('#paperquery').value.trim().toLowerCase(), task=$('#paperTask').value, model=$('#paperModel').value;
  visible=list.filter(r=>(!task||r.task===task)&&(!model||r.model===model)&&paperIndex(r).includes(q));
  $('#paperCount').textContent=visible.length+' of '+list.length+' published results · grouped by task';
  $('#papersCsv').disabled=!visible.length;
  $('#literature').innerHTML=['Maze','Sudoku'].map(t=>{
   const subset=visible.filter(r=>r.task===t);
   if(!subset.length)return '';
   return `<section>${head(t+' · '+subset.length+' results',t==='Maze'?'Check the dataset and path criterion. Several different routes can be equally short.':'Check the number of test boards and whether a verifier can use Sudoku rules.')}
   <div class="card catalog"><div class="paperRow paperLabels"><span>Pick</span><span>Model · size</span><span>Test setting</span><span>Scoring rule</span><span class="right">Reported</span></div>
   ${subset.map(r=>`<article data-paper="${r.id}" class="paperItem"><div class="paperRow">
   <label><input aria-label="Compare ${esc([r.model,r.dataset,r.setting,r.score].join(' '))}" type="checkbox" data-compare="${r.id}" ${compareSet.has(r.id)?'checked':''}></label>
   <button id="pub-${r.id}" aria-expanded="false" aria-controls="details-${r.id}" data-pub="${r.id}"><span class="pubName"><b>${esc(r.model)}</b><small>${esc(r.params)}</small></span>
   <span class="setting"><b>${esc(r.dataset)}</b><small>${esc(r.setting)}</small></span>
   <span class="pubMetric">${esc(r.metric)}</span><strong>${esc(r.score)} <span class="openIcon">+</span></strong></button></div>
   <div hidden id="details-${r.id}">${paperDetails(r)}</div></article>`).join('')}</div></section>`
  }).join('')||'<p class="empty">No published results match these filters.</p>';
  refreshPicks()
 }
 $('#paperquery').oninput=draw;$('#paperTask').onchange=draw;$('#paperModel').onchange=draw;
 $('#resetPapers').onclick=()=>{$('#paperTask').value=$('#paperModel').value=$('#paperquery').value='';draw()};
 $('#clearPicks').onclick=()=>{compareSet.clear();$$('[data-compare]').forEach(x=>x.checked=false);refreshPicks()};
 $('#papersCsv').onclick=()=>csv('published-baselines',visible);$('#compare').onclick=comparisonMatrix;
 $('#literature').onchange=e=>{const el=e.target;if(el.dataset.compare){compareSet[el.checked?'add':'delete'](el.dataset.compare);refreshPicks()}};
 $('#literature').onclick=e=>{
  const btn=e.target.closest('[data-pub]');if(!btn)return;
  const pane=document.getElementById(btn.getAttribute('aria-controls'));
  pane.hidden=!pane.hidden;btn.setAttribute('aria-expanded',String(!pane.hidden));
  btn.querySelector('.openIcon').textContent=pane.hidden?'+':'−'
 };
 draw();
 const target=id&&document.getElementById('pub-'+id);
 if(target){target.click();target.closest('article').scrollIntoView({block:'start'})}
}

const work=x=>Number(x).toLocaleString('en-US',{maximumFractionDigits:3});
const statusOf=g=>g.rows[0].exact!=null?'Verified':!g.jobs.length?'Planned':g.jobs.every(j=>j.state==='COMPLETED')?'Checking results':g.jobs.every(j=>j.state==='PENDING')?'Queued at snapshot':g.jobs.every(j=>j.state==='RUNNING')?'Running at snapshot':g.jobs.some(j=>['FAILED','CANCELLED','TIMEOUT'].includes(j.state))?'Incomplete':'Awaiting verification';
const protocolStudy=(g,r)=>g.id==='sudoku'?'sudoku':g.id==='editor'?'budget':r.id==='continued_gain'?'frontier':['mixed','two'].includes(r.id)?'mixed':'baseline';
const ledgers={};
function officialRowDetails(g,r,metric,rival){
 const sdk=g.id==='sudoku',h=g.id==='history';
 const jobs=(r.jobs||g.jobs.map(j=>j.id)).join(' · ');
 const extra=sdk?`${r.total_steps} TRM rounds × 21 calls to the shared network = ${num(r.module_calls)} calls (${num(r.block_calls)} layer evaluations). Longest chain · ${r.depth} rounds, ${num(r.module_depth)} calls.`:
 r.extended?`Continue ${r.extended} of 1,000 mazes. Mean depth ${work(r.mean_depth)}. Mean total ${work(r.total_steps)} and maximum ${num(r.max_steps)}. Time includes padding the final batch.`:
 g.id==='editor'?`8 starts × 42 solver steps. ${r.id==='width8'?'The reader chooses among the eight original grids.':'Four workers each run four editor rounds. Their sixteen revision updates are additional to the 336 solver steps. The reader chooses among twelve grids.'}`:
 `${r.starts} starts. Maximum chain ${work(r.depth)} solver steps. All branches together use ${work(r.total_steps)} solver steps.${r.candidates?' Up to '+num(r.candidates)+' candidate grids.':''}`;
 const pt=g.pairs.find(p=>(p.metric||'exact')===metric&&((p.a===r.id&&p.b===rival.id)||(p.b===r.id&&p.a===rival.id)));
 const forward=pt?.a===r.id;
 const paired=pt?`<p>Against ${esc(rival.name)} this method gains ${num(forward?pt.gains??pt.wins:pt.losses)} decisions and loses ${num(forward?pt.losses:pt.gains??pt.wins)}. ${pt.exploratory?'This additional pairing was calculated after scoring. ':''}${pt.low==null?'':ci(forward?pt:{...pt,low:-pt.high,high:-pt.low})+' pp.'}</p>`:'';
 return `<div class="profile">
 <div class="spread"><h3>${esc(r.name)}</h3><a class="text" href="#scoreboard/${r.id}/${metric}/${rival.id}">Link to this comparison ↗</a></div>
 <div class="bodycols">
 <div><h4>Training and weights</h4><p>${esc(r.training)}</p></div>
 <div><h4>How it chooses one answer</h4><p>${esc(r.rule)}</p></div>
 <div><h4>Inference work per puzzle</h4><p>${extra}</p></div>
 <div><h4>${esc(g.dataset)} · ${num(g.n)} puzzles</h4><p>${r[metric]!=null?`${num(r.counts?.[metric]??r.count)} of ${num(r.total)} decisions correct. ${r.by_seed?.length?'Individual runs · '+r.by_seed.map(x=>'seed '+x.seed+' at '+pct(x[metric])+' and '+val(x.ms,2)+' ms').join(' / ')+'.':''} Mean time ${val(r.ms,3)} ms per puzzle, or ${work(r.ms*g.n/1000)} GPU seconds for one pass.`:'No verified full-split measurement yet. Partial scores and development timings are excluded.'}</p>${paired}</div>
 </div>
 ${h?`<p>${esc(r.caveat)}</p>`:''}<p class="sub">GH200 · batch ${g.batch}${jobs?' · Isambard '+jobs:''}</p>
 <div class="tags">${h?'':`<a href="#study/${protocolStudy(g,r)}" class="text">Related internal study →</a>`}
 ${href(g.protocol,'Protocol')} ${href(g.source,r.ms==null?'Planned settings':'Evidence')} <a class="text" href="#papers/${sdk?'trm-mlp-sudoku':'ebr-maze-exact-5x16'}">Original paper →</a></div></div>`
}
function benchmarkHighlights(){
 const groups=Object.fromEntries(D.official.groups.map(g=>[g.id,g]));
 if(!groups.maze?.rows[0].exact||!groups.sudoku?.rows[0].exact)return '';
 const m=k=>named(groups.maze,k),s=k=>named(groups.sudoku,k);
 const row=r=>`<a href="#scoreboard/${r.id}" class="stepRow benchmarkStep"><span>${esc(r.name)}<small class="rowrole">Depth ${r.depth} · ${work(r.total_steps)} total${r.extended?' on average':''}</small></span><b>${pct(r.exact)}</b><span>${val(r.ms,2)} ms</span></a>`;
 return `<div class="dual overview">
 <article class="card pad"><div class="kicker">Maze-Hard · 1,000 mazes · exact match</div><h3>What does the learned reader add?</h3>
 <p>We trained each public EBR copy for 12,000 extra updates. The first two rows use the same seeds and procedure to generate 24 grids from eight 168-step attempts. The third spends fewer steps on easier mazes. The fourth uses four starts from each of two checkpoints at 42 steps.</p>
 ${['continued_mode','continued_full','continued_gain','mixed'].map(k=>row(m(k))).join('')}
 <p>The reader gains <b>${signed(m('continued_full').exact-m('continued_mode').exact)} pp</b> over the frequency rule. Selective depth gets one fewer exact answer in 2,000 decisions and uses ${val(100*(1-m('continued_gain').ms/m('continued_full').ms),1)}% less time. The paired 95% interval [−0.205, +0.101] pp leaves open a loss greater than 0.10 pp.</p>
 <p class="sub">Mixing public and further-trained weights reaches ${pct(m('mixed').shortest)} for any shortest route. Compared with two further-trained copies, it gains 0.950 pp on routes but loses 0.050 pp on exact match.</p></article>
 <article class="card pad"><div class="kicker">Sudoku-Extreme · 422,786 boards · exact match</div><h3>Do branching and selection beat serial depth?</h3>
 <p>Use the same frozen TRM-MLP for 26 total rounds. The serial solver returns its last board. Forks try two digits at an uncertain blank. Views change grid coordinates and digit names. Each search picks one board by confidence.</p>
 ${['serial26','uncertainty','views','hybrid'].map(k=>row(s(k))).join('')}
 <p>Without transformations, forks and confidence selection gain <b>${signed(s('uncertainty').exact-s('serial26').exact)} pp</b> over serial inference. With two views, adding forks and reallocating depth gains <b>${signed(s('hybrid').exact-s('views').exact)} pp</b> over views alone.</p>
 <p class="sub">The two-view methods use Sudoku symmetries. No rule checker selects a board. We still need a serial run that selects among all 26 readings and a random-blank control to isolate why forking helps.</p></article>
 </div>`
}
function speedChoice(g,metric){
 const rows=g.rows;
 const low=Math.floor(Math.min(...rows.map(r=>r.ms))*100)/100;
 const high=Math.ceil(Math.max(...rows.map(r=>r.ms))*100)/100;
 if(!Number.isFinite(high)||!(high>low))return '';
 return `<div class="speed"><div><label for="cap-${g.id}">Time budget per puzzle</label> <b data-cap-label></b><input type="range" min="${low}" max="${high}" value="${high}" step=".01" id="cap-${g.id}"></div><div data-best aria-live="polite"></div></div>`
}
function pickSpeed(section,g,metric){
 const range=section.querySelector('input[type=range]');
 if(!range)return;
 const state=ledgers[g.id];
 function show(){
  const cap=Number(range.value);state.cap=cap;
  const best=g.rows.filter(r=>r.ms<=cap).sort((a,b)=>b[metric]-a[metric]||a.ms-b.ms)[0];
  section.querySelector('[data-cap-label]').textContent=val(cap,2)+' ms';
  section.querySelector('[data-best]').innerHTML=best?`<span class="sub">Highest observed score within budget</span><br><a class="text" href="#scoreboard/${best.id}/${metric}/${state.reference}">${esc(best.name)} · ${pct(best[metric])} at ${val(best.ms,3)} ms →</a>`:'No measured method fits this budget.';
 }
 if(state.cap!=null)range.value=state.cap;
 range.oninput=show;show()
}
function pairedBoard(g,metric){
 const pairs=g.pairs.filter(p=>!p.exploratory&&(p.metric||'exact')===metric);
 if(!pairs.length)return '';
 const rows=Object.fromEntries(g.rows.map(r=>[r.id,r]));
 const sdk=g.id==='sudoku';
 return `<details class="panel boardpairs"><summary>Matched comparisons · ${pairs.length} tests with paired outcomes</summary>
 <div class="pad"><p>This table lists the planned comparisons. Selecting a different baseline above also shows additional pairings inside the expanded method rows. Each row gives the first method minus the second. Gains count decisions only the first got right. Losses count the reverse. Confidence intervals use 20,000 paired resamples of ${sdk?'whole boards':'whole mazes with both runs kept together. For selective depth, we resample intact batches because the mazes compete for extra steps'}. These descriptive 95% intervals hold the trained weights fixed and do not adjust for multiple comparisons. A dash means no interval is estimated.</p></div>
 <div class="scroll"><table><thead><tr><th>Method and baseline</th><th>Change (pp)</th><th>95% interval (pp)</th><th>Gains</th><th>Losses</th></tr></thead><tbody>
 ${pairs.map(p=>`<tr><td>${esc(rows[p.a].name)} · ${pct(rows[p.a][metric])}<small class="rowrole">vs ${esc(rows[p.b].name)} · ${pct(rows[p.b][metric])}</small></td>
 <td class="num">${signed(p.delta_pp??p.delta)}</td><td class="num">${p.low==null?'—':'['+signed(p.low)+', '+signed(p.high)+']'}</td>
 <td class="num">${num(p.gains??p.wins)}</td><td class="num">${num(p.losses)}</td></tr>`).join('')}</tbody></table></div></details>`
}
function drawBoard(g){
 const sdk=g.id==='sudoku',history=g.id==='history';
 const state=ledgers[g.id]??={metric:'exact',order:'score',reference:g.reference,open:''};
 const {order,metric,reference,open}=state;
 const scores=g.rows[0].exact!=null;
 const rival=g.rows.find(r=>r.id===reference);
 const labels={exact:'Exact match',shortest:'Any shortest route',strict:'Grid-preserving shortest route'};
 const orderBy={score:'Highest score',ms:'Fastest',total_steps:'Least work',depth:'Shortest depth'};
 const rows=g.rows.slice().sort((a,b)=>order==='score'?(b[metric]??0)-(a[metric]??0)||(a.ms??0)-(b.ms??0):(a[order]??0)-(b[order]??0));
 const section=document.getElementById('board-'+g.id);
 const menus=(key,title,values)=>`<label>${title}<select data-choice="${key}">${options(values,state[key])}</select></label>`;
 section.innerHTML=head(g.dataset+' · '+g.title,num(g.n)+' test puzzles · '+(history?'Archived measurements':'Fixed methods')+' · GH200 · batch '+g.batch,`<div class="flex"><span class="tag">${statusOf(g)}</span><button class="quiet" data-export="${g.id}">CSV ↓</button></div>`)+
 `<div class="card boardcard"><div class="boardTop">
 <p>${esc(g.intro)}</p>
 ${g.id==='editor'&&scores?`<div class="callout editorResult"><strong>Does a second attempt help?</strong><p>After 8,000 updates, the editor using its own predictions and the one also seeing a peer both scored 92.000% exact. After 16,000 updates, the first scored 92.350% and the second 92.200%. Both found valid shortest routes on 98.000% of decisions.</p>
 <p>The longer-trained private editor gained 13 exact decisions and lost 2 against the no-editor baseline. It added 0.493 ms per maze. The peer comparison remains uncertain (−0.150 pp, 95% interval [−0.400, +0.050]). <a href="#scoreboard/paired_16000/exact/private_16000" class="text">Inspect sharing at 16,000 updates →</a></p></div>`:''}
 <p class="sub paperCrosslink">${sdk?external('https://huggingface.co/datasets/sapientinc/sudoku-extreme/tree/58942f96baeb572ca3127e2a9e9c70f330783d6b','Official test split')+' · '+external('https://huggingface.co/gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp/tree/256f32fcbe7123e8bf8c449410773a5ad311dbc5','Reproduction weights'):external('https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/tree/549754de3d67eebe57b6b22c7d226b9412d55b07','Official test split')+' · '+external('https://huggingface.co/wxingxu/ebr/blob/da0172a51409281079094bb5f6d19b5bdc1c44bb/maze-hard/maze.pth','EBR weights')} · ${href(g.protocol,'Protocol')}</p>
 ${g.jobs.length?`<details class="runinfo"><summary>Isambard runs · ${g.jobs.map(j=>j.id).join(' · ')} · checked ${D.official.checked} UTC</summary>${g.jobs.map(j=>`<p>Job ${j.id} · ${esc(j.state)} · elapsed ${j.elapsed} · time limit ${j.limit}</p>`).join('')}</details>`:''}
 <div class="filter">
 ${!sdk&&!history?menus('metric','Score by',Object.entries(labels)):''}
 ${menus('order','Order by',Object.entries(orderBy))}${menus('reference','Baseline',g.rows.map(r=>[r.id,r.name]))}
 </div>
 ${scores?speedChoice(g,metric):''}<p class="sub">${scores?`<strong>Best observed ${labels[metric].toLowerCase()} · ${pct(Math.max(...rows.map(r=>r[metric])))}</strong>. Each change is the method’s score minus the baseline, ${esc(rival.name)} (${pct(rival[metric])}). Differences are in percentage points. Rankings are descriptive.`:'The table shows the fixed inference schedule. Dashes remain until every run in this group has passed verification.'} Select a method for details.</p></div>
 <div class="scroll"><table class="scoreTable" aria-label="${esc(g.title)}"><thead><tr><th>Method</th><th>${labels[metric]}</th><th>Change (pp)</th><th>Depth</th><th>Total steps</th><th>ms / puzzle</th></tr></thead>
 <tbody>${rows.map(r=>`<tr class="pick ${r.id===open?'picked':''}" data-official="${r.id}"><td><button class="method" aria-expanded="${r.id===open}"><span>${r.id===open?'−':'+'}</span><span>${esc(r.name)}<small class="rowrole">${r.id===reference?'Baseline · ':''}${sdk?(r.uses_symmetry?'Uses Sudoku symmetries':'Original orientation'):g.id==='editor'?(r.id==='width8'?'Originals only':'Four edited drafts'):history?'Original 1,000 training mazes':r.training.includes('additional')||r.training.includes('extra')?'Extra training data':'Public weights only'}</small></span></button></td>
 <td class="num ${scores&&r[metric]===Math.max(...rows.map(x=>x[metric]))?'best':''}">${pct(r[metric])}</td><td class="num">${!scores?'—':r.id===reference?'Ref.':signed(r[metric]-rival[metric])}</td><td class="num">${work(r.depth)}</td><td class="num">${work(r.total_steps)}${r.extended?' avg':''}</td><td class="num">${val(r.ms,3)}</td></tr>
 ${r.id===open?`<tr class="more"><td colspan="6">${officialRowDetails(g,r,metric,rival)}</td></tr>`:''}`).join('')}</tbody></table></div>
 <div class="tabfoot">${sdk?'A TRM step is one round of 21 shared network calls. The table counts rounds. We sum time over all three shards and divide by 422,786 boards.':history?'The two branching models also execute 80 learned merges. These are timed and listed separately from solver steps.':'Each step is one EBR descent update. Two separate runs give 2,000 decisions on the same 1,000 mazes. Timing includes the partially filled final batch.'} ${g.id==='editor'?'The four editing rounds per draft add work beyond the solver steps and are included in measured time.':''}</div></div><div class="officialPlot"></div>${pairedBoard(g,metric)}`;
 if(scores)timingChart({id:g.id,metric,rows:g.rows,primary:[g.rows.reduce((x,y)=>x[metric]>=y[metric]?x:y).id]},section.querySelector('.officialPlot'),true);
 pickSpeed(section,g,metric);
 section.querySelectorAll('select').forEach(el=>el.onchange=()=>{state[el.dataset.choice]=el.value;drawBoard(g);section.querySelector('[data-choice="'+el.dataset.choice+'"]').focus({preventScroll:true})});
 section.querySelectorAll('[data-official]').forEach(el=>el.onclick=()=>{
  const id=el.dataset.official;state.open=state.open===id?'':id;drawBoard(g);
  section.querySelector('[data-official="'+id+'"] button').focus({preventScroll:true})
 });
 section.querySelector('[data-export]').onclick=()=>csv('official-'+g.id,rows.map(r=>({dataset:g.dataset,n_puzzles:g.n,group:g.id,batch:g.batch,status:statusOf(g),metric,reference,delta_pp:scores?r[metric]-rival[metric]:null,...r})))
}
function scoreboard(id){
 const [, ,metric,reference]=location.hash.slice(1).split('/');
 const all=D.official.groups.slice().sort((a,b)=>Number(b.rows[0].exact!=null)-Number(a.rows[0].exact!=null));
 content.innerHTML=intro('Official test sets   /   '+D.official.checked+' UTC','Benchmark scoreboard','Our runs on the full public Maze-Hard and Sudoku-Extreme test files. Each method returns one grid per puzzle. Scores default to exact agreement with every cell in the stored answer.',`<a class="quiet" href="#papers">Published baselines →</a>`)+
 `<div class="scope"><div><strong>What can we compare?</strong> Rank methods within a table. Prior studies examined all 1,000 Maze-Hard mazes and a subset of Sudoku-Extreme. We fixed the new methods before scoring. These results describe performance on the public benchmarks. They cannot establish generalization to untouched puzzles.</div></div>
 ${nLink()}${rbLink()}${benchmarkHighlights()}<div class="dual"><div class="callout"><h4>Depth and total steps</h4><p>Depth counts the longest chain of dependent solver updates. Total steps add up all attempts and branches, counting a shared prefix once. Five independent runs of 336 steps have depth 336 and cost 1,680 steps. EBR and TRM use different units.</p></div>
 <div class="callout"><h4>Execution time</h4><p>We synchronize a GH200 before and after each method and divide elapsed time by the number of puzzles. This measures batched throughput, including selection. The implementation executes Sudoku branches sequentially, so a shorter dependency chain can take as long as a deeper one. Loading, warm-up and grading are excluded. Lower milliseconds per puzzle is faster.</p></div></div>
 <p class="sub wide">The scoreboard is an offline snapshot. For the new Maze runs, switch the scoring rule to count any shortest route, or require the rest of the input grid to stay unchanged as well. Only full test sets receive a score. <a class="text" href="#papers">Compare the authors’ protocols →</a></p>
 <div class="sectionnav">${all.map(g=>`<button data-jump="board-${g.id}">${esc(g.title)} ↓</button>`).join('')}</div>
 ${all.map(g=>`<section class="bench" id="board-${g.id}"></section>`).join('')}`;
 for(const g of all){
  drawBoard(g);
  if(g.rows.some(r=>r.id===id)){
   const state=ledgers[g.id];
   state.metric=['exact','strict','shortest'].includes(metric)&&g.rows[0][metric]!=null?metric:'exact';
   state.reference=g.rows.some(r=>r.id===reference)?reference:g.reference;
   state.open=id;drawBoard(g);
   document.querySelector('[data-official="'+id+'"]').scrollIntoView({block:'start'})
  }
 }
}

const ROB=D.robust;
const rbLabel={serial:'Serial · final',archive:'Serial · confidence',noop:'Unchanged children',uncertainty:'Uncertain blank',random:'Random blank',views:'Two ordinary views',hybrid:'Two views · uncertain',hybrid_random:'Two views · random',continued_full:'Learned reader',continued_mode:'Most frequent grid',continued_archive:'Minimum energy',continued_short:'Early reader',continued_gain:'Selective depth',two:'Two continued solvers',mixed:'Continued + original'};
const rbRule={
 serial:'Run one ordinary trajectory and return its last grid at round 26.',
 archive:'Run exactly the same trajectory, saving the grid after every round. Pick the most confident of all 26 readings.',
 noop:'At rounds 6, 10 and 14, copy the state twice and give each copy two ordinary rounds. Keep both duplicate readings. This spends the same work as a fork without suggesting a digit.',
 uncertainty:'At rounds 6, 10 and 14, select the blank whose two most likely digits are closest in probability. Try one digit per child. Compare the three parents and six released children.',
 random:'Use the identical clock and local top two digits, choosing the blank uniformly at random each time. This isolates the importance of choosing the site.',
 views:'Use the original puzzle and an equivalent rearrangement. Take 13 rounds on each and choose among all 26 readings after undoing the rearrangement.',
 hybrid:'Run both views to round 9. On each, make a pair of temporary guesses at its most uncertain blank. Select among both parents at 9 and all four children at 11.',
 hybrid_random:'Keep the rearrangement, clock, ranking, and six candidates per decision. Choose a uniformly random blank independently in each view before trying its top two digits.'
};
const rbQuestions=[
 ['uncertainty','archive','Can forks beat keeping every serial answer?'],
 ['uncertainty','random','Does choosing the blank matter?'],
 ['hybrid','views','Do forks add to two ordinary views?'],
 ['hybrid','hybrid_random','Does location matter in both views?'],
 ['continued_full','continued_mode','Can a trained reader beat a vote?'],
 ['continued_full','continued_archive','Can it beat the solver’s energy score?']
];
const rbPrimaries=()=>rbQuestions.map(([a,b,q],i)=>{
 const maze=i>3, g=maze?ROB.maze?.natural:ROB.fresh;
 return {a,b,q,maze,g,c:g?.pairs.find(p=>p.a===a&&p.b===b&&p.status)}
});
function rbLink(){
 const ready=rbPrimaries().filter(r=>r.c),positive=ready.filter(r=>r.c.status==='supported').length;
 return `<a class="rbLink" href="#robustness"><div><div class="kicker">Robustness · ${shortDate(ROB.checked)}</div><strong>Which gains hold up on new puzzles?</strong><p>16,384 Sudoku puzzles and 3,072 new mazes, plus 1,024 matched variants. ${ready.length?positive+' of '+ready.length+' verified comparisons meet the preset rule.':'Six comparisons fixed before evaluation.'}</p></div><b>Inspect tests →</b></a>`
}
const rbCI=c=>!c||c[0]==null?'No estimate':'['+signed(c[0])+', '+signed(c[1])+']';
const rbRow=(g,id)=>g.groups?g.groups[id]:named(g,id);
const rbState=c=>c?({supported:'Supported',unresolved:'Inconclusive',reversed:'Reversed'}[c.status]):'Awaiting checks';
function rbForest(){
 const arms=rbPrimaries();
 const span=Math.max(1,...arms.flatMap(({c})=>c?[c.delta_pp,...c.ci_adjusted_pp].map(Math.abs):[]));
 const limit=Math.ceil(span*2)/2, pos=x=>50+48*x/limit;
 return `<div class="card rbForest"><div class="rbLine rbKey"><span>Tested method vs baseline</span><span class="rbTicks"><i>−${limit} pp</i><i>0</i><i>+${limit} pp</i></span><span>Change · 99.17% interval</span></div>${arms.map(({a,b,maze,q,c,g},i)=>{
 const metric=maze?'strict':'exact',ci=c?.ci_adjusted_pp;
 const sensitivity=ROB.influence?.find(s=>s.a===a&&s.b===b);
 return `<details class="rbArm"><summary class="rbLine"><span><small>${maze?'Maze · strict':'Sudoku · exact'} &nbsp; / &nbsp; 0${i+1}</small><strong>${q}</strong><span>${rbLabel[a]} vs ${rbLabel[b]}</span></span>
 <span class="rbTrack" aria-hidden="true">${c?`${ci[0]==null?'':`<i style="left:${pos(ci[0])}%;width:${pos(ci[1])-pos(ci[0])}%"></i>`}<b style="left:${pos(c.delta_pp)}%"></b>`:''}</span>
 <span>${c?`<strong>${signed(c.delta_pp)} pp</strong><span>${rbCI(ci)}</span>`:''}<small class="rb-${c?.status||'wait'}">${rbState(c)} &nbsp; ⌄</small></span></summary>
 <div class="rbMore">${c?`<p>${rbLabel[b]} solved <b>${pct(rbRow(g,b)[metric])}</b>. ${rbLabel[a]} solved <b>${pct(rbRow(g,a)[metric])}</b>. We gained ${num(c.gains)} and lost ${num(c.losses)} decisions across ${num(c.trials??g.n*2)} matched evaluations.</p>
 <p>${maze?'Fits 17 and 53':c.by_fit_pp.length>1?'Three matched draws':'Fixed model'} · ${c.by_fit_pp.map(signed).join(' / ')} pp. ${maze?'Both fits share the same layouts.':'24 and 23 clues · '+c.by_stratum_pp.map(signed).join(' / ')+' pp.'}</p>`:''}
 ${sensitivity?`<p>On ${num(sensitivity.any_change)} different puzzles, correctness changed at least once. After averaging repeats, ${num(sensitivity.more)} puzzles improved and ${num(sensitivity.fewer)} declined. Removing any one batch left a change between ${signed(sensitivity.omitting_one_batch_pp[0])} and ${signed(sensitivity.omitting_one_batch_pp[1])} pp.</p>
 ${!maze?`<p>Exploratory 95% intervals by clue count · 24 clues ${rbCI(sensitivity.strata[0].ci95_pp)}, 23 clues ${rbCI(sensitivity.strata[1].ci95_pp)} pp.</p>`:''}
 ${sensitivity.leave_draw_out?`<p>Omit each draw in turn (exploratory 95% intervals) · ${sensitivity.leave_draw_out.map((d,k)=>`omit ${k+1} → ${signed(d.delta_pp)} ${rbCI(d.ci95_pp)}`).join(' / ')} pp.</p>`:''}`:''}
 ${c&&!maze?`<p>The chance of generating at least one correct grid changed by ${signed(c.availability_pp)} pp. The share of decisions where a correct grid was generated but overlooked changed by ${signed(c.availability_pp-c.delta_pp)} pp.</p>`:''}
 <p>${maze?i===4?'The vote counts identical complete grids. The trained reader can use the input, predicted grid, reading time and energy.':'Minimum energy ranks the same 24 grids using EBR’s own score. A positive result establishes the value of the complete trained selection procedure.':i%2===1?'Both sides spend the same 26 rounds, use the same parent readings and try two local digit choices. Only the rule for picking the blank changes.':'This tests the complete policy at equal total rounds. Depth and the number of candidate grids both change.'}</p>
 <a href="#robustness/${maze?'natural':'fresh'}" class="text">See the methods and per-puzzle costs →</a></div></details>`}).join('')}</div>`
}
function rbBands(){
 const sub=ROB.subgroups;
 const groups=(arr)=>`<div class="scroll"><table><thead><tr><th>Rating</th><th>Puzzles</th><th>Serial 26</th><th>Two views</th><th>Two views + forks</th><th>Change vs views</th><th>Simultaneous limits</th></tr></thead><tbody>${arr.map(g=>{
 const c=g.comparisons[1];return `<tr><td>${esc(g.label)}</td><td>${num(g.n)}</td>${['serial26','views','hybrid'].map(k=>`<td>${pct(named(g,k).exact)}</td>`).join('')}<td><b>${signed(c.delta)} pp</b></td><td>${rbCI([c.low,c.high])}</td></tr>`}).join('')}</tbody></table></div>`;
 return `<section class="card pad rbBlock" id="rb-bands"><div class="kicker">Retrospective · original 422,786 test results</div><h2>Does the Sudoku gain come from a single rating band?</h2>
 <p>We split the earlier Sudoku-Extreme results by the dataset’s numeric rating, keeping equal ratings together. All three methods use the same TRM-MLP checkpoint and 26 rounds. The difference measures the extra percentage of exact boards solved by two views with forks over two ordinary views.</p>
 ${groups(sub.groups)}
 <p>All four bands show a gain. It is smallest in the lowest band, where serial TRM already solves 98.85%. The highest-rated boards were easier for this model than the middle bands. Puzzle sources also differ across bands.</p>
 <details><summary>Check within the two largest common sources</summary><p>These are the two collections with at least 25,000 boards in each of the upper three bands. These boards are already counted above.</p>
 ${[...new Set(sub.sensitivity.map(g=>g.source))].map(src=>`<h4>${esc(src)}</h4>${groups(sub.sensitivity.filter(g=>g.source===src))}`).join('')}</details>
 <p class="sub">${esc(sub.uncertainty)} Every public puzzle has a distinct clue mask. Four rows share a solution with another board after renaming digits. Other related puzzles could still narrow the intervals. ${href('experiments/robustness/evidence/subgroups.json','All 30 comparisons')}</p></section>`
}

const rbTabs={fresh:'Sudoku · new',natural:'Maze · new',induced_unique:'Maze · altered',official:'Sudoku · public subset'};
const rbSetup={
 fresh:'We generated 65,536 puzzles and independently checked each has a unique answer. From each clue count (24 or 23), we kept the 8,192 with most blanks remaining after filling obvious single choices. We broke ties by solver search effort and then puzzle hash. All 16,384 stall with at least 42 blanks left. This makes the puzzles difficult for that simple procedure. TRM still solved 98.627% by serial inference, versus 87.056% on the full public benchmark. These scores apply to different populations.',
 official:'These 32,768 puzzles were included in the original Sudoku-Extreme scoreboard. Sort all 422,786 rows by rating and sample 8,192 from each quarter of the ordered list. Here equal ratings can fall in different quarters. We use new random draws to check the controls on familiar data. Only the full official split belongs on the scoreboard.',
 natural:'We drew 3,072 new layouts with the Maze-Hard generator. All have multiple shortest routes. The main score accepts any shortest route and requires the rest of the input grid to stay unchanged. Exact match instead requires every cell to agree with one reference route, so another correct path can fail that test.',
 induced_unique:'Starting from the first 1,024 new mazes, we blocked alternatives until only one shortest route remained. The start, goal and shortest distance stay fixed. We added 7–50 walls per maze, about 24 on average. Changes can come from the altered layout as well as removal of ties. The random starts are paired to the originals.'
};
function rbDesign(key){
 const maze=key==='natural'||key==='induced_unique';
 return `<h2>${maze?'Maze-Hard generator':'Sudoku'} · ${{natural:'3,072 new layouts',induced_unique:'1,024 single-route variants',fresh:'16,384 new boards',official:'32,768 previously scored boards'}[key]}</h2><p>${esc(rbSetup[key])}</p>
 <div class="dual"><div><h4>Model and training</h4>${maze?`<p>The public Energy-Based Reasoner (EBR) trained for 50,000 updates on 1,000 mazes. We continued it for 12,000 updates on 32,768 extra mazes. A separate reader learned to score its grids in 9,600 updates on 16,384 other mazes. We average two solver and reader fits, seeds 17 and 53, each returning one answer per maze.</p>`:`<p>All methods use the frozen gaoxin492 reproduction of the Tiny Recursive Model (TRM-MLP), step 16,275. Its Sudoku-Extreme configuration uses a global batch of 4,608. Precise training membership and weight averaging are unverified. No model was trained for these tests. A success matches all 81 digits, including clues.</p>`}</div>
 <div><h4>What changes?</h4>${maze?`<p>Each solver makes eight attempts. Save the predicted grid at steps 42, 84 and 168. Give the same 24 grids to three selectors. One votes for the most frequent full grid, one takes the lowest energy and one uses a trained reader. We verify identical grids and energies before scoring. The shorter policies change the search itself.</p>`:`<p>A fork copies the current state twice. Each child tries one of the two most likely digits for one round, then gets the original input back for another round. The parent stays unchanged. We choose a complete board by averaging each original blank’s highest token probability. No answer checker or cross-branch message is used.</p>`}</div></div>
 ${maze?`<p class="sub">We excluded 291,864 previous wall patterns and their rotations and reflections. Strict scoring uses the original puzzle and an independent path check after inference. <a class="text" href="#scoreboard/continued_full">See the public benchmark →</a></p>`:`<p class="sub">A second view permutes digits, rows and columns within Sudoku’s allowed symmetries and can transpose the board. It uses task knowledge. Matched methods share the transformation. Random policies report the mean of three deployments, each allowed one answer. A round runs the shared two-layer module 21 times. Every method spends 546 module calls. <a class="text" href="#scoreboard/hybrid">See the public benchmark →</a></p>`}
 ${chips(maze?['maze','ebr','reader','strict','exact','pp']:['trm','exact','pp'])}`
}
const rbMazeRules={
 continued_full:'Use the trained reader to rank the full archive. For a repeated grid keep its lowest-energy occurrence.',
 continued_mode:'Count identical grids. Break ties using average confidence on open cells, then use the fixed order.',
 continued_archive:'Choose the grid with lowest EBR energy across all attempts and reading depths.',
 continued_short:'At 42 steps let the trained reader choose among all eight attempts.',
 continued_gain:'Use the predicted benefit of another 126 steps to continue five of every 16 mazes. The other 11 stop at 42. The longest dependency chain is 168. Counts of steps and grids are averages.',
 mixed:'Make four attempts with the continued solver and four with the original release. The reader chooses among the eight grids at step 42.',
 two:'Make four attempts with each of the two continued solvers. The reader chooses among the eight grids at step 42.'
};
function rbAcross(){
 const a=ROB.fresh,b=ROB.official;
 if(!a?.content||!b?.content)return '';
 const series=g=>[g.groups.hybrid,g.groups.views,g.groups.hybrid_random,g.content.rows.find(r=>r.id==='ordinary'),g.content.rows.find(r=>r.id==='third')];
 const left=series(a),right=series(b),labels=['Two views · top two digits','Two ordinary views','Top two at random blanks','Top digit + unchanged child','Top digit + third choice'];
 return `<section class="card pad rbBlock" id="rb-across"><div class="kicker">Sudoku · controlled comparisons</div><h2>Which changes help on both Sudoku sets?</h2>
 <p>Every row uses the same TRM-MLP checkpoint and spends 26 rounds across the original view and one equivalent rearrangement. In the first row, the solver tries both leading digits at its most uncertain blank in each view. Each gain subtracts the row’s exact score from that first row, averaging three matched draws within each puzzle.</p>
 <div class="scroll"><table class="rbTable"><thead><tr><th>Method</th><th>New · 16,384</th><th>Gain in pp</th><th>Public subset · 32,768</th><th>Gain in pp</th></tr></thead><tbody>
 ${labels.map((title,i)=>`<tr><td>${title}</td>${[left,right].map(arr=>`<td>${pct(arr[i].exact)}</td><td>${i?signed(arr[0].exact-arr[i].exact):'—'}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
 <p>Adding a second guess consistently helped over an unchanged continuation. Rank 2 beat rank 3 by 0.134 points on previously scored public puzzles (95% interval +0.026 to +0.244). On new puzzles the 0.041-point difference remained uncertain (−0.014 to +0.096). A genuinely useful alternative may matter more than its exact rank.</p>
 <p class="sub">The last two rows are exploratory interventions designed after the public subset results. See paired counts, runtime and selection limits on <a class="text" href="#robustness/fresh">new boards</a> and the <a class="text" href="#robustness/official">public subset</a>. The full public benchmark score is <a class="text" href="#scoreboard/hybrid">90.050% →</a></p></section>`
}
function rbContent(g,key){
 const aux=g.content, top=g.groups.hybrid;
 const lower=aux?.additional;
 const when=ROB.jobs.find(j=>j.group==='content-'+key);
 return `<div class="rbStudy"><div class="kicker">Follow-up · exploratory · same Sudoku puzzles</div><h3>Does the runner-up digit add a useful alternative?</h3>
 <p>Keep both round-9 parents, the chosen blanks and the first guesses identical. In <em>each</em> view, change what the other child receives for a single round. We use the third-ranked digit or leave the blank untouched, then restore the original puzzle. Every method gets six grids, depth 11 and 26 rounds. The three random rearrangements match across methods.</p>
 ${aux?`<div class="scroll"><table class="rbTable"><thead><tr><th>Second child</th><th>Exact</th><th>Perfect choice</th><th>ms / puzzle</th><th>Gain from rank 2</th><th>vs perfect choice</th></tr></thead><tbody>
 <tr><td>Rank 2 · original</td><td>${pct(top.exact)}</td><td>${pct(top.available_pct)}</td><td>${val(top.ms)}</td><td>Reference</td><td>—</td></tr>
 ${aux.rows.map(r=>`<tr><td>${r.id==='third'?'Rank 3':'No inserted digit'}</td><td>${pct(r.exact)}</td><td>${pct(r.available)}</td><td>${val(r.ms)}</td><td>${signed(r.actual.delta_pp)} pp</td><td>${signed(r.perfect.delta_pp)} pp</td></tr>`).join('')}</tbody></table></div>
 ${key==='fresh'?'<p><strong>A second attempt helps, but how much does its rank matter?</strong> Supplying rank 2 improved exact solves by 0.124 points over an unmodified continuation. The 0.041-point gain over rank 3 had a 95% interval from −0.014 to +0.096. These puzzles do not resolve which of those guesses works better.</p>':''}
 <p>“Perfect choice” gives credit whenever <em>any</em> of the six grids is correct. The last column subtracts that ceiling from the original solver’s actual ${pct(top.exact)}. A positive gap means better selection alone could not close the difference with these candidates. Only the exact column is deployable.</p>
 <details><summary>Inspect paired counts, uncertainty and first-guess controls</summary>
 ${aux.rows.map(r=>`<h4>Rank 2 vs ${r.id==='third'?'rank 3':'an ordinary continuation'}</h4>
 <p>Matched choices · ${num(r.actual.gains)} gains and ${num(r.actual.losses)} losses. Change ${signed(r.actual.delta_pp)} pp ${rbCI(r.actual.ci95_pp)}. By draw · ${r.actual.by_fit_pp.map(signed).join(' / ')} pp.</p>
 <p>Against perfect choice · ${num(r.perfect.gains)} gains and ${num(r.perfect.losses)} losses. Change ${signed(r.perfect.delta_pp)} pp ${rbCI(r.perfect.ci95_pp)}. Additional memory for the control peaked at ${val(r.peak_bytes/1048576,1)} MiB.</p>`).join('')}
 <p>Replacing the first guess instead of the second with the ordinary round-11 reading gives perfect selection ${pct(lower.replace_rank1.rate_pct)}. Using ordinary rounds 9, 10 and 11 for both views gives ${pct(lower.relaxed_replace_both.rate_pct)}. These are hindsight limits from saved predictions. They have no separate inference cost measurement.</p>
 <p>We replayed ${num(3*g.n)} paired decisions. Intervals are nominal 95%, with repeat draws kept within each puzzle and batches resampled together. ${href('experiments/robustness/evidence/content_'+key+'.json','Full control results')}</p></details>`:`<p>Job ${when.id} · ${esc(when.state.toLowerCase())}. Measurements appear after candidate replay.</p>`}
 <p class="sub">We designed this follow-up after the public subset results. It uses the same boards, outside the six predeclared decisions. ${href('experiments/robustness/CONTENT.md','Follow-up protocol')}</p></div>`
}
function rbTable(key,g,metric){
 const maze=!g.groups, rows=(maze?g.rows:Object.values(g.groups)).slice().sort((x,y)=>y[metric]-x[metric]);
 const pairs=g.pairs.filter(p=>p.metric===metric);
 const cost=(x)=>Number.isInteger(x)?num(x):val(x,2);
 return `<div class="spread rbTitle"><h3>${maze?'Route selection':'Exact answers'} · ranked by ${metric==='strict'?'strict success':'exact match'}</h3>
 <button class="text" id="rbSave">Export methods ↓</button></div>
 <p class="sub">Select a row for its rule and individual runs. Depth is the longest dependent chain. Work adds steps across branches. Time is synchronized GH200 wall time per puzzle at batch ${maze?16:64}, including selection. ${maze?'Attempts with one solver run together in a batch. For two solvers we run two groups of four. Selective depth shows maximum depth and mean work.':'The implementation executes branches sequentially. Available counts a correct board anywhere among the candidates, even when selection missed it.'}</p>
 <div class="scroll"><table class="rbTable"><thead><tr><th>Method</th>${maze?'<th>Strict</th><th>Exact</th>':'<th>Exact</th><th>Available</th>'}<th>Grids</th><th>Depth</th><th>Work</th><th>ms / puzzle</th></tr></thead><tbody>
 ${rows.map((r,i)=>{
 const draws=maze?r.by_seed:g.rows.filter(d=>d.group===r.id);
 return `<tr class="pick" data-rb="${r.id}"><td><button class="text" aria-expanded="false" aria-controls="rb-info-${i}">${rbLabel[r.id]} ⌄</button></td><td>${pct(maze?r.strict:r.exact)}</td><td>${pct(maze?r.exact:r.available_pct)}</td><td>${num(r.mean_candidates??r.candidates)}</td><td>${num(r.depth)}</td><td>${cost(r.total_steps)}</td><td>${val(r.ms)}</td></tr>
 <tr id="rb-info-${i}" hidden><td colspan="7"><b>${esc((maze?rbMazeRules:rbRule)[r.id])}</b>
 <p>Peak extra GPU memory during a timed call · ${val((maze?r.peak_bytes:Math.max(...draws.map(d=>d.peak_bytes)))/1048576,1)} MiB. This excludes already resident weights and buffers.</p>
 <p>${maze?num(r.counts[metric])+' / '+num(r.total)+' correct across two fits.':num(r.successes)+' / '+num(r.scanned)+' correct decisions. The method had the answer but chose another grid '+num(r.available_total-r.successes)+' times.'}</p>
 <p>${draws.map((d,k)=>`${maze?'Fit '+d.seed:draws.length>1?'Draw '+(k+1):'Fixed'} · ${pct(d[metric])} · ${val(d.ms)} ms`).join('<br>')}</p>
 ${maze?'':`<p>${key==='fresh'?'24 / 23 clues':'Rating ranks Q1 to Q4'} · ${r.by_stratum_pct.map(pct).join(' / ')}</p>`}</td></tr>`}).join('')}</tbody></table></div>
 ${maze?`<p class="sub">For the three full-depth selectors, at least one of the 24 grids was correct on ${pct(g.available_pct[metric])} of decisions by this metric. That is the most a perfect selector could recover from those grids.</p>`:''}
 <div id="rb-time" class="officialPlot"></div>${maze?'<div id="rb-work" class="officialPlot"></div>':'<p class="sub">Total work is constant at 26 rounds for every row, so only execution time varies on the cost axis.</p>'}
 ${key==='natural'?`<div class="dual rbReading"><div class="callout"><h4>What selective depth saved</h4><p>Continuing five of every sixteen mazes cut average work from 1,344 to 651 steps. The observed time fell from 174.75 to 101.34 ms. Strict correctness never changed. On exact reference scoring, seven decisions improved and nine declined. This sample cannot guarantee equivalent accuracy.</p></div><div class="callout"><h4>Why the two metrics matter</h4><p>Four attempts from the original EBR and four from a continued solver achieved the highest strict score, 98.926%. Against using two continued solvers, that mix gained 0.846 points on strict success but lost 0.716 points on reference agreement. Several paths can be valid.</p></div></div>`:''}
 ${key==='induced_unique'?`<p>With ties removed, the reader still gained 1.221 points over voting and 0.928 over energy. The advantage of mixing solvers disappeared on this altered set. The layout changes limit any causal interpretation.</p>`:''}
 <h3 class="wide">Paired comparisons</h3><p class="sub">Every difference subtracts the named baseline on the same puzzles. Gains and losses count decisions across all matched draws or fits. Intervals marked * use the stricter six-test threshold. Other intervals describe individual comparisons at 95%. A constant batch difference gives no interval.</p>
 <div class="scroll"><table class="rbTable"><thead><tr><th>Tested method</th><th>Baseline</th><th>Gains / losses</th><th>Change in pp</th><th>Interval</th><th>${maze?'Fits 17 / 53':'Draws'} · pp</th></tr></thead><tbody>
 ${pairs.map(c=>`<tr><td>${rbLabel[c.a]}</td><td>${rbLabel[c.b]}</td><td>${num(c.gains)} / ${num(c.losses)}</td><td><b>${signed(c.delta_pp)}</b></td><td>${rbCI(c.ci_adjusted_pp||c.ci95_pp)}${c.status?' *':''}</td><td>${c.by_fit_pp.map(signed).join(' / ')}</td></tr>`).join('')}</tbody></table></div>
 ${key==='induced_unique'?`<details><summary>How much did the advantage change on the same mazes?</summary><p>Subtract each original paired gap from the gap after closing routes. A positive number favors the tested method more after the change. Both readings use the same 1,024 layout pairs.</p>${pairs.map(c=>`<p>${rbLabel[c.a]} vs ${rbLabel[c.b]} · ${signed(c.paired_shift.delta_pp)} pp ${rbCI(c.paired_shift.ci95_pp)}</p>`).join('')}</details>`:''}
 ${key==='official'?`<p>After shuffling rows, ${num(g.changed.serial)} serial decisions and ${num(g.changed.uncertainty)} single-view fork decisions changed correctness relative to the earlier full-split run.</p>`:''}
 ${maze?'':rbContent(g,key)}
 ${(g.warnings||[]).map(w=>`<p class="sub">${esc(w)}</p>`).join('')}`
}

function rbSummary(){
 const ready=rbPrimaries().filter(x=>x.c);
 return ready.length===6?`<p>${ready.filter(x=>x.c.status==='supported').length} of six comparisons meet the rule. A gain establishes better performance under the stated conditions. None of these methods teaches two branches to exchange information.</p>`:`<p>${ready.length} of six comparisons have verified outcomes. Results appear after we check the job receipts and independently rescore the saved answers. This file is a snapshot.</p>`
}
function robustness(id){
 const key=Object.hasOwn(rbTabs,id)?id:'fresh',maze=key==='natural'||key==='induced_unique';
 const g=maze?ROB.maze?.[key]:ROB[key],metric=maze&&location.hash.split('/')[2]!=='exact'?'strict':'exact';
 const jobs=ROB.jobs.filter(j=>j.group===(maze?'maze':key));
 content.innerHTML=intro('Replication checks   /   '+ROB.checked+' UTC','Which gains hold up on new puzzles?','We froze the models, six comparisons and the decision rule before running on new puzzles. The public benchmark stays separate.',`<a class="quiet" href="#scoreboard">Benchmark scores →</a>`)+
 `<div class="scope"><div><strong>What counts as a gain?</strong> On Sudoku we count exact boards. On Maze we count shortest routes that leave the rest of the grid intact. Each change subtracts the named baseline in percentage points (pp). We require the whole adjusted interval and each repeat’s estimate to be above zero. ${rbSummary()}</div></div>
 ${rbForest()}
 <div class="dual rbReading"><div class="callout"><h4>What the Sudoku comparison establishes</h4><p>On new boards, forks in two views improved exact success by 0.244 points over two ordinary views. The chance of generating a correct grid rose by 0.258 points. Almost all the improvement comes from finding a valid candidate.</p></div><div class="callout"><h4>Where the evidence is thinner</h4><p>Random-site forks also helped. Choosing the most uncertain blank adds another 0.087 points, about nine extra solves per 10,000. Dropping the strongest of three draws puts the exploratory 95% lower limit at zero. All results share one TRM checkpoint.</p></div></div>
 <div class="dual rbReading"><div class="callout"><h4>What the Maze reader adds</h4><p>All three selectors used identical grids. The reader found a strict solution in 6,056 of 6,057 decisions where one existed. On 87 of its 88 failures every grid was wrong. Exact agreement with a single reference route improved too, from 92.725% with voting to 93.522%.</p></div>
 <div class="callout"><h4>Where to spend the next experiment</h4><p>Try to generate solutions the current candidates miss. Before attributing the reader’s edge to its design, compare it against a simpler trained scorer using the same labels, layout count and training budget. Replicate Sudoku on independent solver fits.</p><a class="text" href="#plan">Explore future tests →</a></div></div>
 <div class="rbTabs"><a href="#robustness/across">Compare both Sudoku sets ↓</a><a href="#robustness/natural">Inspect Maze results ↓</a><a href="#robustness/jobs">Jobs and evidence ↓</a>${href('experiments/robustness/OUTCOMES.md','Research summary')}</div>
 <details class="primer"><summary>Why use 99.17% intervals, and what do they tell us?</summary><p>We set a 5% error budget across six comparisons. Dividing by six gives an individual two-sided confidence level of 99.1667%. We estimate the bounds by resampling 50,000 times. These bootstrap intervals approximate uncertainty from which puzzles were drawn. An interval entirely below zero reverses the comparison. If it includes zero, we leave the claim open.</p>
 <p>Each draw keeps both methods on the same puzzles and keeps repeat runs together. We sample whole batches of 64 Sudoku puzzles within each clue group and 16 Maze layouts across both fits. This matters when a batch shares a quota for extra steps. Different draws using one set of model weights do not count as additional training runs.</p>
 <p>The analysis applies to these checkpoints and generators. For Sudoku we excluded prior IDs and checked known boards and solutions after renaming digits, including all 422,786 public puzzles. A second implementation recovered the same stress sample in the same order. Geometric equivalents and the checkpoint’s complete training history remain unverified.</p>${href('experiments/robustness/PLAN.md','Frozen protocol')}</details>
 <section class="card pad rbBlock" id="rb-methods"><div class="kicker">Methods and measurements</div>
 <div class="rbTabs">${Object.entries(rbTabs).map(([k,v])=>`<a href="#robustness/${k}" ${key===k?'aria-current="true"':''}>${v}</a>`).join('')}</div>
 ${rbDesign(key)}${maze&&g?`<div class="rbTabs"><a href="#robustness/${key}" ${metric==='strict'?'aria-current="true"':''}>Strict shortest route</a><a href="#robustness/${key}/exact" ${metric==='exact'?'aria-current="true"':''}>Exact reference match</a></div>`:''}
 ${g?rbTable(key,g,metric):`<div class="callout"><b>Awaiting verified measurements</b><p>${jobs.map(j=>j.id+' · '+esc(j.state.toLowerCase())).join(' &nbsp; / &nbsp; ')}</p></div>
 <details><summary>See all planned methods</summary>${Object.entries(maze?rbMazeRules:rbRule).map(([k,v])=>`<p><b>${rbLabel[k]}</b> &nbsp; ${esc(v)}</p>`).join('')}</details>`}</section>
 ${rbAcross()}${rbBands()}
 <section class="card pad rbBlock" id="rb-jobs"><div class="spread"><h2>Isambard evaluation record</h2>${href('experiments/robustness/PLAN.md','Study design')}</div>
 <p>Five main jobs (four hours maximum each) and two follow-ups (two hours maximum each) used one GH200 per job. The follow-ups entered the queue after the three public jobs finished. We used ${val(ROB.jobs.reduce((s,j)=>s+j.elapsed,0)/3600,3)} GPU-hours by this check. Active reservations have at most ${val(ROB.jobs.filter(j=>['PENDING','RUNNING'].includes(j.state)).reduce((s,j)=>s+j.limit*60-j.elapsed,0)/3600,3)} hours left in total. These jobs are separate from the benchmark and earlier training accounts. Recorded ${ROB.checked} UTC. The three public Sudoku partitions contribute one result together.</p>
 <div class="scroll"><table><thead><tr><th>Job</th><th>Evaluation</th><th>Status</th><th>Start</th><th>Elapsed</th></tr></thead><tbody>
 ${ROB.jobs.map(j=>`<tr><td>${j.id}</td><td>${j.group==='maze'?'Maze · both sets':j.group.startsWith('content-')?'Second digit · '+(j.group==='content-fresh'?'new':'public'):rbTabs[j.group]}</td><td>${esc(j.state)}</td><td>${esc(j.start.replace('T',' '))}</td><td>${val(j.elapsed/60,1)} min</td></tr>`).join('')}</tbody></table></div>
 <details><summary>Evidence, code and checksums</summary>${ROB.sources.map(p=>`<p>${href(p,p.split('/').slice(2).join('/'))} <code>${esc(D.hashes[p])}</code></p>`).join('')}</details></section>`;
 for(const row of $$('[data-rb]'))row.onclick=()=>{const btn=row.querySelector('button'),detail=row.nextElementSibling;detail.hidden=!detail.hidden;btn.setAttribute('aria-expanded',String(!detail.hidden))};
 if(g){
  const rows=(maze?g.rows:Object.values(g.groups)).map(r=>({...r,name:rbLabel[r.id]}));
  const spec={id:key,metric,rows,replication:true,primary:[maze?'continued_full':'hybrid']};
  timingChart(spec,$('#rb-time'));
  if(maze)timingChart(spec,$('#rb-work'),false,'total_steps');
  $('#rb-methods').onclick=e=>{
   const name=e.target.closest('[data-rb-inspect]')?.dataset.rbInspect;
   if(!name)return;
   const node=$('[data-rb="'+name+'"]');
   if(node.nextElementSibling.hidden)node.click();
   node.scrollIntoView({block:'center'})
  }
 }
 if(g)$('#rbSave').onclick=()=>csv('replication-'+key,(maze?g.rows:Object.values(g.groups)).map(r=>({sample:key,method:rbLabel[r.id],rule:(maze?rbMazeRules:rbRule)[r.id],n:g.n,exact_pct:r.exact,strict_pct:r.strict,available_pct:r.available_pct,grids:r.mean_candidates??r.candidates,depth:r.depth,steps:r.total_steps,ms:r.ms,batch:maze?16:64,jobs:jobs.map(j=>j.id).join(' ')})));
 if(id)document.getElementById('rb-'+(['bands','jobs','across'].includes(id)?id:'methods')).scrollIntoView()
}

function render(){
 modal.close();chartResize?.disconnect();
 const [route,id,section,ref]=location.hash.slice(1).split('/');
 const routes={main:home,archive,program,cooperative,log,study,reference,plan,jobs,papers,scoreboard,robustness};
 const page=Object.hasOwn(routes,route)?route:'main',tab=['archive','program','cooperative'].includes(page)?'main':page==='study'?'log':page==='robustness'?'scoreboard':page;
 $$('nav a').forEach(n=>{const active=n.hash==='#'+tab;n.classList.toggle('active',active);if(active)n.setAttribute('aria-current','page');else n.removeAttribute('aria-current')});
 window.scrollTo(0,0);routes[page](id);
 if(page==='study'&&S[id]&&section){
  const node=section==='row'?$$('[data-row]').find(n=>n.dataset.row===ref):section==='pair'?$$('[data-contrast]').find(n=>n.dataset.contrast===ref):null;
  if(node){node.querySelector('button').click();node.scrollIntoView({block:'start'})}
  else if(['eval','design','training','curves','comparisons','evidence'].includes(section))document.getElementById(section)?.scrollIntoView()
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
  if(innerWidth<=850)$('#focus').scrollIntoView({block:'start'});else if($('#focus').getBoundingClientRect().top<0)$('#focus').scrollIntoView({block:'start'})
 }
 if(d.home){homeTab=d.home;archive();$('[data-home="'+d.home+'"]').focus({preventScroll:true})}
 if(d.reset==='log'){Object.keys(filter).forEach(k=>filter[k]='');log()}
 if(d.reset==='ref')reference();
 if(button.matches('a[href^="#"]')&&button.hash===location.hash){e.preventDefault();render()}
});
$('#find').onclick=search;
document.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();search()}});
$('#print').onclick=()=>window.print();
$('#alljson').onclick=()=>download('parallel-hypotheses-'+D.stamp.slice(0,10)+'.json',JSON.stringify(D,null,2),'application/json');
$('#stamp').textContent='Maze study · '+a3time().slice(0,16)+' UTC · Static snapshot';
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
 const comparison=`<div class="card pad"><div class="kicker">Maze · EBR · Secondary comparison</div><h3 class="gap">What does the editor add?</h3>
 <p>On 16,384 new mazes, the same fixed EBR makes eight 42-step attempts. In the baseline a trained reader picks one. In the second system, a separate editor adds four revised candidates using each attempt’s own earlier predictions. The same reader can choose any of the twelve.</p>
 <div class="mini"><div><b>${pct(ctrl.strict)}</b><span>Eight originals</span></div><b>→</b><div><b>${pct(r.strict)}</b><span>With revision</span></div></div>
 <p class="sub">${num(pair.wins)} gains, ${num(pair.losses)} losses · ${signed(pair.delta)} pp<br>${ci(pair)}</p>
 <p class="gap">We trained each editor from scratch for 16,000 updates with EBR frozen. The version that saw a second attempt tied the one shown here. The main table asks a different question about doubling editor training from 8,000 to 16,000 updates.</p>
 <a href="#study/budget/pair/${t.comparisons.indexOf(pair)}" class="text">Inspect the matched comparison →</a></div>`;
 return head('Two results to keep in view','These experiments use different mazes. Interpret each result against its own controls.')+
 `<div class="dual"><section class="card pad"><div class="kicker">Maze · EBR · Retrospective comparison</div><h3 class="gap">Where does 98.625% come from?</h3>
 <p>This is our system’s valid shortest-route rate on 8,192 generated mazes. EBR makes eight attempts of 168 steps. The public solver trained for 50,000 updates. We trained two copies for 12,000 more each on new mazes. A separate reader learned for 9,600 updates to choose a grid.</p>
 <div class="gap">${rows.map((key,i)=>{
  const v=named(s,key),description=['Released EBR · final answers','Continued EBR · final answers','Continued · energy on 24 grids','Continued · most frequent grid','Continued · our trained reader'][i];
  return `<a class="stepRow" href="#study/baseline/row/${key}"><span>${description}</span><b>${pct(v.strict)}</b><span class="text">›</span></a>`
 }).join('')}</div>
 <p class="sub">The first two select the final grid with lowest energy, the solver’s own score. The last three choose among the same 24 grids saved at steps 42, 84 and 168. The original full-depth run averaged 171.64 ms per maze. The replay measured ${val(named(s,'continued_full').ms,2)} ms.</p></section>${comparison}</div>`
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


function timingChart(s,mount=$('#timing'),official=false,cost='ms'){
 const rb=!!s.replication,work=cost==='total_steps';
 const ID=rb?'rb-axis-'+cost:official?'time-'+s.id:'timeread';
 const rows=s.rows.filter(r=>Number.isFinite(r.ms)&&Number.isFinite(r[s.metric]));
 if(rows.length<2)return;
 const x=rows.map(r=>r[cost]),y=rows.map(r=>r[s.metric]);
 const x0=Math.min(...x),x1=Math.max(...x),y0=Math.min(...y),y1=Math.max(...y);
 const pos=(v,min,max)=>5+90*(v-min)/(max-min||1);
 const point=(r,i)=>`<button class="point" data-point="${i}" style="left:${pos(x[i],x0,x1)}%;bottom:${pos(y[i],y0,y1)}%" title="${esc(r.name)} · ${work?num(r.total_steps)+' steps':val(r.ms,2)+' ms'} · ${pct(r[s.metric])}" aria-label="${esc(r.name)}">${i+1}</button>`;
 const ref=rows.findIndex(r=>r.id===s.primary[0]);
 mount.innerHTML=`<details class="panel"><summary>Accuracy and ${work?'total work':'runtime'} · ${measures[s.metric]}</summary><div class="pad"><p>Higher points solve more puzzles. Points toward the left ${work?'use fewer solver steps':'are faster'}. Select a method from the chart or its key.</p>
 <div class="trade"><div>
 <div class="sub">${measures[s.metric]} ↑</div>
 <div class="plane">${[0,.25,.5,.75,1].map(f=>`<span class="gridline" style="bottom:${5+90*f}%"><span>${val(y0+(y1-y0)*f,2)}%</span></span>`).join('')}
 ${[0,.5,1].map(f=>`<span class="axislabel" style="left:${5+90*f}%">${val(x0+f*(x1-x0),2)}</span>`).join('')}
 ${rows.map(point).join('')}</div>
 <div class="sub right">${work?'Total steps per puzzle':'Milliseconds per puzzle'} →</div></div>
 <div class="key">${rows.map((r,i)=>`<button data-point="${i}"><b>${i+1}</b> ${esc(r.name)}</button>`).join('')}</div></div>
 <div class="readout" id="${ID}" aria-live="polite"></div><p class="sub gap">Only methods with comparable end-to-end measurements appear here. The axes zoom in on observed values. Some points overlap. Small timing differences may reflect run-to-run variation.</p></div></details>`;
 const pick=i=>{
  const r=rows[i];
  mount.querySelectorAll('[data-point]').forEach(n=>{const on=+n.dataset.point===i;n.classList.toggle('chosen',on);n.setAttribute('aria-pressed',String(on))});
  const link=rb?'#robustness/'+s.id+'/'+s.metric:official?'#scoreboard/'+r.id+'/'+s.metric+'/'+ledgers[s.id].reference:'#study/'+s.id+'/row/'+r.id;
  document.getElementById(ID).innerHTML=`<b>${esc(r.name)}</b> <span>${pct(r[s.metric])} · ${val(r.ms,3)} ms per puzzle${rb?' · '+num(r.total_steps)+' steps':''}</span>${rb?'<button class="text" data-rb-inspect="'+r.id+'">Inspect method ↑</button>':'<a class="text" href="'+link+'">Inspect method ↑</a>'}`
 };
 mount.querySelectorAll('[data-point]').forEach(n=>n.onclick=()=>pick(+n.dataset.point));pick(Math.max(ref,0))
}
render();
