function fitImageOverlays(){
 for(const [imgSel,svgSel] of [['#sample-image','#image-overlay'],['#image-dialog img','#large-overlay']]){
  const img=$(imgSel),svg=$(svgSel),w=img.clientWidth,h=img.clientHeight,nw=img.naturalWidth,nh=img.naturalHeight;if(!w||!h||!nw||!nh)continue;
  const scale=Math.min(w/nw,h/nh),iw=nw*scale,ih=nh*scale;
  Object.assign(svg.style,{left:((w-iw)/2)+'px',top:((h-ih)/2)+'px',width:iw+'px',height:ih+'px'});
 }
}
const fetchJSON=p=>fetch(p,{cache:'no-store'}).then(r=>{if(!r.ok)throw Error(p+' '+r.status);return r.json();});
const steps=['01_md','02_json','03_image','04_attribution'];
const modelLabel=m=>m==='t2md27b-sft-nofix'?'SFT':m==='gemini38-flash-low'?'Gemini':m;
function guidesFromTeacher(){
 return result.attribution.events.map(e=>{
  const owner=e.owner,color=owner==='planner'?'#3576a3':owner==='renderer'?'#397f70':owner==='text2md'?'#6652b5':'#a17530',bg=owner==='planner'?'#f0f6fb':owner==='renderer'?'#f0f7f4':owner==='text2md'?'#f5f2fc':'#fcf8ef';
  const allEvidence=[...e.evidence,...e.source_issue_ids.flatMap(id=>all[id]?.evidence||[])];
  return {id:e.id,title:e.title_zh,subtitle:e.validity==='confirmed'?(names[owner]||owner)+' 责任':e.validity==='rejected'?'已排除':'待确认',heading:e.title_zh,description:e.attribution_reason_zh,color,bg,
   conclusion:chargeText(e)+'。'+e.shows_reason_zh,
   trace:['Query','MD','JSON','Image'].map(source=>{
    const k={Query:'query',MD:'markdown',JSON:'json',Image:'image'}[source],stage={MD:'text2md',JSON:'planner',Image:'renderer'}[source],ev=allEvidence.find(v=>v.source===k),state=stage?e.stage_states[stage]:null;
    return {source,state:stage?(names[state]||state):'用户要求',root:stage===owner&&e.validity==='confirmed',title:stage?(names[state]||state):'原始请求证据',quote:ev?.quote||'',mark:ev?.quote||'',note:ev?.observation_zh||'本事件未提供这一环节的直接引用；请结合完整证据判断。',pointer:ev?.pointer||''};
   })};
 });
}
function updatePicker(){
 const completed=datasetIndex.completed_samples||0;$('#dataset-progress').textContent=completed+' / 542';
 $('#pair-select').innerHTML=metadata.map((p,i)=>{const n=['a','b'].filter(s=>datasetIndex.samples?.[p.candidates[s].sample_id]?.complete).length;return `<option value="${p.pair_id}" ${p.pair_id===currentPair?.pair_id?'selected':''}>${String(i+1).padStart(3,'0')} · ${p.query_id} · ${n}/2</option>`;}).join('');
 if(currentPair){document.querySelectorAll('[data-slot]').forEach(b=>{const c=currentPair.candidates[b.dataset.slot];b.textContent=b.dataset.slot.toUpperCase()+' · '+modelLabel(c.model);b.setAttribute('aria-pressed',String(c.sample_id===currentSid));});}
}
function renderPending(tab='union'){
 if(!tabs.includes(tab))tab='union';active={tab,id:''};
 document.querySelectorAll('[data-tab]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.tab===tab)));
 const status=datasetIndex.samples?.[currentSid]||{};
 toolbar('评测进行中','四步全部完成后展示该轨迹的完整结果。','');
 $('#review-body').innerHTML='<p class="sample-status-note">输入已核验。结果将自动更新，不需要重新提交。</p>'+steps.map((s,i)=>`<div class="pending-step ${status.steps?.includes(s)?'done':''}">${status.steps?.includes(s)?'✓':'○'} <span>${i+1}. ${['Text2MD','Planner','Render','Union'][i]}</span></div>`).join('')+(status.error?'<p class="sample-status-note">本轨迹有调用或校验待处理，尚未显示不完整结论。</p>':'');
 $('#footer-context').textContent='只显示通过结构校验的完整结果。';$('#footer-count').textContent=(status.steps?.length||0)+' / 4 步完成';
}
async function loadSample(sid){
 const generation=++loadGeneration;currentSid=sid;currentPair=sampleMap[sid].pair;currentCandidate=sampleMap[sid].candidate;currentInput=null;result=null;guides=[];all={};links={};lastIds={};receipts={};
 $('#review-body').innerHTML='<p class="loading">正在读取轨迹…</p>';updatePicker();
 const data=await fetchJSON('inputs/'+sid+'.json');
 const status=datasetIndex.samples?.[sid];const res=status?.complete?await fetchJSON('results/'+sid+'.json'):null;
 if(generation!==loadGeneration)return;
 currentInput=data;raw={query:data.query,markdown:data.markdown,json:JSON.stringify(data.json,null,2)};queryZh=currentPair.query_zh||data.query;queryLanguage('zh');
 $('#sample-image').src=currentCandidate.preview_url;$('#sample-image').alt=currentPair.query_id+' · '+data.slot.toUpperCase()+' 终图';$('#image-dialog img').src=currentCandidate.preview_url;$('#sample-image').onload=fitImageOverlays;$('#image-dialog img').onload=fitImageOverlays;requestAnimationFrame(fitImageOverlays);
 $('#canvas-info').textContent=data.canvas.width+' × '+data.canvas.height;$('#large-image-size').textContent='原始尺寸 '+data.canvas.width+' × '+data.canvas.height;$('#original-image-link').href=currentCandidate.original_url;
 $('#sample-status').textContent=currentPair.query_id+' · '+data.slot.toUpperCase()+' · GPT‑6.1‑Sol high · '+(status?.steps?.length||0)+'/4';
 for(const tab of ['text2md','planner','render'])$('#count-'+tab).textContent='等待结果';
 region=null;drawRegion();
 if(res){result=res;receipts=res.receipts||{};for(const c of Object.values(cfg))for(const i of result.independent_outputs[c.step].issues)all[i.id]=i;for(const e of result.attribution.events){all[e.id]=e;for(const id of e.source_issue_ids)(links[id]??=[]).push(e);}guides=guidesFromTeacher();for(const [tab,c] of Object.entries(cfg))$('#count-'+tab).textContent=result.independent_outputs[c.step].issues.length+' issues';}
}
async function renderRoute(){
 const bits=location.hash.slice(1).split('/');const sid=sampleMap[bits[0]]?bits[0]:Object.keys(datasetIndex.samples).find(k=>datasetIndex.samples[k].complete)||metadata[0].candidates.a.sample_id;
 try{if(sid!==currentSid||!currentInput)await loadSample(sid);if(sid!==currentSid)return;if(result)renderCurrent();else{const tab=tabs.includes(bits[1])?bits[1]:'union';history.replaceState(null,'',route(tab));renderPending(tab);}}
 catch(e){$('#review-body').innerHTML=`<p class="error">读取失败：${esc(e.message)}</p>`;console.error(e);}
}
function selectSample(sid){const tab=active.tab||'union';location.hash='#'+sid+'/'+tab;}
function overview(){
 const score=(sid,k)=>{const a=datasetIndex.samples?.[sid];return a?.complete?Number(a[k]).toFixed(k==='global'?2:0)+(k==='global'&&a.image_requires_review?' <span class="overview-review" title="Union 对终图分项提出复核意见；打开 Global score 查看。">复核</span>':''):'—';};
 dialog('271 对原始轨迹','542 个独立四步评测',`<div class="overview-summary"><span>${datasetIndex.completed_samples||0} / 542 条完成</span><span>${datasetIndex.completed_pairs||0} / 271 对完成</span></div><p>每一侧单独评测。G 为终图整体分；MD 为归因后的 Text2MD 责任分。</p><div class="overview-scroll"><table class="overview-table"><thead><tr><th>Query</th><th>A</th><th>G / MD</th><th>B</th><th>G / MD</th></tr></thead><tbody>${metadata.map(p=>`<tr><td>${esc(p.query_id)}</td>${['a','b'].map(s=>`<td><a data-select="${p.candidates[s].sample_id}" href="#${p.candidates[s].sample_id}/global">${s.toUpperCase()} · ${modelLabel(p.candidates[s].model)}</a></td><td>${score(p.candidates[s].sample_id,'global')} / ${score(p.candidates[s].sample_id,'text2md')}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p><a href="completed-results.zip" download>下载已完成结果</a> · <a href="index.json" download>下载分数汇总</a>${result?` · <a href="results/${currentSid}.json" download>下载当前完整结果</a>`:''}</p>`);
}
async function init(){
 [metadata,datasetIndex,prompts,manifest]=await Promise.all(['metadata.json','index.json','prompts.json','manifest.json'].map(fetchJSON));
 for(const p of metadata)for(const c of Object.values(p.candidates))sampleMap[c.sample_id]={pair:p,candidate:c};
 window.addEventListener('hashchange',renderRoute);window.addEventListener('resize',fitImageOverlays);await renderRoute();
 document.querySelectorAll('[data-tab]').forEach((b,i)=>{b.onclick=()=>navigate(b.dataset.tab,lastIds[b.dataset.tab]||'');b.onkeydown=e=>{let n;if(e.key==='ArrowRight')n=(i+1)%tabs.length;else if(e.key==='ArrowLeft')n=(i-1+tabs.length)%tabs.length;else return;e.preventDefault();$('#tab-'+tabs[n]).focus();navigate(tabs[n],lastIds[tabs[n]]||'');};});
 document.body.addEventListener('click',e=>{const b=e.target.closest('[data-source],[data-evidence],[data-locate],[data-copy],[data-lang],[data-select]');if(!b)return;if(b.dataset.select){$('#detail-dialog').close();return;}if(b.dataset.source)sourceDialog(b.dataset.source);if(b.dataset.lang)queryLanguage(b.dataset.lang);if(b.dataset.copy)copyLink(b.dataset.copy);if(b.dataset.locate){boxesVisible=true;setRegion(b.dataset.locate);showToast('已在左侧图片定位 '+b.dataset.locate);}if(b.dataset.evidence){const [id,index]=b.dataset.evidence.split(':'),v=all[id].evidence[Number(index)];if(v.source==='image'){boxesVisible=true;setRegion(id);$('#image-dialog').showModal();requestAnimationFrame(fitImageOverlays);}else sourceDialog(v.source,v);}});
 $('#pair-select').onchange=e=>selectSample(metadata.find(p=>p.pair_id===e.target.value).candidates[currentInput?.slot||'a'].sample_id);
 for(const [id,delta] of [['previous-pair',-1],['next-pair',1]])$('#'+id).onclick=()=>{const i=metadata.findIndex(p=>p.pair_id===currentPair.pair_id);selectSample(metadata[(i+delta+metadata.length)%metadata.length].candidates[currentInput?.slot||'a'].sample_id);};
 document.querySelectorAll('[data-slot]').forEach(b=>b.onclick=()=>selectSample(currentPair.candidates[b.dataset.slot].sample_id));
 $('#open-method').onclick=()=>location.assign('../method/');$('#open-overview').onclick=overview;$('#open-accuracy').onclick=accuracyDialog;
 $('#open-seeds').onclick=()=>dialog('输入来源',currentSid,`<pre>${esc(JSON.stringify({pair_id:currentPair.pair_id,slot:currentInput.slot,model:currentCandidate.model,canvas:currentInput.canvas,image_sha256:currentInput.image_sha256,source:'原始271对 benchmark 轨迹，含52对一致人评及219对其他样本。'},null,2))}</pre><p>模型名称仅用于页面展示，不在 teacher 输入中。</p>`);
 $('#toggle-box').onclick=()=>{boxesVisible=!boxesVisible;drawRegion();};$('#enlarge-image').onclick=()=>{$('#image-dialog').showModal();requestAnimationFrame(fitImageOverlays);};$('#close-image').onclick=()=>$('#image-dialog').close();$('#close-dialog').onclick=()=>$('#detail-dialog').close();
 for(const d of [$('#detail-dialog'),$('#image-dialog')])d.addEventListener('click',e=>{if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();}});
 setInterval(async()=>{try{const next=await fetchJSON('index.json'),newCurrent=!datasetIndex.samples?.[currentSid]?.complete&&next.samples?.[currentSid]?.complete;datasetIndex=next;updatePicker();if(newCurrent){const sid=currentSid;await loadSample(sid);if(sid===currentSid&&result)renderCurrent();}else if(!result&&currentInput){renderPending(active.tab);$('#sample-status').textContent=currentPair.query_id+' · '+currentInput.slot.toUpperCase()+' · GPT‑6.1‑Sol high · '+(datasetIndex.samples?.[currentSid]?.steps?.length||0)+'/4';}}catch(e){console.warn('Progress refresh unavailable');}},20000);
}
init().catch(e=>{$('#review-body').innerHTML=`<p class="error">数据读取失败：${esc(e.message)}</p>`;console.error(e);});

async function accuracyDialog(){
 const m=await fetchJSON('metrics.json'),fmt=x=>x==null?'—':(100*x).toFixed(2)+'%';
 const rows=Object.entries(m.references).flatMap(([key,ref])=>['all','dev','test'].map(split=>{const s=ref.splits[split];return `<tr><td>${esc(ref.label)}</td><td>${{all:'全量',dev:'Dev',test:'Test'}[split]}</td><td>${s.completed_pairs} / ${s.expected_pairs}</td>${['global','alignment','aes'].map(k=>`<td title="${s.metrics[k].correct} 正确 / ${s.metrics[k].wrong} 相反 / ${s.metrics[k].tie} 打平">${fmt(s.metrics[k].strict_accuracy)}</td>`).join('')}</tr>`;})).join('');
 const ties=m.human_tie_gaps.both_tie,t=ties.metrics.global;
 dialog('与人评的一致率','分开统计各个人评来源',`<p>ACC = 与人评方向一致的对数 ÷ 已完成且人评分出胜负的对数。模型打平不算正确；人评打平不加入方向准确率。人评标签没有输入给 teacher。</p><div class="overview-scroll"><table class="overview-table"><thead><tr><th>人评来源</th><th>划分</th><th>已完成 / 可比较</th><th>Global</th><th>Alignment</th><th>AES</th></tr></thead><tbody>${rows}</tbody></table></div><p>Enzo、Kyle 都打平：${t.n} / ${ties.expected_pairs} 对已完成。整体分绝对分差中位数 ${t.median_abs_gap==null?'—':t.median_abs_gap.toFixed(2)}；分差 ≤3 分有 ${t.within_3} 对，≤5 分有 ${t.within_5} 对。</p><p>两人复评采用 2026-12-03 的固定快照；其中 52 对一致胜负、11 对相反、107 对一方打平、101 对双方打平。原始多人投票是另一套标签。此数据集经过前期选择与分析，不能视为新采集的独立测试集。</p><p><a href="metrics.json" download>下载逐对比较和统计口径</a></p>`);
}
