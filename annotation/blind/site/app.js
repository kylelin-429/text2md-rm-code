'use strict';
const API='/api/md-rm-blind-1202';
const preview=new URLSearchParams(location.search).get('preview')==='1';
const KEY='md-rm-blind-271-v1'+(preview?'-preview':'');
const $=s=>document.querySelector(s);
let identity=null,state=null,current=null,position=0,busy=false,generation=0,loaded={left:false,right:false},pending=null,openedAt=0;
let language='original';
const labels={left:'左图更好',right:'右图更好',tie:'差不多',skip:'跳过'};
function error(message){$('#error').textContent=message;$('#error').hidden=!message}
function store(k,v){localStorage.setItem(KEY+k,JSON.stringify(v))}
function read(k){try{return JSON.parse(localStorage.getItem(KEY+k)||'null')}catch{return null}}
async function api(path,body){
 const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),30000);
 try{
  const headers={};if(identity)headers.Authorization='Bearer '+identity.token;
  if(body!==undefined)headers['Content-Type']='application/json';
  const r=await fetch(API+path,{method:body===undefined?'GET':'POST',headers,body:body===undefined?undefined:JSON.stringify(body),signal:controller.signal,cache:'no-store'});
  const data=await r.json();if(!r.ok){const e=new Error(data.error||'请求失败');e.status=r.status;throw e}return data;
 }catch(e){if(e.name==='AbortError')throw new Error('请求超时，请重试。若正在保存，会复用同一次请求，不会重复计票。');throw e}finally{clearTimeout(timer)}
}
function controls(){
 const locked=busy||!!pending;
 document.querySelectorAll('[data-choice]').forEach(b=>{b.disabled=locked||!current||(b.dataset.choice!=='skip'&&(!loaded.left||!loaded.right))});
 ['note','confidence','familiar','previous','next-unrated','open-grid'].forEach(id=>$('#'+id).disabled=locked);
 $('#previous').disabled=locked||position===0;
 $('#retry-save').hidden=!pending||busy;
 $('#start').disabled=busy;
}
function updateProgress(){
 const answers=Object.values(state.answers),saved=answers.length,rated=answers.filter(a=>a.choice!=='skip').length,skipped=saved-rated;
 $('#position').textContent=`第 ${position+1} / ${state.order.length} 题`;
 $('#progress-text').textContent=`完成 ${saved} / ${state.order.length}`;
 $('#counts').textContent=`已评 ${rated} · 跳过 ${skipped}`;
 $('#progress-fill').style.width=100*saved/state.order.length+'%';
 return {saved,rated,skipped};
}
function nextMissing(start=position){
 for(let n=1;n<=state.order.length;n++){const i=(start+n)%state.order.length;if(!state.answers[state.order[i]])return i}return -1;
}
function activate(){
 $('#welcome').hidden=true;$('#identity').hidden=false;$('#reviewer-name').textContent=state.nickname;
 $('#preview-banner').hidden=!state.is_test;
}
function completed(){
 const c=updateProgress();$('#review').hidden=true;$('#vote-bar').hidden=true;$('#complete').hidden=false;
 $('#complete-counts').textContent=`共 ${state.order.length} 题：已评 ${c.rated}，跳过 ${c.skipped}。`;
 $('#review-skipped').disabled=c.skipped===0;window.scrollTo({top:0,behavior:'instant'});
}
function renderQuery(){
 if(!current)return;
 const hasChinese=!!current.query_zh,mode=hasChinese?language:'original';
 $('#query').textContent=mode==='original'?current.query:current.query_zh;
 $('#query-original').textContent=current.query;$('#query-original').hidden=mode!=='both';
 $('#translation-note').hidden=mode==='original';
 document.querySelectorAll('[data-lang]').forEach(b=>{b.setAttribute('aria-pressed',String(b.dataset.lang===mode));b.disabled=b.dataset.lang!=='original'&&!hasChinese});
}
async function loadCase(index){
 if(pending||busy)return;
 const gen=++generation;position=index;current=null;loaded={left:false,right:false};busy=true;controls();error('');
 $('#review').hidden=false;$('#vote-bar').hidden=false;$('#complete').hidden=true;$('#query').textContent='正在加载请求与原图…';
 $('#saved-notice').hidden=true;$('#note').value='';$('#confidence').value='unset';$('#familiar').checked=false;
 $('#save-status').textContent='正在加载题目。';$('#fold-query').textContent='收起请求';$('#query-body').classList.remove('folded');$('#query-original').hidden=true;$('#translation-note').hidden=true;
 for(const side of ['left','right']){$('#'+side+'-image').classList.add('loading');$('#'+side+'-status').textContent='原图加载中';$('#'+side+'-retry').hidden=true;}
 updateProgress();store('-position',position);window.scrollTo({top:0,behavior:'instant'});
 try{
  const c=await api('/case/'+state.order[index]);if(gen!==generation)return;current=c;
  if(c.answer)state.answers[c.id]=c.answer;
  renderQuery();
  const answer=c.answer;
  $('#note').value=answer?.note||'';$('#confidence').value=answer?.confidence||'unset';$('#familiar').checked=!!answer?.familiar;
  if(answer){$('#saved-notice').hidden=false;$('#saved-notice').textContent=`你之前选择了“${labels[answer.choice]}”。再次选择会保存新版本，不会多计一票。`}
  document.querySelectorAll('[data-choice]').forEach(b=>b.classList.toggle('selected',answer?.choice===b.dataset.choice));
  for(const side of ['left','right']){
   const img=$('#'+side+'-image');img.onload=()=>{if(gen!==generation)return;loaded[side]=true;img.classList.remove('loading');$('#'+side+'-status').textContent='原图已加载';$('#'+side+'-retry').hidden=true;controls()};
   img.onerror=()=>{if(gen!==generation)return;loaded[side]=false;img.classList.remove('loading');$('#'+side+'-status').textContent='加载失败';$('#'+side+'-retry').hidden=false;controls()};
   img.src=c[side].url;
  }
  openedAt=performance.now();$('#save-status').textContent='选择后保存，并前往下一道未评题。';updateProgress();
 }catch(e){error(e.message||'题目加载失败，请刷新页面重试。')}finally{if(gen===generation){busy=false;controls()}}
}
async function submit(choice){
 if(busy||pending||!current)return;
 if(choice!=='skip'&&(!loaded.left||!loaded.right))return;
 pending={case_id:current.id,choice,query_language:language,confidence:$('#confidence').value,familiar:$('#familiar').checked,note:$('#note').value,
  expected_revision:current.answer?.revision||0,request_id:crypto.randomUUID(),viewed_ms:Math.min(3600000,Math.round(performance.now()-openedAt))};
 try{store('-pending',pending)}catch{pending=null;error('浏览器无法保存重试记录。本次尚未提交，请允许站点存储后重试。');return}
 await flushPending(true);
}
async function flushPending(advance){
 if(!pending||busy)return;busy=true;controls();error('');$('#save-status').textContent='正在保存，请稍候…';
 const sent=pending;
 try{
  const result=await api('/vote',sent);state.answers[sent.case_id]=result.answer;
  pending=null;localStorage.removeItem(KEY+'-pending');busy=false;
  $('#save-status').textContent='已保存。';updateProgress();controls();
  if(advance){const next=nextMissing(state.order.indexOf(sent.case_id));if(next<0)completed();else await loadCase(next)}
 }catch(e){
  busy=false;
  if(e.status===409){pending=null;localStorage.removeItem(KEY+'-pending');try{state=await api('/state');await loadCase(position)}catch{} }
  error(e.message||'暂时无法确认保存结果。请点击“重试保存”，不要关闭页面。');$('#save-status').textContent=pending?'保存尚未确认；重试不会重复计票。':'此题已在别处更新，请确认后重新选择。';controls();
 }
}
function showGrid(){
 const grid=$('#question-grid');grid.replaceChildren();
 state.order.forEach((id,i)=>{const a=state.answers[id],b=document.createElement('button');b.textContent=i+1;b.className=(a?(a.choice==='skip'?'skipped':'rated'):'')+(i===position?' current':'');b.title=`第 ${i+1} 题 · ${a?labels[a.choice]:'未评'}`;b.addEventListener('click',()=>{$('#grid-dialog').close();loadCase(i)});grid.append(b)});
 $('#grid-dialog').showModal();
}
function zoom(){
 if(!current)return;
 $('#zoom-left').src=current.left.url;$('#zoom-right').src=current.right.url;$('#zoom-range').value='100';setZoom();$('#zoom-dialog').showModal();
}
function setZoom(){const value=$('#zoom-range').value;$('#zoom-value').textContent=value+'%';$('#zoom-pair').style.setProperty('--zoom',value+'%')}
function exportMine(){
 if(!state)return;
 const output={campaign:state.version,reviewer:state.reviewer,nickname:state.nickname,is_test:state.is_test,exported_at:new Date().toISOString(),answers:state.order.filter(id=>state.answers[id]).map(id=>({position:state.order.indexOf(id)+1,...state.answers[id]}))};
 const url=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='blind-review-my-votes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('#start-form').addEventListener('submit',async e=>{
 e.preventDefault();if(busy)return;busy=true;controls();error('');
 try{localStorage.setItem(KEY+'-probe','1');localStorage.removeItem(KEY+'-probe');const result=await api('/session',{nickname:$('#nickname').value.trim(),preview});identity={token:result.token};store('-identity',identity);state=result.state;activate();busy=false;await loadCase(0)}
 catch(e){busy=false;controls();error(e.message||'无法开始，请检查连接与浏览器站点存储。')}
});
document.querySelectorAll('[data-choice]').forEach(b=>b.addEventListener('click',()=>submit(b.dataset.choice)));
$('#retry-save').addEventListener('click',()=>flushPending(true));
$('#previous').addEventListener('click',()=>loadCase(Math.max(0,position-1)));
$('#next-unrated').addEventListener('click',()=>{const i=nextMissing();if(i<0)completed();else loadCase(i)});
$('#open-grid').addEventListener('click',showGrid);
$('#review-all').addEventListener('click',()=>loadCase(0));
$('#review-skipped').addEventListener('click',()=>{const i=state.order.findIndex(id=>state.answers[id]?.choice==='skip');if(i>=0)loadCase(i)});
$('#export').addEventListener('click',exportMine);
$('#fold-query').addEventListener('click',()=>{const fold=$('#query-body').classList.toggle('folded');$('#fold-query').textContent=fold?'展开完整请求':'收起请求'});
document.querySelectorAll('[data-lang]').forEach(b=>b.addEventListener('click',()=>{language=b.dataset.lang;store('-language',language);renderQuery()}));
['zoom-both','left-open','right-open'].forEach(id=>$('#'+id).addEventListener('click',zoom));
$('#zoom-range').addEventListener('input',setZoom);
for(const side of ['left','right'])$('#'+side+'-retry').addEventListener('click',()=>{if(current){$('#'+side+'-status').textContent='重新加载中';$('#'+side+'-image').src=current[side].url+'?retry='+Date.now()}});
document.querySelectorAll('.close-dialog').forEach(b=>b.addEventListener('click',()=>b.closest('dialog').close()));
document.addEventListener('keydown',e=>{if(e.repeat||e.ctrlKey||e.metaKey||e.altKey||document.querySelector('dialog[open]')||['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||$('#review').hidden)return;const c={'1':'left','2':'tie','3':'right','4':'skip'}[e.key];if(c){e.preventDefault();submit(c)}});
window.addEventListener('beforeunload',e=>{if(pending){e.preventDefault();e.returnValue=''}});
async function init(){
 $('#preview-banner').hidden=!preview;
 try{
  language=read('-language')||'original';
  const health=await api('/health');$('#total-intro').textContent=health.cases;
  identity=read('-identity');if(!identity?.token)return;
  state=await api('/state');activate();position=Math.max(0,Math.min(state.order.length-1,read('-position')||0));pending=read('-pending');
  if(pending){$('#review').hidden=false;$('#vote-bar').hidden=false;updateProgress();await flushPending(true);return}
  if(Object.keys(state.answers).length===state.order.length)completed();else await loadCase(position);
 }catch(e){if(e.status===401){identity=null;$('#welcome').hidden=false}error(e.message||'服务暂时不可用，请稍后刷新。')}
}
init();
