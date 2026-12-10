"""Two isolated calls per trajectory. No JSON, labels or baseline judgments in requests."""
from pathlib import Path
from collections import Counter
import argparse,base64,concurrent.futures,fcntl,hashlib,json,math,os,threading,time
import google.auth,google.auth.transport.requests,requests
R=Path(__file__).resolve().parent
STEPS=['01_image','02_md'];ANCHORS={'minor':3,'moderate':8,'major':12,'critical':20}
read=lambda p:json.loads(Path(p).read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp-'+str(threading.get_ident()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def schema_check(x,s):
 if 'anyOf' in s:
  for option in s['anyOf']:
   try:schema_check(x,option);return
   except AssertionError:pass
  raise AssertionError('schema union')
 typ=s['type'];checks={'object':lambda:isinstance(x,dict),'array':lambda:isinstance(x,list),'string':lambda:isinstance(x,str),'integer':lambda:isinstance(x,int) and not isinstance(x,bool),'number':lambda:isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x),'null':lambda:x is None}
 assert checks[typ](),('schema type',typ)
 if 'enum' in s:assert x in s['enum']
 if typ=='object':
  assert set(x)==set(s['required']),('object keys',set(x)^set(s['required']))
  for k,v in x.items():schema_check(v,s['properties'][k])
 elif typ=='array':
  assert s.get('minItems',0)<=len(x)<=s.get('maxItems',10000)
  for v in x:schema_check(v,s['items'])
 elif typ in ['number','integer']:assert s.get('minimum',-float('inf'))<=x<=s.get('maximum',float('inf'))
def cost(usage,rates):
 u=usage or {};p=u.get('promptTokenCount',0);c=u.get('cachedContentTokenCount',0);out=u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0)
 return ((p-c)*rates['input']+c*rates['cached_input']+out*rates['output_including_thinking'])/1e6
def quote_in(quote,source):
 # Formatting-only normalization. Words, punctuation and order remain exact.
 return bool(quote) and ' '.join(quote.split()) in ' '.join(source.split())
def score(image,md,warnings):
 aes=sum(v for v in image['visual'].values() if v is not None)/sum(v is not None for v in image['visual'].values())
 bad={w['id'] for w in warnings if w.get('charge_blocking')};charged=[m for m in md['md_issues'] if m['certainty']=='confirmed' and m['id'] not in bad]
 return {'alignment':image['alignment'],'aes':aes,'global':(image['alignment']+aes)/2,'md':max(0,100-sum(ANCHORS[m['severity']] for m in charged)),'charged_md_ids':[m['id'] for m in charged],'unresolved_md_ids':[m['id'] for m in md['md_issues'] if m['certainty']!='confirmed' or m['id'] in bad],'policy':'MD direct errors count even without linked image issues; no claim of repair from absence'}
class Runner:
 def __init__(self):
  self.config=read(R/'config.json');self.rows=read(R/'inputs.json');self.by_id={x['sample_id']:x for x in self.rows};self.images=read(R/'image-index.json')
  self.prompts={s:(R/'prompts'/f'{s}_system.txt').read_text() for s in STEPS};self.schemas={s:read(R/'prompts'/f'{s}_schema.json') for s in STEPS};self.stop=threading.Event();self.auth_lock=threading.Lock();self.local=threading.local()
 def verify(self):
  assert len(self.rows)==self.config['expected_samples'];assert sha((R/'inputs.json').read_bytes())==self.config['source_inputs_sha256']
  for name,digest in self.config['prompts_sha256'].items():assert sha((R/'prompts'/name).read_bytes())==digest
  for x in self.rows:
   assert 'json' not in x and x['query'] and x['markdown'];assert sha(Path(self.images[x['image_sha256']]).read_bytes())==x['image_sha256']
  save(R/'input-audit.json',{'samples':len(self.rows),'original_images_verified':True,'no_json':True,'no_labels':True,'at':time.time()})
 def credentials(self):
  os.environ.update(GOOGLE_CLOUD_PROJECT=self.config['project'],GOOGLE_CLOUD_LOCATION='global',GOOGLE_GENAI_USE_VERTEXAI='True')
  self.creds,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform']);self.token()
 def token(self):
  with self.auth_lock:
   if not self.creds.valid:self.creds.refresh(google.auth.transport.requests.Request())
   return self.creds.token
 def valid(self,sid,step):
  p=R/'runs'/sid/step/'valid.json';return read(p) if p.exists() else None
 def payload(self,x,step):
  data={'query':x['query']}
  if step=='02_md':
   data.update(markdown_lines=[{'line':i+1,'text':t} for i,t in enumerate(x['markdown'].splitlines())],image_issues=self.valid(x['sample_id'],'01_image')['output']['issues'])
  parts=[{'text':json.dumps(data,ensure_ascii=False,separators=(',',':'))}]
  if step=='01_image':parts.append({'inlineData':{'mimeType':'image/png','data':base64.b64encode(Path(self.images[x['image_sha256']]).read_bytes()).decode()}})
  generation={'thinkingConfig':{'thinkingLevel':self.config['thinking_level']},'maxOutputTokens':self.config['max_output_tokens'],'responseMimeType':'application/json','responseJsonSchema':self.schemas[step]}
  if step=='01_image':generation['mediaResolution']=self.config['media_resolution']
  return {'systemInstruction':{'parts':[{'text':self.prompts[step]}]},'contents':[{'role':'user','parts':parts}],'generationConfig':generation}
 def validate(self,x,step,out):
  schema_check(out,self.schemas[step]);warn=[]
  if step=='01_image':
   ids=[i['id'] for i in out['issues']];assert len(ids)==len(set(ids)) and all(i.startswith('I') for i in ids)
   assert any(v is not None for v in out['visual'].values())
   for i in out['issues']:
    if i['bbox']:assert i['bbox'][0]<i['bbox'][2] and i['bbox'][1]<i['bbox'][3]
    if i['query_quote'] and not quote_in(i['query_quote'],x['query']):warn.append({'id':i['id'],'reason':'Query 引用未通过原文核验（仅忽略空白差异）','charge_blocking':False})
  else:
   mis={m['id']:m for m in out['md_issues']};assert len(mis)==len(out['md_issues']) and all(i.startswith('M') for i in mis)
   image=self.valid(x['sample_id'],'01_image')['output'];required={i['id'] for i in image['issues']}
   assert len(out['image_decisions'])==len(required) and {d['issue_id'] for d in out['image_decisions']}==required
   for d in out['image_decisions']:
    assert set(d['md_issue_ids'])<=set(mis)
    if d['status']=='md_responsible':assert d['md_issue_ids'] and all(mis[i]['certainty']=='confirmed' for i in d['md_issue_ids'])
   lines=x['markdown'].splitlines()
   for m in out['md_issues']+out['image_decisions']:
    mid=m.get('id',m.get('issue_id'));blocking=mid.startswith('M')
    if m.get('query_quote') and not quote_in(m['query_quote'],x['query']):warn.append({'id':mid,'reason':'Query 引用未通过原文核验（仅忽略空白差异）','charge_blocking':blocking})
    if m.get('kind')=='omission' and not m['query_quote']:warn.append({'id':mid,'reason':'遗漏缺少 Query 要求引用','charge_blocking':True})
    if m.get('kind') in ['conflict','unreasonable_instruction'] and not m['md_evidence']:warn.append({'id':mid,'reason':'MD 问题缺少正向文本证据','charge_blocking':True})
    for e in m['md_evidence']:
     valid=1<=e['start']<=e['end']<=len(lines) and bool(e['quote']) and e['quote'] in '\n'.join(lines[e['start']-1:e['end']])
     if not valid:warn.append({'id':mid,'reason':'MD 引用或行号未通过逐字核验','charge_blocking':blocking,'evidence':e})
  return warn
 def call(self,x,step):
  sid=x['sample_id'];d=R/'runs'/sid/step;payload=self.payload(x,step);wire=json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode();digest=sha(wire)
  cached=self.valid(sid,step)
  if cached:assert cached['request_sha256']==digest;return True
  url=f"https://aiplatform.googleapis.com/v1/projects/{self.config['project']}/locations/global/publishers/google/models/{self.config['model']}:generateContent"
  for attempt in range(1,self.config['max_attempts_per_step']+1):
   if self.stop.is_set():return False
   a=d/f'attempt-{attempt:02d}';a.mkdir(parents=True,exist_ok=True)
   if (a/'invalid.json').exists() or (a/'transport-error.json').exists():continue
   response=None
   if (a/'response.json').exists():response=read(a/'response.json');assert read(a/'intent.json')['request_sha256']==digest
   elif (a/'intent.json').exists() and not list(a.glob('http-error-*.json')):
    save(d/'error.json',{'kind':'uncertain_request','at':time.time()});return False
   else:
    for retry in range(4):
     started=time.time();save(a/'intent.json',{'sample_id':sid,'step':step,'request_sha256':digest,'prompt_sha256':sha(self.prompts[step].encode()),'started_at':started,'attempt':attempt,'retry':retry,'model':self.config['model'],'thinking_level':self.config['thinking_level'],'max_output_tokens':self.config['max_output_tokens'],'inputs':['query','image'] if step=='01_image' else ['query','markdown_lines','image_issues'],'image_sha256':x['image_sha256'] if step=='01_image' else None,'json_supplied':False,'labels_supplied':False,'baseline_judgments_supplied':False})
     try:
      if not hasattr(self.local,'session'):self.local.session=requests.Session()
      res=self.local.session.post(url,data=wire,headers={'Authorization':'Bearer '+self.token(),'Content-Type':'application/json'},timeout=(30,600))
      if not res.ok:
       save(a/f'http-error-{retry}.json',{'status':res.status_code,'message':res.text[:2000],'at':time.time()})
       if res.status_code in [400,401,403,404]:self.stop.set()
       if res.status_code in [429,500,502,503,504] and retry<3:time.sleep(min(30,5*2**retry));continue
       save(d/'error.json',{'kind':'http','status':res.status_code});return False
      response=res.json();save(a/'response.json',response);save(a/'receipt.json',{'http_status':res.status_code,'latency_seconds':time.time()-started,'at':time.time()});break
     except Exception as err:
      save(a/'transport-error.json',{'type':type(err).__name__,'message':str(err)[:400],'usage_unknown':True,'at':time.time()});save(d/'error.json',{'kind':'transport','type':type(err).__name__});return False
   try:
    assert response is not None;candidates=response.get('candidates',[]);assert len(candidates)==1
    c=candidates[0];assert c.get('finishReason')=='STOP',c.get('finishReason');assert response.get('modelVersion','').startswith(self.config['model'])
    out=json.loads(''.join(p.get('text','') for p in c.get('content',{}).get('parts',[]) if not p.get('thought')));warnings=self.validate(x,step,out)
    save(d/'valid.json',{'output':out,'warnings':warnings,'usage':response.get('usageMetadata',{}),'model':response.get('modelVersion'),'response_id':response.get('responseId'),'request_sha256':digest,'attempt':attempt,'completed_at':time.time(),'cost_usd':cost(response.get('usageMetadata',{}),self.config['rates'])})
    if (d/'error.json').exists():(d/'error.json').rename(d/('resolved-'+str(time.time_ns())+'.json'))
    return True
   except Exception as err:save(a/'invalid.json',{'error':str(err)[:1000],'at':time.time()})
  save(d/'error.json',{'kind':'validation_exhausted'});return False
 def trajectory(self,x):
  for s in STEPS:
   if not self.call(x,s):return False
  vals={s:self.valid(x['sample_id'],s) for s in STEPS};image=vals['01_image']['output'];md=vals['02_md']['output'];warnings=[w for v in vals.values() for w in v['warnings']]
  save(R/'results'/f"{x['sample_id']}.json",{'sample_id':x['sample_id'],'pair_id':x['pair_id'],'model':self.config['model'],'image':image,'md':md,'scores':score(image,md,warnings),'warnings':warnings,'receipts':{s:{k:v for k,v in a.items() if k not in ['output']} for s,a in vals.items()},'successful_cost_usd':sum(v['cost_usd'] for v in vals.values()),'scope':'MD direct checks plus image-issue attribution; no JSON; second step has no image; not-linked does not imply repaired'})
  return True
 def report(self):
  valid=Counter();errors=[];usage=Counter();total=0;calls=0
  for x in self.rows:
   for s in STEPS:
    d=R/'runs'/x['sample_id']/s
    if (d/'valid.json').exists():valid[s]+=1
    elif (d/'error.json').exists():errors.append({'sample_id':x['sample_id'],'step':s,**read(d/'error.json')})
  for p in (R/'runs').glob('*/*/attempt-*/response.json'):
   u=read(p).get('usageMetadata',{});total+=cost(u,self.config['rates']);calls+=1
   for k in ['promptTokenCount','candidatesTokenCount','thoughtsTokenCount','cachedContentTokenCount']:usage[k]+=u.get(k,0)
  done={p.stem for p in (R/'results').glob('*.json')};r={'updated_at':time.time(),'completed_samples':len(done),'expected_samples':len(self.rows),'completed_pairs':sum(p+'-a' in done and p+'-b' in done for p in {x['pair_id'] for x in self.rows}),'valid_calls':dict(valid),'received_calls':calls,'usage':dict(usage),'recorded_cost_usd':total,'errors':errors,'unknown_usage_attempts':len(list((R/'runs').glob('*/*/attempt-*/transport-error.json'))),'complete':len(done)==len(self.rows)};save(R/'progress.json',r)
  if total>=self.config['estimated_cost_stop_usd']:self.stop.set();save(R/'budget-stop.json',{'recorded_cost_usd':total,'at':time.time()})
  return r
 def run(self,limit,workers):
  rows=self.rows[:limit] if limit else self.rows
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
   pending={};todo=iter(rows);exhausted=False
   while pending or not exhausted:
    while not exhausted and len(pending)<workers and not self.stop.is_set():
     try:x=next(todo)
     except StopIteration:exhausted=True;break
     pending[pool.submit(self.trajectory,x)]=x['sample_id']
    if self.stop.is_set():exhausted=True
    if not pending:break
    done,_=concurrent.futures.wait(pending,timeout=20,return_when=concurrent.futures.FIRST_COMPLETED)
    for f in done:
     sid=pending.pop(f)
     try:ok=f.result()
     except Exception as e:ok=False;save(R/'runner-errors'/f'{sid}.json',{'error':str(e)[:1200]})
     print(json.dumps({'sample_id':sid,'complete':ok}),flush=True)
    v=self.report();print(json.dumps({'completed':v['completed_samples'],'cost':round(v['recorded_cost_usd'],4)}),flush=True)
  return self.report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--workers',type=int,default=24);p.add_argument('--report',action='store_true');a=p.parse_args();r=Runner()
 if a.report:print(json.dumps(r.report()));raise SystemExit
 with (R/'run.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);r.verify();r.credentials();save(R/'process.json',{'pid':os.getpid(),'status':'running','limit':a.limit,'workers':a.workers,'started_at':time.time()})
  result=r.run(a.limit,a.workers);save(R/'process.json',{'pid':os.getpid(),'status':'complete' if result['complete'] else 'partial','ended_at':time.time(),'limit':a.limit});print(json.dumps(result),flush=True)
