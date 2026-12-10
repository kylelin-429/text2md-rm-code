"""Run the frozen four-step SP on 542 isolated original trajectories."""
import argparse,base64,collections,concurrent.futures,fcntl,hashlib,json,os,random,threading,time,urllib.request,urllib.error,uuid
from pathlib import Path
import core
from scoring import aggregate_image

R=Path(__file__).resolve().parent
STEPS=['01_md','02_json','03_image','04_attribution']
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp-'+str(os.getpid())+'-'+str(threading.get_ident()))
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def schema_check(x,s):
 if 'anyOf' in s:
  for option in s['anyOf']:
   try:schema_check(x,option);return
   except AssertionError:pass
  raise AssertionError('No matching schema union type')
 typ=s.get('type');types=typ if isinstance(typ,list) else [typ]
 match={'object':lambda:isinstance(x,dict),'array':lambda:isinstance(x,list),'string':lambda:isinstance(x,str),'integer':lambda:isinstance(x,int) and not isinstance(x,bool),'number':lambda:isinstance(x,(int,float)) and not isinstance(x,bool),'boolean':lambda:isinstance(x,bool),'null':lambda:x is None}
 assert any(t in match and match[t]() for t in types),('schema type',typ)
 if 'enum' in s:assert x in s['enum']
 if isinstance(x,dict):
  assert set(s.get('required',[]))<=set(x),'missing fields'
  if s.get('additionalProperties') is False:assert set(x)<=set(s['properties']),'extra fields'
  for k,v in x.items():schema_check(v,s['properties'][k])
 elif isinstance(x,list):
  if 'minItems' in s:assert len(x)>=s['minItems']
  if 'maxItems' in s:assert len(x)<=s['maxItems']
  for v in x:schema_check(v,s['items'])
 elif isinstance(x,(int,float)) and not isinstance(x,bool):
  if 'minimum' in s:assert x>=s['minimum']
  if 'maximum' in s:assert x<=s['maximum']

class Runner:
 def __init__(self,args):
  self.args=args;self.config=read(R/'config.json');self.rows=read(R/'inputs.json');self.by_id={x['sample_id']:x for x in self.rows}
  self.images=read(args.image_index);self.prompts={s:(R/'prompts'/f'{s}_system.txt').read_text() for s in STEPS};self.schemas={s:read(R/'prompts'/f'{s}_schema.json') for s in STEPS}
  self.fatal=threading.Event();self.last_report=0
 def verify(self):
  assert len(self.rows)==self.config['expected_samples'] and len(self.by_id)==self.config['expected_samples']
  assert sha((R/'inputs.json').read_bytes())==self.config['source_inputs_sha256']
  for name,digest in self.config['prompts_sha256'].items():assert sha((R/'prompts'/name).read_bytes())==digest
  for x in self.rows:
   assert sha(Path(self.images[x['image_sha256']]).read_bytes())==x['image_sha256'],x['sample_id']
   assert x['canvas']['width']>0 and x['canvas']['height']>0 and x['query'] and x['markdown'] and x['json']
  reused_calls=0
  for sid in self.config['reused_sample_ids']:
   x=self.by_id[sid]
   for step in STEPS:
    cached=self.valid(sid,step);assert cached,'Missing reused result'
    body,_=self.payload(x,step)
    assert sha(json.dumps(body,ensure_ascii=False,separators=(',',':')).encode())==cached['request_sha256'],('reuse request mismatch',sid,step)
    reused_calls+=1
  assert reused_calls==self.config['reused_successful_calls']
  save(R/'input-audit.json',{'samples':len(self.rows),'original_images_verified':len(self.rows),'prompts_frozen':True,'human_labels_in_requests':False,'historical_reviews_in_requests':False,'verified_at':time.time()})
 def credentials(self):
  env={}
  for line in Path(self.args.env_file).read_text().splitlines():
   if line.strip() and not line.startswith('#'):
    k,v=line.split('=',1);env[k.strip()]=v.strip().strip('"').strip("'")
  assert env.get('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/')=='https://api.openai.com/v1'
  self.key=env['OPENAI_API_KEY'];assert self.key.startswith('sk-')
 def directory(self,sid,step):return R/'runs'/sid/step
 def valid(self,sid,step):
  p=self.directory(sid,step)/'valid.json'
  return read(p) if p.exists() else None
 def payload(self,x,step):
  data={'01_md':{'query':x['query'],'markdown':x['markdown']},'02_json':{'markdown':x['markdown'],'json':x['json'],'canvas_dimensions':x['canvas']},'03_image':{'query':x['query']}}.get(step)
  if step=='04_attribution':data={'query':x['query'],'markdown':x['markdown'],'json':x['json'],'canvas_dimensions':x['canvas'],'independent_checks':{s:self.valid(x['sample_id'],s)['output'] for s in STEPS[:3]}}
  content=[{'type':'input_text','text':json.dumps(data,ensure_ascii=False)}]
  if step in ['03_image','04_attribution']:
   img=Path(self.images[x['image_sha256']]).read_bytes();assert sha(img)==x['image_sha256']
   content.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(img).decode(),'detail':'high'})
  body={'model':self.config['model'],'reasoning':{'effort':self.config['reasoning']},'max_output_tokens':self.config['max_output_tokens'],'store':False,'input':[{'role':'system','content':self.prompts[step]},{'role':'user','content':content}],'text':{'format':{'type':'json_schema','name':'unified_rm_'+step,'strict':True,'schema':self.schemas[step]}}}
  return body,{'sample_id':x['sample_id'],'step':step,'inputs':list(data)+(['image'] if len(content)>1 else []),'prompt_sha256':sha(self.prompts[step].encode()),'image_sha256':x['image_sha256'] if len(content)>1 else None,'human_labels_supplied':False,'model_names_supplied':False,'old_scores_supplied':False}
 def validate(self,x,step,value):
  schema_check(value,self.schemas[step]);items=value.get('issues',value.get('events',[]));ids=[i['id'] for i in items];assert len(ids)==len(set(ids))
  prefix={'01_md':'M','02_json':'J','03_image':'I','04_attribution':'U'}[step]
  assert all(i.startswith(prefix) for i in ids)
  allowed={'01_md':{'query','markdown'},'02_json':{'markdown','json'},'03_image':{'query','image'},'04_attribution':{'query','markdown','json','image'}}[step]
  warnings=[]
  for item in items:
   assert item['evidence'],'empty evidence'
   box=item['region_xyxy_1000']
   if box:assert len(box)==4 and 0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000
   for i,e in enumerate(item['evidence']):
    assert e['source'] in allowed,('input boundary',e['source'])
    if e['source']=='image':continue
    try:core.evidence_check(e,allowed,x)
    except (AssertionError,KeyError,ValueError,IndexError,TypeError) as err:
     # Keep the exact response. Citation formatting issues are visible audit flags;
     # never rewrite observations, evidence, scores, or issue validity to pass checks.
     warnings.append({'item_id':item['id'],'evidence_index':i,'source':e['source'],'pointer':e['pointer'],'warning':str(err)[:350]})
  if step=='03_image':
   for v in [value['alignment'],*value['visual_dimensions'].values()]:
    assert set(v['issue_ids'])<=set(ids),'unknown image issue reference'
    if 'applicable' in v:assert (v['score'] is not None)==v['applicable']
   aggregate_image(value)
  if step=='04_attribution':
   required=[i['id'] for s in STEPS[:3] for i in self.valid(x['sample_id'],s)['output']['issues']]
   assert sorted(required)==sorted(i for e in items for i in e['source_issue_ids']),'source issue coverage'
   assert len({e['root_cause_group'] for e in items})==len(items),'duplicate root cause'
   for e in items:
    if e['owner'] in ['text2md','planner','renderer']:assert e['owner_candidates']==[e['owner']]
    if e['added_at_merge']:assert not e['source_issue_ids']
    if e['validity']=='confirmed':assert e['owner_candidates'] or e['owner']=='none'
  return warnings
 def call(self,sid,step):
  x=self.by_id[sid];d=self.directory(sid,step);body,meta=self.payload(x,step);wire=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode();digest=sha(wire)
  cached=self.valid(sid,step)
  if cached:
   assert cached['request_sha256']==digest,'cached request drift'
   return 'cached'
  for attempt in range(1,3):
   if self.fatal.is_set():return 'halted'
   a=d/f'attempt-{attempt:02d}';a.mkdir(parents=True,exist_ok=True)
   if (a/'invalid.json').exists():continue
   response=None
   if (a/'response.json').exists():
    assert read(a/'intent.json')['request_sha256']==digest
    response=read(a/'response.json')
   elif (a/'intent.json').exists() and not list(a.glob('http-error-*.json')):
    save(d/'error.json',{'kind':'uncertain_request','automatic_retry':False});return 'uncertain'
   else:
    for retry in range(6):
     request_id=str(uuid.uuid4());started=time.time();save(a/'intent.json',{**meta,'request_sha256':digest,'client_request_id':request_id,'started_at':started,'attempt':attempt,'retry':retry})
     req=urllib.request.Request('https://api.openai.com/v1/responses',data=wire,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json','X-Client-Request-Id':request_id},method='POST')
     try:
      with urllib.request.urlopen(req,timeout=900) as res:
       response=json.loads(res.read());save(a/'response.json',response);save(a/'receipt.json',{'http_status':res.status,'request_id':res.headers.get('x-request-id'),'latency_seconds':time.time()-started,'completed_at':time.time()})
      break
     except urllib.error.HTTPError as err:
      message=err.read().decode(errors='replace')[:1500];save(a/f'http-error-{retry}.json',{'status':err.code,'message':message,'at':time.time()})
      if err.code in [401,403]:self.fatal.set()
      if err.code in [429,500,502,503,504] and retry<5:time.sleep(min(60,5*2**retry));continue
      save(d/'error.json',{'kind':'http','status':err.code});return 'error'
     except Exception as err:
      save(d/'error.json',{'kind':'uncertain_request','type':type(err).__name__,'automatic_retry':False});return 'uncertain'
   try:
    assert response.get('status')=='completed',('incomplete',response.get('incomplete_details'))
    assert response.get('model','').startswith(self.config['model'])
    text=''.join(c['text'] for o in response.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
    value=json.loads(text);save(a/'parsed.json',value);warnings=self.validate(x,step,value)
    save(d/'valid.json',{**meta,'output':value,'response_id':response['id'],'model':response['model'],'usage':response.get('usage',{}),'request_sha256':digest,'attempt':attempt,'citation_warnings':warnings,'completed_at':time.time()});
    if (d/'error.json').exists():(d/'error.json').rename(d/('resolved-error-'+str(time.time_ns())+'.json'))
    return 'completed'
   except Exception as err:
    save(a/'invalid.json',{'error':str(err)[:1200],'retry_policy':'same frozen prompt/schema/inputs, no corrective feedback or labels'})
  save(d/'error.json',{'kind':'validation_attempts_exhausted','automatic_retry':False});return 'invalid'
 def result(self,sid):
  vals={s:self.valid(sid,s) for s in STEPS}
  if not all(vals.values()):return
  x=self.by_id[sid];priors={s:vals[s]['output'] for s in STEPS[:3]};final=vals[STEPS[3]]['output'];warnings=[{'step':s,**w} for s,v in vals.items() for w in v['citation_warnings']]
  result={'experiment':self.config['experiment'],'baseline_version':'v1','case_id':sid,'pair_id':x['pair_id'],'slot':x['slot'],'model':self.config['model'],'reasoning':self.config['reasoning'],'independent_outputs':priors,'attribution':final,'scores':core.calculate(priors,final),'provenance':{'image_sha256':x['image_sha256'],'image_dimensions':x['canvas'],'successful_calls':4,'reused_from':'unified-rm-52pairs-20261207' if sid in self.config['reused_sample_ids'] else None,'manual_scores_supplied':False,'human_labels_supplied':False,'input_contract_verified':True,'citation_warnings':warnings,'citation_adapter_warnings':[],'scoring_policy':self.config['scoring_policy'],'source_scope':'Full 271-pair frozen benchmark. Original and enzo/kyle human labels are separate evaluation references.'},'receipts':{s:{k:v for k,v in vals[s].items() if k not in ['output']} for s in STEPS}}
  save(R/'results'/f'{sid}.json',result)
 def report(self):
  counts=collections.Counter();usage=collections.Counter();completed=[];warnings=0;errors=[]
  for x in self.rows:
   sid=x['sample_id']
   for s in STEPS:
    v=self.valid(sid,s)
    if v:counts[s]+=1;warnings+=len(v['citation_warnings'])
    elif (self.directory(sid,s)/'error.json').exists():errors.append({'sample_id':sid,'step':s,**read(self.directory(sid,s)/'error.json')})
   if (R/'results'/f'{sid}.json').exists():completed.append(sid)
  for p in (R/'runs').glob('*/*/attempt-*/response.json'):
   u=read(p).get('usage') or {};usage['responses']+=1
   for key in ['input_tokens','output_tokens']:usage[key]+=u.get(key,0)
   usage['cached_tokens']+=(u.get('input_tokens_details') or {}).get('cached_tokens',0)
  summary={'updated_at':time.time(),'expected_samples':self.config['expected_samples'],'expected_pairs':self.config['expected_pairs'],'expected_calls':self.config['expected_calls'],'reused_successful_calls':self.config['reused_successful_calls'],'new_expected_calls':self.config['new_expected_calls'],'completed_samples':len(completed),'completed_pairs':sum(all(p+'-'+s in completed for s in ['a','b']) for p in {x['pair_id'] for x in self.rows}),'valid_calls':dict(counts),'usage':dict(usage),'citation_warnings':warnings,'errors':errors,'complete':len(completed)==self.config['expected_samples']}
  save(R/'progress.json',summary);return summary
 def run(self):
  rows=self.rows[:self.args.limit] if self.args.limit else self.rows
  rows=rows[getattr(self.args,'skip_first',0):]
  ready=collections.deque();pending={};scheduled=set()
  for x in rows:
   sid=x['sample_id']
   for s in STEPS[:3]:
    if not self.valid(sid,s):ready.append((sid,s))
   if all(self.valid(sid,s) for s in STEPS[:3]):
    if not self.valid(sid,STEPS[3]):ready.appendleft((sid,STEPS[3]));scheduled.add(sid)
    else:self.result(sid)
  with concurrent.futures.ThreadPoolExecutor(max_workers=self.args.workers) as pool:
   while ready or pending:
    if self.fatal.is_set():ready.clear()
    while ready and len(pending)<self.args.workers:
     sid,s=ready.popleft();pending[pool.submit(self.call,sid,s)]=(sid,s)
    if not pending:break
    done,_=concurrent.futures.wait(pending,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
    for f in done:
     sid,s=pending.pop(f)
     try:status=f.result()
     except Exception as err:
      save(self.directory(sid,s)/'error.json',{'kind':'runner','error':str(err)[:500]});status='error'
     print(json.dumps({'sample':sid,'step':s,'status':status,'at':time.time()}),flush=True)
     if s!=STEPS[3] and sid not in scheduled and all(self.valid(sid,k) for k in STEPS[:3]):ready.appendleft((sid,STEPS[3]));scheduled.add(sid)
     if s==STEPS[3] and status in ['completed','cached']:self.result(sid)
    if time.time()-self.last_report>25:
     self.last_report=time.time();v=self.report();print(json.dumps({'progress':{'samples':v['completed_samples'],'calls':sum(v['valid_calls'].values()),'errors':len(v['errors'])}}),flush=True)
  return self.report()

def main():
 p=argparse.ArgumentParser();p.add_argument('--image-index',default=str(R/'image-index.json'));p.add_argument('--env-file',default=str(Path.home()/'.config/unified-rm-v1/api.env'));p.add_argument('--workers',type=int,default=48);p.add_argument('--limit',type=int,default=0);p.add_argument('--report',action='store_true');a=p.parse_args();run=Runner(a)
 if a.report:print(json.dumps(run.report()));return
 run.verify();run.credentials()
 with (R/'run.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);save(R/'process.json',{'pid':os.getpid(),'status':'running','workers':a.workers,'started_at':time.time()})
  result=run.run();save(R/'process.json',{'pid':os.getpid(),'status':'complete' if result['complete'] else 'incomplete','ended_at':time.time()});print(json.dumps(result),flush=True)
if __name__=='__main__':main()
