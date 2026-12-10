"""Freeze every Neon discovery output; replace only attribution with Sol HIGH."""
import base64, collections, concurrent.futures, copy, fcntl, gzip, hashlib, json, os, threading, time, uuid
from pathlib import Path
import requests
import validation
from audit_evidence import audited, ANCHORS

R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
canonical=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
C=read(R/'config.json')
SP=(R/'prompts/02_union_system.txt').read_text()
SCHEMA=read(R/'prompts/02_union_schema.json')
validation.SCHEMAS={'02_union':SCHEMA}
ROWS=[json.loads(l) for l in gzip.open(R/'baseline.jsonl.gz','rt')]
BYID={v['sample']['sample_id']:v for v in ROWS}
STOP=threading.Event(); LOCK=threading.RLock(); LOCAL=threading.local()
ACTIVE={}; DONE=set(); ERRORS={}; STARTED=time.time(); KEY=None

def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp-'+str(threading.get_ident()))
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def status(state='running'):
 with LOCK:save(R/'process.json',{'pid':os.getpid(),'status':state,'completed':len(DONE),'expected':C['expected'],'active':dict(ACTIVE),'errors':dict(ERRORS),'started_at':STARTED,'updated_at':time.time()})

def cost(u,cold=False):
 inp=u.get('input_tokens',0);out=u.get('output_tokens',0);details=u.get('input_tokens_details') or {}
 cache=0 if cold else details.get('cached_tokens',0)
 write=0 if cold else details.get('cache_write_tokens',details.get('cache_creation_tokens',0))
 assert cache+write<=inp
 mul_in,mul_out=(2,1.5) if inp>272000 else (1,1)
 return ((inp-cache-write)*2*mul_in+cache*.1*mul_in+write*2.5*mul_in+out*10*mul_out)/1e6

def payload(row):
 x=row['sample'];up=row['result']['image']['output']
 data={'query':x['query'],'markdown_lines':[{'line':i+1,'text':s} for i,s in enumerate(x['markdown'].splitlines())],'planner_json':x['json'],'planner_canvas':x['canvas'],'image_dimensions':x['image_dimensions'],'json_bbox_order':x['source']['bbox_order'],'image_issues':up['issues']}
 img=(Path(C['image_root'])/(x['sample_id']+'.png')).read_bytes();assert sha(img)==x['image_sha256']
 body={'model':C['model'],'reasoning':{'effort':C['reasoning']},'max_output_tokens':C['max_output_tokens'],'service_tier':'default','store':False,'input':[{'role':'system','content':SP},{'role':'user','content':[{'type':'input_text','text':json.dumps(data,ensure_ascii=False,separators=(',',':'))},{'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(img).decode(),'detail':'high'}]}],'text':{'format':{'type':'json_schema','name':'unified_rm_02_union','strict':True,'schema':SCHEMA}}}
 return body,{'input_fields':list(data)+['image'],'data_sha256':sha(canonical(data)),'first_step_sha256':sha(canonical(row['result']['image'])),'first_step_output_sha256':sha(canonical(up)),'image_sha256':x['image_sha256'],'prompt_sha256':C['prompts_sha256']['02_union_system.txt'],'schema_sha256':C['prompts_sha256']['02_union_schema.json'],'baseline_attribution_supplied':False,'human_labels_supplied':False}

def result(row,union):
 baseline=row['result'];x=row['sample'];image=copy.deepcopy(baseline['image'])
 charges=[];blocked={w['id'] for w in union['warnings'] if w.get('blocks_charge')}
 for e in union['output']['events']:
  charge=e['validity']=='confirmed' and e['attribution_confidence']=='high' and e['owner'] in ['text2md','planner','renderer'] and e['id'] not in blocked
  charges.append({'event_id':e['id'],'owner':e['owner'],'points_anchor':ANCHORS[e['severity']],'charged_points':ANCHORS[e['severity']] if charge else 0,'charge_blocked_by_evidence':e['id'] in blocked})
 scores={k:baseline['scores'][k] for k in ['alignment','aes','global']}
 scores.update(charges=charges,stage={s:max(0,100-sum(c['charged_points'] for c in charges if c['owner']==s)) for s in ['text2md','planner','renderer']})
 out={'sample_id':x['sample_id'],'uid':x['uid'],'bench':x['bench'],'model':C['model'],'reasoning':C['reasoning'],'first_step_model':'gemini-4-neon','image':image,'union':union,'scores':scores,'cost_new_successful_usd':union['receipt']['estimated_usd'],'cost_pipeline_equivalent_usd':image['receipt']['estimated_usd']+union['receipt']['estimated_usd'],'provenance':{'baseline_sha256':C['baseline_sha256'],'frozen_first_step':True,'first_step_sha256':sha(canonical(image)),'model_only_intervention':True,'provider_adapters':'Responses API strict JSON schema, image detail high, no temperature override; Neon used Vertex HIGH media resolution. Reasoning labels are provider-specific.'}}
 out=audited(out,x)
 assert out['image']==baseline['image']
 assert all(out['scores'][k]==baseline['scores'][k] for k in ['alignment','aes','global'])
 save(R/'results'/(x['sample_id']+'.json'),out)
 return out

def call(row):
 sid=row['sample']['sample_id'];d=R/'runs'/sid/'02_union'
 body,meta=payload(row);wire=canonical(body);digest=sha(wire)
 if (d/'valid.json').exists():
  v=read(d/'valid.json');assert v['request_sha256']==digest;result(row,v);return True
 if not hasattr(LOCAL,'http'):LOCAL.http=requests.Session()
 for attempt in range(1,C['max_attempts']+1):
  if STOP.is_set():return False
  a=d/f'attempt-{attempt:02d}';raw=None;started=time.time()
  if (a/'invalid.json').exists():continue
  if (a/'response.json').exists():
   assert read(a/'intent.json')['request_sha256']==digest
   raw=read(a/'response.json');receipt=read(a/'receipt.json')
  elif (a/'error.json').exists():continue
  else:
   if (a/'intent.json').exists():
    save(a/'error.json',{'kind':'interrupted_request','usage_unknown':True,'at':time.time()});continue
   rid=str(uuid.uuid4());save(a/'intent.json',{**meta,'sample_id':sid,'model':C['model'],'reasoning':C['reasoning'],'request_sha256':digest,'client_request_id':rid,'attempt':attempt,'started_at':started})
   try:
    res=LOCAL.http.post('https://api.openai.com/v1/responses',data=wire,headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json','X-Client-Request-Id':rid},timeout=(30,C['read_timeout_seconds']))
    if res.status_code!=200:
     save(a/'error.json',{'kind':'http','status':res.status_code,'body':res.text[:2000],'elapsed_seconds':time.time()-started})
     if res.status_code in [401,403,404,400]:STOP.set();return False
     time.sleep(min(60,5*attempt));continue
    raw=res.json();save(a/'response.json',raw);u=raw.get('usage') or {}
    receipt={'usage':u,'estimated_usd':cost(u),'cold_estimated_usd':cost(u,True),'elapsed_seconds':time.time()-started,'model_version':raw.get('model'),'response_id':raw.get('id'),'request_id':res.headers.get('x-request-id'),'service_tier':raw.get('service_tier'),'finished_at':time.time()}
    save(a/'receipt.json',receipt)
   except Exception as e:
    save(a/'error.json',{'kind':'transport','type':type(e).__name__,'error':str(e)[:800],'usage_unknown':True,'elapsed_seconds':time.time()-started});continue
  try:
   assert raw.get('status')=='completed',('incomplete',raw.get('incomplete_details'))
   assert raw.get('model','').startswith(C['model'])
   text=''.join(c['text'] for o in raw.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
   out=json.loads(text);warnings=validation.validate(row['sample'],'02_union',out,row['result']['image']['output'])
   v={'output':out,'warnings':warnings,'receipt':receipt,'request_sha256':digest,'attempt':attempt,'step':'02_union','sample_id':sid,'reasoning':C['reasoning'],'input_audit':meta}
   save(d/'valid.json',v);result(row,v);return True
  except Exception as e:save(a/'invalid.json',{'type':type(e).__name__,'error':str(e)[:2000],'retry_policy':'same frozen request, no corrective feedback'})
 return False

def task(row):
 sid=row['sample']['sample_id']
 with LOCK:ACTIVE[sid]=time.time();status()
 ok=False
 try:ok=call(row)
 except Exception as e:
  save(R/'errors'/(sid+'.json'),{'type':type(e).__name__,'error':str(e)[:1500]})
 finally:
  with LOCK:
   ACTIVE.pop(sid,None)
   if ok:DONE.add(sid);ERRORS.pop(sid,None)
   else:ERRORS[sid]='failed_or_halted'
   status()
  print(json.dumps({'sample':sid,'ok':ok,'completed':len(DONE),'at':time.time()}),flush=True)
 return ok

def main():
 global KEY
 lock=(R/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert len(ROWS)==len(BYID)==C['expected']
 assert sha((R/'baseline.jsonl.gz').read_bytes())==C['baseline_sha256']
 for name,h in C['prompts_sha256'].items():assert sha((R/'prompts'/name).read_bytes())==h
 env={}
 for line in Path(C['env_file']).read_text().splitlines():
  line=line.strip()
  if line and not line.startswith('#') and '=' in line:
   k,v=line.removeprefix('export ').split('=',1);env[k.strip()]=v.strip().strip('"').strip("'")
 assert env.get('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/')=='https://api.openai.com/v1'
 KEY=env['OPENAI_API_KEY'];assert KEY.startswith('sk-')
 status('verifying')
 for row in ROWS:
  x=row['sample'];assert row['result']['sample_id']==x['sample_id']
  assert sha((Path(C['image_root'])/(x['sample_id']+'.png')).read_bytes())==x['image_sha256']
 save(R/'input-audit.json',{'samples':len(ROWS),'images_verified':len(ROWS),'first_step_outputs':len(ROWS),'image_issues':sum(len(r['result']['image']['output']['issues']) for r in ROWS),'all_prompts_frozen':True,'baseline_sha256':C['baseline_sha256'],'at':time.time()})
 status('pilot')
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as p:oks=list(p.map(task,[BYID[s] for s in C['pilot']]))
 save(R/'pilot.json',{'samples':dict(zip(C['pilot'],oks)),'at':time.time()})
 if not all(oks):status('blocked');return
 status()
 with concurrent.futures.ThreadPoolExecutor(max_workers=C['workers']) as p:list(p.map(task,[r for r in ROWS if r['sample']['sample_id'] not in C['pilot']]))
 status('complete' if len(DONE)==len(ROWS) else 'blocked' if STOP.is_set() else 'partial')

if __name__=='__main__':
 try:main()
 except Exception as e:
  save(R/'fatal.json',{'type':type(e).__name__,'error':str(e)[:2000]});status('failed');raise
