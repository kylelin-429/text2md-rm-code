"""Exact v12/v18 prompts and mappings; resumable audited API execution."""
from pathlib import Path
import collections,concurrent.futures,fcntl,hashlib,importlib.util,json,os,random,threading,time,uuid
import requests
import legacy_base_runner as b
import legacy_run as v18
R=Path(__file__).resolve().parent;b.ROOT=R;v18.R=R;v18.V=R/'versions/sp_v18'
LOCK=threading.RLock();LOCAL=threading.local();STOP=threading.Event();ACTIVE={};ERRORS={};STARTED=time.time()
read=b.read;sha=b.sha;save=b.save
def cost(u):
 inp=u.get('input_tokens',0);out=u.get('output_tokens',0);d=u.get('input_tokens_details') or {};cache=d.get('cached_tokens',0);write=d.get('cache_write_tokens',d.get('cache_creation_tokens',0));assert cache+write<=inp
 mi,mo=(2,1.5) if inp>272000 else (1,1)
 return ((inp-cache-write)*2*mi+cache*.1*mi+write*2.5*mi+out*10*mo)/1e6
class Experiment(v18.Experiment):
 def __init__(self):
  self.data=R/'data';self.env_file=Path('/home/coder/.config/md-rm-7models/api.env');self.pairs=read(self.data/'pairs.json');assert len(self.pairs)==212
  self.frozen=read(R/'frozen_versions.json')
  for p,h in self.frozen.items():assert sha((R/p).read_bytes())==h
  self.config={'model':b.MODEL,'reasoning':'high','image_detail':'high','expected_pairs':212,'versions':['sp_v12','sp_v18'],'max_output_tokens':{'query_to_md':8192,'query_to_image':8192,'md_to_image':8192,'score':16384},'orders':b.ORDERS,'tie_policy':'primary strict=0; official benchmark tie_half=0.5; missing never counted as complete','inputs_sha256':sha((self.data/'pairs.json').read_bytes()),'frozen_versions':self.frozen,'workers':48,'max_attempts':3,'read_timeout_seconds':900,'source_s3':'s3://core-cn-oss.canva.com/usr/enzo/bench1208/final_unanimous212/','fresh_evaluations':True,'cost_source':'https://developers.openai.com/api/docs/models/gpt-6.2-sol','cost_verified_date':'2026-12-10','protocol':'Exact historical prompts, schemas, 4 source-only v18 rubric groups, AB/BA independent calls and exact averaging; no human labels/generator identities/planner JSON in teacher inputs. Shared identical-source rubric calls deduplicated.'}
  if (R/'config.json').exists():assert read(R/'config.json')==self.config
  else:save(R/'config.json',self.config)
  spec=importlib.util.spec_from_file_location('aggregation',R/'versions/sp_v12/aggregation.py');self.agg=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.agg)
  self.key=None
 def payload(self,job):
  if job[0]=='score' and job[2][0]=='sp_v12':return b.Experiment.payload(self,job)
  return super().payload(job)
 def validate_value(self,value,schema,job):
  if job[0]=='score' and job[2][0]=='sp_v12':return b.Experiment.validate_value(self,value,schema,job)
  return super().validate_value(value,schema,job)
 def credential(self):
  env={}
  for line in self.env_file.read_text().splitlines():
   line=line.strip()
   if line and not line.startswith('#') and '=' in line:
    k,v=line.removeprefix('export ').split('=',1);env[k.strip()]=v.strip().strip('"').strip("'")
  assert env.get('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/')=='https://api.openai.com/v1'
  self.key=env['OPENAI_API_KEY'];assert self.key.startswith('sk-')
 def call(self,job):
  d=self.job_dir(job);d,body,schema,meta=self.payload(job);wire=b.wire_bytes(body);digest=sha(wire)
  if (d/'valid.json').exists():
   v=read(d/'valid.json');assert v['request_sha256']==digest;self.validate_value(v['evaluation'],schema,job);return True
  if not hasattr(LOCAL,'http'):LOCAL.http=requests.Session()
  for attempt in range(1,self.config['max_attempts']+1):
   if STOP.is_set():return False
   a=d/f'attempt-{attempt:02d}';started=time.time();raw=None
   if (a/'invalid.json').exists() or (a/'error.json').exists():continue
   if (a/'response.json').exists():
    assert read(a/'intent.json')['request_sha256']==digest;raw=read(a/'response.json');receipt=read(a/'receipt.json')
   else:
    if (a/'intent.json').exists():save(a/'error.json',{'kind':'interrupted_request','usage_unknown':True});continue
    rid=str(uuid.uuid4());save(a/'intent.json',{**meta,'request_sha256':digest,'client_request_id':rid,'started_at':started,'model':b.MODEL,'attempt':attempt})
    try:
     res=LOCAL.http.post('https://api.openai.com/v1/responses',data=wire,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json','X-Client-Request-Id':rid},timeout=(30,900))
     if res.status_code!=200:
      save(a/'error.json',{'kind':'http','status':res.status_code,'body':res.text[:1800],'at':time.time()})
      if res.status_code in [400,401,403,404]:STOP.set();return False
      time.sleep(min(60,5*attempt));continue
     raw=res.json();save(a/'response.json',raw);u=raw.get('usage') or {};receipt={'usage':u,'estimated_usd':cost(u),'elapsed_seconds':time.time()-started,'response_id':raw.get('id'),'model':raw.get('model'),'service_tier':raw.get('service_tier'),'request_id':res.headers.get('x-request-id'),'at':time.time()};save(a/'receipt.json',receipt)
    except Exception as ex:save(a/'error.json',{'kind':'transport','type':type(ex).__name__,'error':str(ex)[:1000],'usage_unknown':True});continue
   try:
    assert raw.get('status')=='completed',('incomplete',raw.get('incomplete_details'));assert raw.get('model','').startswith(b.MODEL)
    text=''.join(c['text'] for o in raw.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
    value=self.validate_value(json.loads(text),schema,job)
    save(d/'valid.json',{**meta,'evaluation':value,'receipt':receipt,'request_sha256':digest,'attempt':attempt});return True
   except Exception as ex:save(a/'invalid.json',{'type':type(ex).__name__,'error':str(ex)[:1800],'retry_policy':'same frozen request; no corrective prompt'} )
  return False
 def prep_jobs(self,pairs):
  jobs=[(k,p,None) for p in pairs for k in ['query_to_md','query_to_image']]+[('md_to_image',p,c) for p in pairs for c in p['candidates']]
  return list({str(self.job_dir(j)):j for j in jobs}.values())
 def ready(self,p):return all((self.job_dir(j)/'valid.json').exists() for j in self.prep_jobs([p]))
 def status(self,state='running'):
  with LOCK:save(R/'process.json',{'pid':os.getpid(),'status':state,'active':dict(ACTIVE),'errors':dict(ERRORS),'started_at':STARTED,'updated_at':time.time()})
 def task(self,j):
  key=str(self.job_dir(j).relative_to(R))
  with LOCK:ACTIVE[key]=time.time();self.status()
  ok=False
  try:ok=self.call(j)
  except Exception as ex:save(self.job_dir(j)/'fatal.json',{'error':str(ex)[:1800],'type':type(ex).__name__})
  finally:
   with LOCK:
    ACTIVE.pop(key,None)
    if ok:ERRORS.pop(key,None)
    else:ERRORS[key]='failed_or_halted'
    self.status()
  print(json.dumps({'job':key,'ok':ok,'at':time.time()}),flush=True);return ok
 def execute_jobs(self,jobs):
  random.Random(20261210).shuffle(jobs)
  with concurrent.futures.ThreadPoolExecutor(max_workers=self.config['workers']) as pool:return list(pool.map(self.task,jobs))
def main():
 lock=(R/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);e=Experiment();e.credential();e.status('verifying')
 for p in e.pairs:
  for c in p['candidates']:
   path=e.data/c['image_path'];assert sha(path.read_bytes())==path.stem
 # Two diverse pilot pairs, then the exact same calls over the full population.
 pilot=[e.pairs[0],e.pairs[-1]];e.status('pilot')
 oks=e.execute_jobs(e.prep_jobs(pilot)+[('score',p,('sp_v12',o)) for p in pilot for o in b.ORDERS])
 if all(oks):oks+=e.execute_jobs([('score',p,('sp_v18',o)) for p in pilot for o in b.ORDERS])
 save(R/'pilot.json',{'pairs':[p['pair_id'] for p in pilot],'passed':all(oks)})
 if not all(oks):e.status('blocked');return
 e.status();e.execute_jobs(e.prep_jobs(e.pairs)+[('score',p,('sp_v12',o)) for p in e.pairs for o in b.ORDERS])
 if not STOP.is_set():e.execute_jobs([('score',p,('sp_v18',o)) for p in e.pairs if e.ready(p) for o in b.ORDERS])
 n=sum((e.score_dir(p,o,v)/'valid.json').exists() for p in e.pairs for o in b.ORDERS for v in ['sp_v12','sp_v18'])
 e.status('complete' if n==848 else 'blocked' if STOP.is_set() else 'partial')
if __name__=='__main__':
 try:main()
 except Exception as ex:save(R/'fatal.json',{'type':type(ex).__name__,'error':str(ex)[:2000]});raise
