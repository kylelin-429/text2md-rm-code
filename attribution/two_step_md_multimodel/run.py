"""Frozen two-step multi-provider benchmark. No labels or peer output enter requests."""
from pathlib import Path
import argparse,base64,concurrent.futures,fcntl,hashlib,json,os,shlex,threading,time,traceback
import requests,google.auth,google.auth.transport.requests,boto3
from botocore.config import Config
import scoring_core as core
R=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp-'+str(threading.get_ident()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def schema_for_bedrock(s):
 if isinstance(s,list):return [schema_for_bedrock(x) for x in s]
 if not isinstance(s,dict):return s
 d={k:schema_for_bedrock(v) for k,v in s.items() if k not in ['minimum','maximum','minItems','maxItems']}
 constraints={k:v for k,v in s.items() if k in ['minimum','maximum','minItems','maxItems']}
 if constraints:d['description']=(d.get('description','')+' Required constraints: '+json.dumps(constraints)).strip()
 return d
class Experiment:
 def __init__(self,model_key):
  self.key=model_key;self.cfg=read(R/'config.json');self.model=self.cfg['models'][model_key];self.out=R/'runs'/model_key
  self.rows=read(R/'inputs.json');self.images=read(R/'image-index.json');self.image_meta=read(R/'image-manifest.json');self.prompts={s:(R/'prompts'/f'{s}_system.txt').read_text() for s in core.STEPS};self.schemas={s:read(R/'prompts'/f'{s}_schema.json') for s in core.STEPS};self.stop=threading.Event();self.lock=threading.Lock();self.local=threading.local();self.creds=None
  for fn,h in self.cfg['prompt_hashes'].items():assert sha((R/'prompts'/fn).read_bytes())==h
  assert sha((R/'inputs.json').read_bytes())==self.cfg['inputs_sha256']
  for x in self.rows:assert sha(Path(self.images[x['image_sha256']]).read_bytes())==self.image_meta[x['image_sha256']]['input_sha256']
 def authenticate(self):
  p=self.model['provider']
  if p=='vertex':
   os.environ.update(GOOGLE_CLOUD_PROJECT=self.cfg['project'],GOOGLE_CLOUD_LOCATION='global',GOOGLE_GENAI_USE_VERTEXAI='True');self.creds,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform']);self.token()
  if p=='openai':
   env={}
   for l in (Path.home()/'.config/md-rm-7models/api.env').read_text().splitlines():
    l=l.strip()
    if l and not l.startswith('#') and '=' in l:
     k,v=l.removeprefix('export ').split('=',1);env[k]=shlex.split(v)[0] if v else ''
   assert env.get('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/')=='https://api.openai.com/v1';self.api_key=env['OPENAI_API_KEY']
  if p=='bedrock':
   self.bedrock=boto3.Session(profile_name='dev',region_name='us-east-1').client('bedrock-runtime',config=Config(connect_timeout=30,read_timeout=900,retries={'total_max_attempts':1},max_pool_connections=12))
 def token(self):
  with self.lock:
   if not self.creds.valid:self.creds.refresh(google.auth.transport.requests.Request())
   return self.creds.token
 def valid(self,sid,step):
  f=self.out/sid/step/'valid.json';return read(f) if f.exists() else None
 def data(self,x,step):
  d={'query':x['query']}
  if step=='02_md':d.update(markdown_lines=[{'line':i+1,'text':line} for i,line in enumerate(x['markdown'].splitlines())],image_issues=self.valid(x['sample_id'],'01_image')['output']['issues'])
  assert set(d)==({'query'} if step=='01_image' else {'query','markdown_lines','image_issues'})
  return d
 def payload(self,x,step):
  text=json.dumps(self.data(x,step),ensure_ascii=False,separators=(',',':'));p=self.model['provider'];image=base64.b64encode(Path(self.images[x['image_sha256']]).read_bytes()).decode() if step=='01_image' else None
  cap=self.model.get('max_output_tokens',65536);sp=self.prompts[step];schema=self.schemas[step]
  if p=='vertex':
   parts=[{'text':text}]
   if image:parts.append({'inlineData':{'mimeType':'image/jpeg','data':image}})
   g={'thinkingConfig':{'thinkingLevel':'HIGH'},'maxOutputTokens':cap,'responseMimeType':'application/json','responseJsonSchema':schema}
   if image:g['mediaResolution']='MEDIA_RESOLUTION_HIGH'
   return {'systemInstruction':{'parts':[{'text':sp}]},'contents':[{'role':'user','parts':parts}],'generationConfig':g}
  if p=='openai':
   parts=[{'type':'input_text','text':text}]
   if image:parts.append({'type':'input_image','image_url':'data:image/jpeg;base64,'+image,'detail':'high'})
   return {'model':self.model['id'],'reasoning':{'effort':'high'},'max_output_tokens':cap,'store':False,'input':[{'role':'system','content':sp},{'role':'user','content':parts}],'text':{'format':{'type':'json_schema','name':'md_rm_'+step,'strict':True,'schema':schema}}}
  parts=[{'type':'text','text':text}]
  if image:parts.append({'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':image}})
  return {'anthropic_version':'bedrock-2023-05-31','max_tokens':cap,'thinking':{'type':'adaptive'},'output_config':{'effort':'high','format':{'type':'json_schema','schema':schema_for_bedrock(schema)}},'system':sp,'messages':[{'role':'user','content':parts}]}
 def transport(self,payload):
  p=self.model['provider']
  if p=='bedrock':
   try:
    r=self.bedrock.invoke_model(modelId=self.model['id'],contentType='application/json',body=json.dumps(payload,ensure_ascii=False,separators=(',',':')));return r['ResponseMetadata']['HTTPStatusCode'],json.loads(r['body'].read())
   except Exception as e:
    if hasattr(e,'response'):return e.response['ResponseMetadata']['HTTPStatusCode'],{'error':e.response.get('Error',{})}
    raise
  if not hasattr(self.local,'session'):self.local.session=requests.Session()
  url=(f"https://aiplatform.googleapis.com/v1/projects/{self.cfg['project']}/locations/global/publishers/google/models/{self.model['id']}:generateContent" if p=='vertex' else 'https://api.openai.com/v1/responses')
  token=self.token() if p=='vertex' else self.api_key
  r=self.local.session.post(url,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'},data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode(),timeout=(30,1800))
  try:return r.status_code,r.json()
  except ValueError:return r.status_code,{'error':{'message':r.text[:1000]}}
 def parse(self,d):
  p=self.model['provider']
  if p=='vertex':
   cc=d.get('candidates',[]);assert len(cc)==1,('candidates',len(cc),d.get('promptFeedback'));assert cc[0].get('finishReason')=='STOP',('finish',cc[0].get('finishReason'));t=''.join(x.get('text','') for x in cc[0].get('content',{}).get('parts',[]) if not x.get('thought'));u=d.get('usageMetadata',{});actual=d.get('modelVersion',self.model['id']);assert actual.startswith(self.model['id']);usage={'input':u.get('promptTokenCount',0),'output':u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0),'thinking':u.get('thoughtsTokenCount',0),'cached_input':u.get('cachedContentTokenCount',0)}
  elif p=='openai':
   assert d.get('status')=='completed',('incomplete',d.get('incomplete_details'));t=''.join(c.get('text','') for o in d.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text');u=d.get('usage',{});actual=d.get('model',self.model['id']);assert actual.startswith(self.model['id']);usage={'input':u.get('input_tokens',0),'output':u.get('output_tokens',0),'thinking':(u.get('output_tokens_details') or {}).get('reasoning_tokens',0),'cached_input':(u.get('input_tokens_details') or {}).get('cached_tokens',0)}
  else:
   assert d.get('stop_reason')=='end_turn',('finish',d.get('stop_reason'));t=''.join(c.get('text','') for c in d.get('content',[]) if c.get('type')=='text');u=d.get('usage',{});actual=d.get('model');assert actual=='claude-opus-5-5';usage={'input':u.get('input_tokens',0)+u.get('cache_read_input_tokens',0)+u.get('cache_creation_input_tokens',0),'output':u.get('output_tokens',0),'thinking':(u.get('output_tokens_details') or {}).get('thinking_tokens'),'cached_input':u.get('cache_read_input_tokens',0)}
  return json.loads(t),usage,actual
 def call(self,x,step):
  sid=x['sample_id'];folder=self.out/sid/step;payload=self.payload(x,step);digest=sha(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode());cached=self.valid(sid,step)
  if cached:assert cached['request_sha256']==digest,'cached request drift';return True
  for attempt in range(1,3):
   if self.stop.is_set():return False
   a=folder/f'attempt-{attempt:02d}';a.mkdir(parents=True,exist_ok=True)
   if (a/'invalid.json').exists() or (a/'transport-error.json').exists():continue
   response=None;elapsed=None
   if (a/'response.json').exists():
    assert read(a/'intent.json')['request_sha256']==digest;response=read(a/'response.json')
    if (a/'receipt.json').exists():elapsed=read(a/'receipt.json').get('seconds')
   elif (a/'intent.json').exists() and not list(a.glob('http-error-*.json')):
    save(folder/'error.json',{'kind':'uncertain_request','automatic_retry':False});return False
   else:
    for retry in range(4):
     started=time.time();save(a/'intent.json',{'model':self.model,'step':step,'request_sha256':digest,'prompt_sha256':sha(self.prompts[step].encode()),'input_fields':list(self.data(x,step))+(['image'] if step=='01_image' else []),'source_image_sha256':x['image_sha256'] if step=='01_image' else None,'image_sha256':self.image_meta[x['image_sha256']]['input_sha256'] if step=='01_image' else None,'upstream_request_sha256':self.valid(sid,'01_image')['request_sha256'] if step=='02_md' else None,'human_labels_supplied':False,'peer_scores_supplied':False,'json_supplied':False,'attempt':attempt,'retry':retry,'started_at':started})
     try:status,response=self.transport(payload)
     except Exception as e:
      save(a/'transport-error.json',{'type':type(e).__name__,'message':str(e)[:500],'at':time.time(),'usage_unknown':True});save(folder/'error.json',{'kind':'transport','type':type(e).__name__})
      if type(e).__name__ in ['RefreshError','NoCredentialsError','CredentialRetrievalError']:self.stop.set()
      return False
     elapsed=time.time()-started
     if status!=200:
      save(a/f'http-error-{retry}.json',{'status':status,'response':response,'at':time.time()})
      if status in [429,500,502,503,504] and retry<3:time.sleep(5*2**retry);continue
      save(folder/'error.json',{'kind':'http','status':status})
      if status in [400,401,403,404]:self.stop.set()
      return False
     save(a/'response.json',response);save(a/'receipt.json',{'http_status':status,'seconds':elapsed,'at':time.time()});break
   try:
    output,usage,actual=self.parse(response);geometry_warnings=[]
    if step=='01_image':
     for issue in output.get('issues',[]):
      b=issue.get('bbox')
      if b is not None and not (isinstance(b,list) and len(b)==4 and all(isinstance(z,(int,float)) and not isinstance(z,bool) for z in b) and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000):
       geometry_warnings.append({'id':issue['id'],'reason':'bbox 不满足 0–1000 坐标约定，取消框选；保留 issue 文本与分数，不猜测缩放方式。','raw_bbox':b,'charge_blocking':False});issue['bbox']=None
    warnings=geometry_warnings+core.Runner.validate(self,x,step,output)
    save(folder/'valid.json',{'output':output,'usage':usage,'actual_model':actual,'request_sha256':digest,'attempt':attempt,'warnings':warnings,'elapsed_seconds':elapsed,'completed_at':time.time()})
    if (folder/'error.json').exists():(folder/'error.json').rename(folder/f'resolved-error-{time.time_ns()}.json')
    return True
   except Exception as e:save(a/'invalid.json',{'error':str(e)[:1000],'same_payload_retry':True})
  save(folder/'error.json',{'kind':'validation_exhausted'});return False
 def trajectory(self,x):
  try:
   for step in core.STEPS:
    if not self.call(x,step):return False
   vals={s:self.valid(x['sample_id'],s) for s in core.STEPS};warnings=[{'step':s,**w} for s,v in vals.items() for w in v['warnings']];score=core.score(vals['01_image']['output'],vals['02_md']['output'],warnings)
   save(R/'results'/self.key/(x['sample_id']+'.json'),{'sample_id':x['sample_id'],'pair_id':x['pair_id'],'slot':x['slot'],'model_key':self.key,'model':self.model,'image':vals['01_image']['output'],'md':vals['02_md']['output'],'scores':score,'warnings':warnings,'receipts':{s:{k:v for k,v in a.items() if k!='output'} for s,a in vals.items()}})
   print(json.dumps({'model':self.key,'sample':x['sample_id'],'completed':True,'image_issues':len(vals['01_image']['output']['issues']),'md_issues':len(vals['02_md']['output']['md_issues'])}),flush=True);return True
  except Exception as e:
   save(self.out/x['sample_id']/'exception.json',{'type':type(e).__name__,'message':str(e)[:1000]});print(json.dumps({'model':self.key,'sample':x['sample_id'],'error':type(e).__name__}),flush=True);return False
 def run(self,workers):
  self.out.mkdir(parents=True,exist_ok=True)
  with (self.out/'model.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);save(self.out/'process.json',{'pid':os.getpid(),'status':'starting','at':time.time()});self.authenticate()
   save(self.out/'process.json',{'pid':os.getpid(),'status':'pilot','at':time.time()})
   if not self.trajectory(self.rows[0]):save(self.out/'process.json',{'pid':os.getpid(),'status':'pilot_failed','at':time.time()});return
   save(self.out/'process.json',{'pid':os.getpid(),'status':'running','workers':workers,'at':time.time()})
   with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(self.trajectory,self.rows[1:]))
   count=len(list((R/'results'/self.key).glob('*.json')));save(self.out/'process.json',{'pid':os.getpid(),'status':'complete' if count==40 else 'incomplete','completed':count,'at':time.time()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('--workers',type=int,default=6);a=p.parse_args();Experiment(a.model).run(a.workers)
