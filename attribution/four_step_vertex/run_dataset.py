"""Vertex transport for the unchanged four-step Unified RM evaluation."""
import argparse,base64,collections,datetime,fcntl,json,os,threading,time,uuid
from pathlib import Path
import google.auth,google.auth.transport.requests,requests
import baseline_runner as base
R=Path(__file__).resolve().parent
STEPS=base.STEPS;read=base.read;save=base.save;sha=base.sha
class Runner(base.Runner):
 def credentials(self):
  os.environ.update(GOOGLE_CLOUD_PROJECT=self.config['project'],GOOGLE_CLOUD_LOCATION=self.config['location'],GOOGLE_GENAI_USE_VERTEXAI='True')
  self.creds,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform']);self.auth_lock=threading.Lock();self.local=threading.local();self.token()
 def token(self):
  with self.auth_lock:
   if not self.creds.valid or self.creds.expiry is None or self.creds.expiry<datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)+datetime.timedelta(minutes=5):
    self.creds.refresh(google.auth.transport.requests.Request())
   return self.creds.token
 def payload(self,x,step):
  data={'01_md':{'query':x['query'],'markdown':x['markdown']},'02_json':{'markdown':x['markdown'],'json':x['json'],'canvas_dimensions':x['canvas']},'03_image':{'query':x['query']}}.get(step)
  if step=='04_attribution':data={'query':x['query'],'markdown':x['markdown'],'json':x['json'],'canvas_dimensions':x['canvas'],'independent_checks':{s:self.valid(x['sample_id'],s)['output'] for s in STEPS[:3]}}
  text=json.dumps(data,ensure_ascii=False);parts=[{'text':text}]
  if step in ['03_image','04_attribution']:
   img=Path(self.images[x['image_sha256']]).read_bytes();assert sha(img)==x['image_sha256'];parts.append({'inlineData':{'mimeType':'image/png','data':base64.b64encode(img).decode()}})
  generation={'maxOutputTokens':self.config['max_output_tokens'],'thinkingConfig':{'thinkingLevel':self.config['thinking_level']},'responseMimeType':'application/json','responseJsonSchema':self.schemas[step]}
  if len(parts)>1:generation['mediaResolution']=self.config['media_resolution']
  body={'systemInstruction':{'parts':[{'text':self.prompts[step]}]},'contents':[{'role':'user','parts':parts}],'generationConfig':generation}
  return body,{'sample_id':x['sample_id'],'step':step,'inputs':list(data)+(['image'] if len(parts)>1 else []),'prompt_sha256':sha(self.prompts[step].encode()),'schema_sha256':sha((R/'prompts'/f'{step}_schema.json').read_bytes()),'user_text_sha256':sha(text.encode()),'image_sha256':x['image_sha256'] if len(parts)>1 else None,'human_labels_supplied':False,'model_names_supplied':False,'old_scores_supplied':False,'provider':'vertex','model_requested':self.config['model'],'max_output_tokens':self.config['max_output_tokens'],'transport_read_timeout_seconds':1800,'thinking_level':self.config['thinking_level'],'media_resolution':self.config['media_resolution'] if len(parts)>1 else None}
 def call(self,sid,step):
  x=self.by_id[sid];d=self.directory(sid,step);body,meta=self.payload(x,step);wire=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode();digest=sha(wire)
  cached=self.valid(sid,step)
  if cached:
   assert cached['request_sha256']==digest,'cached request drift';return 'cached'
  url=f"https://aiplatform.googleapis.com/v1/projects/{self.config['project']}/locations/{self.config['location']}/publishers/google/models/{self.config['model']}:generateContent"
  for attempt in range(1,3):
   if self.fatal.is_set():return 'halted'
   a=d/f'attempt-{attempt:02d}';a.mkdir(parents=True,exist_ok=True)
   if (a/'invalid.json').exists() or (a/'transport-error.json').exists():continue
   response=None
   if (a/'response.json').exists():
    assert read(a/'intent.json')['request_sha256']==digest;response=read(a/'response.json')
   elif (a/'intent.json').exists() and not list(a.glob('http-error-*.json')):
    save(d/'error.json',{'kind':'uncertain_request','automatic_retry':False});return 'uncertain'
   else:
    for retry in range(6):
     try:token=self.token()
     except Exception as err:
      save(d/'error.json',{'kind':'authentication','error':str(err)[:500]});self.fatal.set();return 'error'
     request_id=str(uuid.uuid4());started=time.time();save(a/'intent.json',{**meta,'request_sha256':digest,'client_request_id':request_id,'started_at':started,'attempt':attempt,'retry':retry})
     try:
      if not hasattr(self.local,'session'):self.local.session=requests.Session()
      res=self.local.session.post(url,data=wire,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'},timeout=(30,1800))
      if not res.ok:
       save(a/f'http-error-{retry}.json',{'status':res.status_code,'message':res.text[:2000],'at':time.time()})
       if res.status_code in [400,401,403,404]:self.fatal.set()
       if res.status_code in [429,500,502,503,504] and retry<5:time.sleep(min(60,5*2**retry));continue
       save(d/'error.json',{'kind':'http','status':res.status_code});return 'error'
      response=res.json();save(a/'response.json',response);save(a/'receipt.json',{'http_status':res.status_code,'response_id':response.get('responseId'),'latency_seconds':time.time()-started,'completed_at':time.time()});break
     except Exception as err:
      if isinstance(err,requests.exceptions.ReadTimeout):
       save(a/'transport-error.json',{'kind':'read_timeout','type':type(err).__name__,'error':str(err)[:300],'at':time.time(),'response_received':False,'retry_policy':'same payload, bounded by the unchanged two-attempt limit; possible server completion without received output'})
       break
      save(d/'error.json',{'kind':'uncertain_request','type':type(err).__name__,'error':str(err)[:300],'automatic_retry':False});return 'uncertain'
   if response is None and (a/'transport-error.json').exists():continue
   try:
    candidates=response.get('candidates',[]);assert len(candidates)==1,('candidate count',len(candidates),response.get('promptFeedback'))
    candidate=candidates[0];assert candidate.get('finishReason')=='STOP',('incomplete',candidate.get('finishReason'))
    assert response.get('modelVersion','').startswith(self.config['model'])
    text=''.join(c.get('text','') for c in candidate.get('content',{}).get('parts',[]) if not c.get('thought'))
    value=json.loads(text);save(a/'parsed.json',value);warnings=self.validate(x,step,value)
    save(d/'valid.json',{**meta,'output':value,'response_id':response.get('responseId'),'model':response['modelVersion'],'usage':response.get('usageMetadata',{}),'request_sha256':digest,'attempt':attempt,'citation_warnings':warnings,'completed_at':time.time()})
    if (d/'error.json').exists():(d/'error.json').rename(d/('resolved-error-'+str(time.time_ns())+'.json'))
    return 'completed'
   except Exception as err:save(a/'invalid.json',{'error':str(err)[:1200],'retry_policy':'same frozen prompt/schema/inputs, no corrective feedback or labels'})
  save(d/'error.json',{'kind':'validation_attempts_exhausted','automatic_retry':False});return 'invalid'
 def report(self):
  summary=super().report();usage=collections.Counter()
  for p in (R/'runs').glob('*/*/attempt-*/response.json'):
   u=read(p).get('usageMetadata') or {};usage['responses']+=1
   for key in ['promptTokenCount','candidatesTokenCount','thoughtsTokenCount','totalTokenCount','cachedContentTokenCount']:usage[key]+=u.get(key,0)
  summary.update(model=self.config['model'],provider='vertex',usage=dict(usage),fatal=self.fatal.is_set());save(R/'progress.json',summary);return summary

def main():
 p=argparse.ArgumentParser();p.add_argument('--image-index',default=str(R/'image-index.json'));p.add_argument('--workers',type=int,default=48);p.add_argument('--limit',type=int,default=0);p.add_argument('--report',action='store_true');p.add_argument('--skip-first',type=int,default=0);p.add_argument('--job-name',default='main');a=p.parse_args();run=Runner(a)
 if a.report:print(json.dumps(run.report()));return
 run.verify();run.credentials()
 with (R/('run.lock' if a.job_name=='main' else 'run-'+a.job_name+'.lock')).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);save(R/('process.json' if a.job_name=='main' else 'process-'+a.job_name+'.json'),{'pid':os.getpid(),'status':'running','workers':a.workers,'limit':a.limit,'started_at':time.time()})
  result=run.run();save(R/('process.json' if a.job_name=='main' else 'process-'+a.job_name+'.json'),{'pid':os.getpid(),'status':'complete' if result['complete'] else 'incomplete','ended_at':time.time()});print(json.dumps(result),flush=True)
if __name__=='__main__':main()
