"""Full-population Neon HIGH, visible-issue discovery followed by attribution."""
import base64, collections, concurrent.futures, hashlib, json, os, re, threading, time
from pathlib import Path
import boto3, google.auth, google.auth.transport.requests, requests
from jsonschema import Draft202012Validator

R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
C=read(R/'config.json');ROWS=read(R/'inputs.json')
SP={s:(R/'prompts'/f'{s}_system.txt').read_text() for s in C['steps']}
SCHEMAS={s:read(R/'prompts'/f'{s}_schema.json') for s in C['steps']}
assert sha((R/'inputs.json').read_bytes())==C['inputs_sha256']
for name,h in C['prompts_sha256'].items():assert sha((R/'prompts'/name).read_bytes())==h
ANCHORS={'minor':3,'moderate':8,'major':12,'critical':20}
STOP=threading.Event();AUTH_LOCK=threading.Lock();LOCAL=threading.local()
os.environ.update(GOOGLE_CLOUD_PROJECT=C['project'],GOOGLE_CLOUD_LOCATION=C['location'],GOOGLE_GENAI_USE_VERTEXAI='True')
CREDS,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])

def token():
 with AUTH_LOCK:
  if not CREDS.valid:CREDS.refresh(google.auth.transport.requests.Request())
  return CREDS.token

def image_file(x):return R/'images'/(x['sample_id']+'.png')
def prepare_images():
 client=None
 missing=any(not image_file(x).exists() for x in ROWS)
 if missing:client=boto3.Session(profile_name='corp_core-cn-readwrite').client('s3')
 def one(x):
  p=image_file(x);p.parent.mkdir(exist_ok=True)
  if p.exists() and sha(p.read_bytes())==x['image_sha256']:return
  bucket,key=x['image_s3'][5:].split('/',1);tmp=p.with_suffix('.tmp')
  client.download_file(bucket,key,str(tmp));assert sha(tmp.read_bytes())==x['image_sha256'];tmp.replace(p)
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,ROWS))
 save(R/'input-audit.json',{'samples':len(ROWS),'original_images_verified':True,'inputs_sha256':C['inputs_sha256'],'at':time.time()})

def cost(u,cold=False):
 inp=u.get('promptTokenCount',0);cache=0 if cold else u.get('cachedContentTokenCount',0)
 out=u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0)
 return ((inp-cache)*3+cache*.15+out*15)/1e6

def pointer_get(obj,p):
 if p=='':return obj
 assert p.startswith('/')
 for part in p[1:].split('/'):
  key=part.replace('~1','/').replace('~0','~')
  obj=obj[int(key)] if isinstance(obj,list) else obj[key]
 return obj

def validate(x,step,out,upstream):
 Draft202012Validator(SCHEMAS[step]).validate(out);warnings=[]
 if step=='01_image':
  ids=[i['id'] for i in out['issues']]
  assert len(ids)==len(set(ids)) and all(re.fullmatch(r'I\d+',i) for i in ids)
  assert any(v is not None for v in out['visual'].values())
  for i in out['issues']:
   if i['bbox']:assert i['bbox'][0]<i['bbox'][2] and i['bbox'][1]<i['bbox'][3]
   if i['query_quote'] and i['query_quote'] not in x['query']:warnings.append({'id':i['id'],'reason':'query_quote_not_exact','blocks_charge':False})
  return warnings
 source={i['id'] for i in upstream['issues']};used=[];ids=[];roots=[]
 for event in out['events']:
  eid=event['id'];ids.append(eid);roots.append(event['root_cause_key'])
  assert event['source_issue_ids'] and set(event['source_issue_ids'])<=source
  used.extend(event['source_issue_ids'])
  owner=event['owner']
  if owner in ['text2md','planner','renderer']:assert event['owner_candidates']==[owner]
  if owner=='shared':assert len(set(event['owner_candidates']))>=2
  for ev in event['evidence']:
   valid=True;src=ev['source'];q=ev['quote'];p=ev['pointer']
   if src=='query':valid=bool(q) and q in x['query']
   elif src=='markdown':
    match=re.fullmatch(r'L(\d+)(?:-L?(\d+))?',p)
    if not match:valid=False
    else:
     a,b=int(match[1]),int(match[2] or match[1]);lines=x['markdown'].splitlines()
     valid=1<=a<=b<=len(lines) and bool(q) and q in '\n'.join(lines[a-1:b])
   elif src=='json':
    try:
     value=pointer_get(x['json'],p)
     texts=[value] if isinstance(value,str) else [json.dumps(value,ensure_ascii=False),json.dumps(value,ensure_ascii=False,separators=(',',':'))]
     valid=bool(q) and any(q in t or re.sub(r'\s+','',q) in re.sub(r'\s+','',t) for t in texts)
    except (KeyError,IndexError,ValueError,TypeError,AssertionError):valid=False
   else:valid=q=='' and bool(ev['observation_zh'])
   if not valid:warnings.append({'id':eid,'reason':'unverified_evidence','source':src,'pointer':p,'blocks_charge':True})
  sources={e['source'] for e in event['evidence']}
  needed={'image'}|({'query'} if owner=='text2md' else {'markdown','json'} if owner=='planner' else {'json'} if owner=='renderer' else set())
  if not needed<=sources:warnings.append({'id':eid,'reason':'missing_required_source_evidence','blocks_charge':True})
 for r in out['rejected_issues']:used.append(r['issue_id'])
 assert collections.Counter(used)==collections.Counter(source),'Every input I must have exactly one disposition'
 assert len(ids)==len(set(ids)) and all(re.fullmatch(r'U\d+',i) for i in ids)
 assert len(roots)==len(set(roots)),'Repeated root cause'
 return warnings

def call(x,level,step,upstream=None):
 d=R/'runs'/level/x['sample_id']/step
 data={'query':x['query']}
 if step=='02_union':data.update(markdown_lines=[{'line':i+1,'text':line} for i,line in enumerate(x['markdown'].splitlines())],planner_json=x['json'],planner_canvas=x['canvas'],image_dimensions=x['image_dimensions'],json_bbox_order=x['source']['bbox_order'],image_issues=upstream['issues'])
 b=image_file(x).read_bytes();assert sha(b)==x['image_sha256']
 payload={'systemInstruction':{'parts':[{'text':SP[step]}]},'contents':[{'role':'user','parts':[{'text':json.dumps(data,ensure_ascii=False,separators=(',',':'))},{'inlineData':{'mimeType':'image/png','data':base64.b64encode(b).decode()}}]}],
 'generationConfig':{'thinkingConfig':{'thinkingLevel':level},'maxOutputTokens':C['max_output_tokens'],'temperature':C['temperature'],'mediaResolution':C['media_resolution'],'responseMimeType':'application/json','responseJsonSchema':SCHEMAS[step]}}
 digest=sha(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode())
 if (d/'valid.json').exists():
  v=read(d/'valid.json');assert v['request_sha256']==digest;return v
 if not hasattr(LOCAL,'http'):LOCAL.http=requests.Session()
 for attempt in range(1,C['max_attempts']+1):
  if STOP.is_set():return None
  a=d/f'attempt-{attempt:02d}'
  if (a/'receipt.json').exists() or (a/'error.json').exists():continue
  started=time.time();save(a/'intent.json',{'model':C['model'],'thinking_level':level,'step':step,'sample_id':x['sample_id'],'request_sha256':digest,'input_fields':list(data)+['image'],'image_sha256':x['image_sha256'],'prompt_sha256':C['prompts_sha256'][step+'_system.txt'],'upstream_output_sha256':sha(json.dumps(upstream,sort_keys=True,ensure_ascii=False).encode()) if upstream is not None else None,'started_at':started,'old_judgments_supplied':False})
  raw=None
  try:
   url=f"https://aiplatform.googleapis.com/v1/projects/{C['project']}/locations/global/publishers/google/models/{C['model']}:generateContent"
   response=LOCAL.http.post(url,json=payload,headers={'Authorization':'Bearer '+token()},timeout=(30,C['read_timeout_seconds']))
   if response.status_code!=200:
    save(a/'error.json',{'kind':'http','status':response.status_code,'body':response.text[:3000],'elapsed':time.time()-started})
    if response.status_code in [401,403]:STOP.set();return None
    if response.status_code not in [429,500,502,503,504]:return None
    time.sleep(min(60,C.get('retry_backoff_base_seconds',2)*attempt));continue
   raw=response.json();save(a/'response.json',raw)
   usage=raw.get('usageMetadata',{});receipt={'usage':usage,'estimated_usd':cost(usage),'cold_estimated_usd':cost(usage,True),'elapsed_seconds':time.time()-started,'model_version':raw.get('modelVersion'),'response_id':raw.get('responseId'),'finished_at':time.time()}
   save(a/'receipt.json',receipt)
   assert str(raw.get('modelVersion','')).startswith(C['model'])
   candidates=raw.get('candidates',[]);assert len(candidates)==1 and candidates[0].get('finishReason')=='STOP',str([(x.get('finishReason')) for x in candidates])
   txt=''.join(p.get('text','') for p in candidates[0].get('content',{}).get('parts',[]) if not p.get('thought'))
   out=json.loads(txt);warnings=validate(x,step,out,upstream)
   result={'output':out,'warnings':warnings,'receipt':receipt,'request_sha256':digest,'attempt':attempt,'step':step,'sample_id':x['sample_id'],'thinking_level':level}
   save(d/'valid.json',result);return result
  except Exception as e:
   save(a/'error.json',{'kind':'response_validation' if raw else 'transport_or_auth','type':type(e).__name__,'error':str(e)[:3000],'elapsed':time.time()-started,'usage_unavailable':raw is None})
   if type(e).__name__=='RefreshError':STOP.set();return None
 return None

def task(item):
 x,level=item
 try:
  image=call(x,level,'01_image')
  if image is None:return False
  union=call(x,level,'02_union',image['output'])
  if union is None:return False
  vis=[v for v in image['output']['visual'].values() if v is not None];aes=sum(vis)/len(vis)
  blocked={w['id'] for w in union['warnings'] if w['blocks_charge']};charges=[]
  for e in union['output']['events']:
   charged=e['validity']=='confirmed' and e['attribution_confidence']=='high' and e['owner'] in ['text2md','planner','renderer'] and e['id'] not in blocked
   charges.append({'event_id':e['id'],'owner':e['owner'],'points_anchor':ANCHORS[e['severity']],'charged_points':ANCHORS[e['severity']] if charged else 0,'charge_blocked_by_evidence':e['id'] in blocked})
  scores={'alignment':image['output']['alignment'],'aes':aes,'global':(image['output']['alignment']+aes)/2,'stage':{s:max(0,100-sum(c['charged_points'] for c in charges if c['owner']==s)) for s in ['text2md','planner','renderer']},'charges':charges}
  result={'sample_id':x['sample_id'],'uid':x['uid'],'bench':x['bench'],'level':level,'model':C['model'],'image':image,'union':union,'scores':scores,'cost_successful_usd':sum(v['receipt']['estimated_usd'] for v in [image,union]),'cost_cold_usd':sum(v['receipt']['cold_estimated_usd'] for v in [image,union])}
  save(R/'results'/level/(x['sample_id']+'.json'),result)
  print(json.dumps({'sample':x['sample_id'],'level':level,'complete':True,'issues':len(image['output']['issues']),'events':len(union['output']['events']),'cost':result['cost_successful_usd']}),flush=True)
  return True
 except Exception as e:
  save(R/'errors'/level/(x['sample_id']+'.json'),{'type':type(e).__name__,'error':str(e)[:1500]});return False

if __name__=='__main__':
 import fcntl
 lock=(R/'runner.lock').open('w')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 save(R/'process.json',{'pid':os.getpid(),'status':'preparing','at':time.time()})
 try:
  token();prepare_images()
  save(R/'process.json',{'pid':os.getpid(),'status':'running','at':time.time()})
  pilot=[(ROWS[0],level) for level in C['thinking_levels']]
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:ok=list(pool.map(task,pilot))
  save(R/'pilot.json',{'levels':dict(zip(C['thinking_levels'],ok)),'at':time.time()})
  if not all(ok):raise RuntimeError('Pilot incomplete; inspect exact errors before expanding')
  jobs=[(x,level) for x in ROWS[1:] for level in C['thinking_levels']]
  with concurrent.futures.ThreadPoolExecutor(max_workers=C['workers']) as pool:statuses=list(pool.map(task,jobs))
  save(R/'process.json',{'pid':os.getpid(),'status':'complete' if all(statuses) else 'partial','completed':sum(statuses)+sum(ok),'expected':len(ROWS)*len(C['thinking_levels']),'at':time.time()})
 except Exception as e:
  save(R/'process.json',{'pid':os.getpid(),'status':'blocked' if type(e).__name__=='RefreshError' else 'failed','type':type(e).__name__,'error':str(e)[:2500],'at':time.time()})
  raise
