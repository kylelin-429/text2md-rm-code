"""V19: image-only pair inventory followed by two isolated MD-attribution calls."""
import argparse,base64,concurrent.futures,fcntl,hashlib,json,math,os,random,sys,time,urllib.error,urllib.request,uuid
from pathlib import Path
R=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def wire(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
def validate_schema(x,s,path='$'):
 t=s['type'];ok={'object':isinstance(x,dict),'array':isinstance(x,list),'string':isinstance(x,str),'integer':type(x)==int,'number':type(x) in (int,float),'boolean':type(x)==bool,'null':x is None}[t];assert ok,(path,'type',t)
 if 'enum' in s:assert x in s['enum'],(path,'enum')
 if isinstance(x,dict):
  assert set(x)==set(s['required']),(path,'keys')
  for k,v in x.items():validate_schema(v,s['properties'][k],path+'.'+k)
 elif isinstance(x,list):
  for i,v in enumerate(x):validate_schema(v,s['items'],path+'/'+str(i))

def validate_value(value,schema,kind,p,slot=None,inventory=None):
 validate_schema(value,schema)
 if kind=='image_pair':
  for label in ['A','B']:
   for group,prefix,sign in [('strengths','S',1),('issues','I',-1)]:
    rows=value[label][group];assert len(rows)<=6,'too many items';assert [x['id'] for x in rows]==[f'{prefix}{i+1:02d}' for i in range(len(rows))],'item IDs'
    for x in rows:
     assert x['points']*sign>0,'wrong sign'
     assert not x['query_quote'] or x['query_quote'] in p['query'],('query quote not exact',label,x['id'])
     assert all(x[k].strip() for k in ['title_zh','visual_observation_zh','importance_reason_zh'])
 else:
  md=p['candidates'][slot]['markdown'];assert inventory is not None
  for group in ['strengths','issues']:
   rows=value[group];source=inventory[group];assert [x['id'] for x in rows]==[x['id'] for x in source],('inventory changed',group)
   for x,orig in zip(rows,source):
    w=orig['points'];v=x['md_points'];assert x['original_points']==w,('points changed',x['id']);assert 0<=v/w<=1,('bad contribution',x['id'])
    status=x['status']
    if status=='full':assert v==w
    elif status=='partial':assert 0<abs(v)<abs(w)
    else:assert v==0
    if status in ['full','partial']:assert x['md_evidence'],('missing evidence',x['id'])
    for e in x['md_evidence']:assert e['quote'] and e['quote'] in md,('MD quote not exact',x['id'])
    assert x['attribution_reason_zh'].strip()
 return value

class Runner:
 def __init__(self,image_roots,env_file):
  self.config=read(R/'config.json');self.pairs=read(R/'input-pairs.json');assert len(self.pairs)==52
  for rel,h in read(R/'frozen.json').items():assert sha((R/rel).read_bytes())==h,('frozen artifact changed',rel)
  assert sha((R/'input-pairs.json').read_bytes())==self.config['input_sha256']
  self.expected={c['image_sha256'] for p in self.pairs for c in p['candidates'].values()};self.index={}
  for root in image_roots:
   root=Path(root)
   for path in root.rglob('*.png'):
    if path.stem in self.expected and path.stem not in self.index:self.index[path.stem]=path
  self.missing=sorted(self.expected-set(self.index));self.env_file=Path(env_file);self.key=None
 def verify(self):
  assert not self.missing,('missing image count',len(self.missing),self.missing)
  for digest,path in self.index.items():
   raw=path.read_bytes();assert sha(raw)==digest and raw.startswith(b'\x89PNG\r\n\x1a\n')
  save(R/'input-audit.json',{'pairs':52,'images_verified':len(self.index),'input_fields':list(self.pairs[0]),'candidate_fields':list(self.pairs[0]['candidates']['a']),'json_plans_supplied':False,'human_labels_supplied':False,'prior_teacher_outputs_supplied':False,'manual_review_supplied':False,'at':time.time()})
 def credentials(self):
  env=dict(l.strip().split('=',1) for l in self.env_file.read_text().splitlines() if l.strip() and not l.startswith('#'));assert env['OPENAI_BASE_URL']=='https://api.openai.com/v1';self.key=env['OPENAI_API_KEY'].strip();assert self.key.startswith('sk-');save(R/'credential-provenance.json',{'base_url':env['OPENAI_BASE_URL'],'fingerprint':sha(self.key.encode())[:12],'secret_file':str(self.env_file)})
 def directory(self,kind,p,slot=None):return R/'runs'/p['pair_id']/(kind if kind=='image_pair' else 'md_'+slot)
 def image(self,c):
  raw=self.index[c['image_sha256']].read_bytes();assert sha(raw)==c['image_sha256'];return {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(raw).decode(),'detail':'high'}
 def payload(self,kind,p,slot=None):
  stem='image_pair' if kind=='image_pair' else 'md_attribution';system=(R/f'prompts/{stem}_system.txt').read_text();schema=read(R/f'prompts/{stem}_schema.json');dep=None;inventory=None
  if kind=='image_pair':
   content=[{'type':'input_text','text':json.dumps({'original_request':p['query'],'instruction':'Inspect Image A followed by Image B. Return standalone evidence inventories only.'},ensure_ascii=False)}]
   for label,s in [('A','a'),('B','b')]:content.extend([{'type':'input_text','text':'Image '+label},self.image(p['candidates'][s])])
   meta={'kind':kind,'pair_id':p['pair_id'],'input_fields':['query','image_A','image_B'],'canonical_order':['a','b'],'image_sha256':{s:c['image_sha256'] for s,c in p['candidates'].items()}}
  else:
   source=self.directory('image_pair',p)/'valid.json';raw=read(source);inventory=raw['evaluation'][slot.upper()];dep=sha(wire(inventory))
   task={'original_request':p['query'],'candidate_markdown':p['candidates'][slot]['markdown'],'frozen_image_inventory':inventory,'following_image':'the single candidate being reviewed'}
   content=[{'type':'input_text','text':json.dumps(task,ensure_ascii=False)},self.image(p['candidates'][slot])]
   meta={'kind':kind,'pair_id':p['pair_id'],'slot':slot,'input_fields':list(task)+['single_image'],'inventory_sha256':dep,'inventory_response_id':raw['response_id'],'md_sha256':sha(p['candidates'][slot]['markdown'].encode()),'image_sha256':p['candidates'][slot]['image_sha256'],'other_candidate_supplied':False}
  body={'model':self.config['model'],'reasoning':{'effort':self.config['reasoning']},'max_output_tokens':self.config['max_output_tokens'][stem],'store':False,'input':[{'role':'system','content':system},{'role':'user','content':content}],'text':{'format':{'type':'json_schema','name':'image_inventory' if kind=='image_pair' else 'markdown_attribution','strict':True,'schema':schema}}}
  return body,schema,meta,inventory
 def call(self,kind,p,slot=None):
  d=self.directory(kind,p,slot);d.mkdir(parents=True,exist_ok=True)
  if (d/'valid.json').exists():return 'cached'
  try:
   body,schema,meta,inventory=self.payload(kind,p,slot);payload=wire(body);digest=sha(payload)
   for attempt_num in range(3):
    a=d/f'attempt-{attempt_num+1:02d}';a.mkdir(exist_ok=True)
    if (a/'invalid.json').exists():continue
    if (a/'intent.json').exists():
     assert read(a/'intent.json')['request_sha256']==digest,'changed paid request'
     if not (a/'response.json').exists():return 'needs_inspection'
     raw=read(a/'response.json')
    else:
     intent={**meta,'request_sha256':digest,'client_request_id':str(uuid.uuid4()),'at':time.time(),'prompt_sha256':sha(body['input'][0]['content'].encode())};save(a/'intent.json',intent)
     for retry in range(7):
      req=urllib.request.Request('https://api.openai.com/v1/responses',data=payload,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json','X-Client-Request-Id':intent['client_request_id']},method='POST')
      try:
       with urllib.request.urlopen(req,timeout=900) as resp:
        raw=json.loads(resp.read());save(a/'response.json',raw);save(a/'receipt.json',{'at':time.time(),'status':resp.status,'request_id':resp.headers.get('x-request-id')})
       break
      except urllib.error.HTTPError as err:
       # API errors are recorded privately; never print request body or credentials.
       message=err.read().decode(errors='replace')[:1500];save(a/f'http-error-{retry}.json',{'status':err.code,'message':message,'at':time.time()})
       if err.code!=429 or retry==6:raise RuntimeError('API HTTP '+str(err.code))
       time.sleep(min(60,5*2**retry))
    try:
     assert raw.get('status')=='completed',('incomplete response',raw.get('status'),raw.get('incomplete_details'))
     assert raw.get('model','').startswith(self.config['model']),'unexpected model'
     text=''.join(c['text'] for o in raw.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
     value=validate_value(json.loads(text),schema,kind,p,slot,inventory)
     save(d/'valid.json',{**meta,'evaluation':value,'response_id':raw['id'],'model':raw['model'],'usage':raw.get('usage',{}),'attempt':attempt_num+1,'request_sha256':digest,'at':time.time()});return 'completed'
    except Exception as err:
     save(a/'invalid.json',{'error':str(err)[:1000],'at':time.time(),'retry_policy':'same frozen prompt/schema/input; no human labels or corrective feedback added'})
   return 'invalid'
  except Exception as err:
   save(d/'error.json',{'type':type(err).__name__,'error':str(err)[:1200],'at':time.time()});return 'error'
 def report(self):
  pairs=[];counts={'image_pair':0,'md_attribution':0};status=collections_counter();usage=collections_counter()
  for p in self.pairs:
   pid=p['pair_id'];row={'pair_id':pid};image=self.directory('image_pair',p)/'valid.json'
   if image.exists():
    inv=read(image)['evaluation'];counts['image_pair']+=1;row['image_scores']={s:100+sum(x['points'] for group in ['strengths','issues'] for x in inv[s.upper()][group]) for s in ['a','b']}
   attrs={}
   for s in ['a','b']:
    path=self.directory('md_attribution',p,s)/'valid.json'
    if path.exists():
     v=read(path)['evaluation'];counts['md_attribution']+=1;items=[x for g in ['strengths','issues'] for x in v[g]];attrs[s]={'score':100+sum(x['md_points'] for x in items),'statuses':dict(collections_counter(x['status'] for x in items)),'attributed_items':sum(x['status'] in ['full','partial'] for x in items),'total_items':len(items)};status.update(x['status'] for x in items)
   row['attribution']=attrs;row['complete']=len(attrs)==2
   if row['complete']:
    delta=attrs['a']['score']-attrs['b']['score'];row.update(md_delta=delta,md_winner='a' if delta>0 else 'b' if delta<0 else 'tie')
   pairs.append(row)
  for path in (R/'runs').glob('*/*/attempt-*/response.json'):
   z=read(path).get('usage') or {};usage['responses']+=1
   for k in ['input_tokens','output_tokens']:usage[k]+=z.get(k,0)
   usage['cached_tokens']+=(z.get('input_tokens_details') or {}).get('cached_tokens',0);usage['reasoning_tokens']+=(z.get('output_tokens_details') or {}).get('reasoning_tokens',0)
  uncertain_requests=[]
  for path in (R/'runs').glob('*/*/attempt-*/intent.json'):
   if not (path.parent/'response.json').exists():uncertain_requests.append(str(path.relative_to(R)))
  summary={'updated_at':time.time(),'expected_pairs':52,'complete_pairs':sum(p['complete'] for p in pairs),'valid_calls':counts,'expected_calls':156,'item_attribution_statuses':dict(status),'usage':dict(usage),'requests_without_response_count':len(uncertain_requests),'complete':sum(p['complete'] for p in pairs)==52};save(R/'progress.json',summary);save(R/'predictions.json',pairs);return summary
 def execute(self,pairs,workers):
  tasks={};seq=list(pairs);random.Random(20261203).shuffle(seq)
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
   for p in seq:tasks[pool.submit(self.call,'image_pair',p)]=('image_pair',p,None)
   last=0
   while tasks:
    done,_=concurrent.futures.wait(tasks,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
    for f in done:
     kind,p,slot=tasks.pop(f);result=f.result();print(json.dumps({'event':result,'kind':kind,'pair_id':p['pair_id'],'slot':slot,'at':time.time()}),flush=True)
     if kind=='image_pair' and result in ['cached','completed']:
      for s in ['a','b']:tasks[pool.submit(self.call,'md_attribution',p,s)]=('md_attribution',p,s)
    if time.time()-last>20:
     print(json.dumps({'progress':self.report()}),flush=True);last=time.time()
  return self.report()

def collections_counter(*args):
 from collections import Counter
 return Counter(*args)
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['verify','preflight','all','report']);a.add_argument('--image-root',action='append',required=True);a.add_argument('--env-file',default=str(Path.home()/'.config/md-teacher-1202/api.env'));a.add_argument('--workers',type=int,default=16);args=a.parse_args();ex=Runner(args.image_root,args.env_file)
 if args.stage=='report':print(json.dumps(ex.report()));return
 ex.verify()
 if args.stage=='verify':print('Verified 52 pairs and 104 original PNGs. No labels or render JSON in payloads.');return
 ex.credentials()
 with (R/'run.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);save(R/'process.json',{'pid':os.getpid(),'status':'running','stage':args.stage,'at':time.time()})
  summary=ex.execute(ex.pairs[:2] if args.stage=='preflight' else ex.pairs,args.workers);target=2 if args.stage=='preflight' else 52;complete=summary['complete_pairs']==target;save(R/'process.json',{'pid':os.getpid(),'status':'complete' if complete else 'incomplete','stage':args.stage,'at':time.time()});assert complete,'Some calls need inspection; see private run receipts.'
if __name__=='__main__':main()
