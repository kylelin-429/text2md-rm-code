"""Four isolated teacher calls. No manual verdicts or historical scores enter payloads."""
from scoring import aggregate_image
import base64,concurrent.futures,hashlib,json,os,sys,time,urllib.request,urllib.error,uuid
from pathlib import Path
R=Path(__file__).resolve().parent
STEPS=['01_md','02_json','03_image','04_attribution']
MODEL='gpt-6.1-sol'
IMAGE=R.parent/'inputs/image.png'
EXPECTED_IMAGE='e54990a7e6e1db61bb9108eb4657a6e7ea8a84ac6f8031aa2895123debf1ca98'
POINTS={'critical':20,'major':12,'moderate':8,'minor':3}
CITATION_ADAPTER_WARNINGS=[]
def sha(x):return hashlib.sha256(x).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def wire(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
def pointer(x,p):
 if not p:return x
 for k in p.lstrip('/').split('/'):
  k=k.replace('~1','/').replace('~0','~');x=x[int(k)] if isinstance(x,list) else x[k]
 return x

def evidence_check(e,allowed,raw):
 assert e['source'] in allowed,('unexpected evidence source',e['source'])
 if e['source']=='image':return
 if e['source']=='json':
  if e['pointer'].lstrip('/').startswith('canvas_dimensions'):
   v=pointer({'canvas_dimensions':raw['canvas']},e['pointer'])
   CITATION_ADAPTER_WARNINGS.append('Teacher labeled external canvas_dimensions as source=json; verified against separately supplied canvas metadata, not the planner JSON. Raw teacher output preserved.')
  else:v=pointer(raw['json'],e['pointer'])
  candidates=[v] if isinstance(v,str) else [json.dumps(v,ensure_ascii=False),json.dumps(v,ensure_ascii=False,separators=(',',':'))]
 else:candidates=[raw[e['source']]]
 assert e['quote'] and any(e['quote'] in c for c in candidates),('quote not exact',e['source'],e['pointer'],e['quote'][:80])

def validate(step,x,raw,priors=None):
 allowed={'01_md':{'query','markdown'},'02_json':{'markdown','json'},'03_image':{'query','image'},'04_attribution':{'query','markdown','json','image'}}[step]
 issues=x.get('issues',x.get('events',[]));ids=[i['id'] for i in issues];assert len(ids)==len(set(ids))
 for item in issues:
  assert item['evidence'],('no evidence',item['id'])
  for e in item['evidence']:evidence_check(e,allowed,raw)
  box=item['region_xyxy_1000']
  if box:assert len(box)==4 and 0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000
 if step=='03_image':
  for m in [x['alignment'],*x['visual_dimensions'].values()]:
   assert set(m['issue_ids'])<=set(ids)
   if 'applicable' in m:assert (m['score'] is not None)==m['applicable']
  aggregate_image(x)
 if step=='04_attribution':
  required=[i['id'] for p in priors.values() for i in p['issues']];used=[i for e in issues for i in e['source_issue_ids']]
  assert sorted(used)==sorted(required),('source issue coverage',required,used)
  roots=[e['root_cause_group'] for e in issues];assert len(roots)==len(set(roots))
  for e in issues:
   if e['owner'] in ['text2md','planner','renderer']:assert e['owner_candidates']==[e['owner']]
   if e['added_at_merge']:assert not e['source_issue_ids']
   if e['validity']=='confirmed':assert e['owner_candidates'] or e['owner']=='none'


def payload(step,raw,priors=None):
 data={
 '01_md':{'query':raw['query'],'markdown':raw['markdown']},
 '02_json':{'markdown':raw['markdown'],'json':raw['json'],'canvas_dimensions':raw['canvas']},
 '03_image':{'query':raw['query']},
 }.get(step)
 if step=='04_attribution':data={'query':raw['query'],'markdown':raw['markdown'],'json':raw['json'],'canvas_dimensions':raw['canvas'],'independent_checks':priors}
 content=[{'type':'input_text','text':json.dumps(data,ensure_ascii=False)}]
 if step in ['03_image','04_attribution']:
  image=IMAGE.read_bytes();assert sha(image)==EXPECTED_IMAGE
  content.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(image).decode(),'detail':'high'})
 sys_prompt=(R/'prompts'/f'{step}_system.txt').read_text()
 body={'model':MODEL,'reasoning':{'effort':'high'},'max_output_tokens':20000,'store':False,'input':[{'role':'system','content':sys_prompt},{'role':'user','content':content}],'text':{'format':{'type':'json_schema','name':'unified_rm_'+step,'strict':True,'schema':load(R/'prompts'/f'{step}_schema.json')}}}
 return body,{'inputs':list(data)+(['image'] if step in ['03_image','04_attribution'] else []),'model_requested':MODEL,'reasoning':'high','prompt_sha256':sha(sys_prompt.encode()),'image_sha256':EXPECTED_IMAGE if step in ['03_image','04_attribution'] else None,'old_scores_supplied':False,'manual_issues_supplied':False}

def call(step,raw,key,priors=None):
 directory=R/'runs'/step;directory.mkdir(parents=True,exist_ok=True)
 body,meta=payload(step,raw,priors);data=wire(body);meta.update(request_sha256=sha(data),client_request_id=str(uuid.uuid4()),started_at=time.time())
 if (directory/'valid.json').exists():return load(directory/'valid.json')['output']
 if (directory/'intent.json').exists():
  assert load(directory/'intent.json')['request_sha256']==meta['request_sha256'],'Changed request under same run'
  assert (directory/'response.json').exists(),'Uncertain paid request; inspect before retry'
  response=load(directory/'response.json')
 else:
  save(directory/'intent.json',meta)
  request=urllib.request.Request('https://api.openai.com/v1/responses',data=data,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','X-Client-Request-Id':meta['client_request_id']},method='POST')
  try:
   with urllib.request.urlopen(request,timeout=900) as result:
    response=json.loads(result.read());save(directory/'response.json',response);save(directory/'receipt.json',{'http_status':result.status,'request_id':result.headers.get('x-request-id'),'completed_at':time.time(),'latency_seconds':time.time()-meta['started_at']})
  except urllib.error.HTTPError as e:
   save(directory/'http-error.json',{'status':e.code,'message':e.read().decode(errors='replace')[:2500]});raise RuntimeError('API HTTP '+str(e.code))
 assert response.get('status')=='completed',response.get('incomplete_details')
 text=''.join(c['text'] for o in response.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
 value=json.loads(text)
 save(directory/'parsed.json',value)
 try:validate(step,value,raw,priors)
 except Exception as e:
  save(directory/'validation-error.json',{'error':str(e),'automatic_retry':False});raise
 save(directory/'valid.json',{'output':value,'model_returned':response['model'],'response_id':response['id'],'usage':response.get('usage',{}),'request_sha256':meta['request_sha256']})
 print(json.dumps({'step':step,'status':'completed','issues':len(value.get('issues',value.get('events',[]))),'usage':response.get('usage',{})},ensure_ascii=False),flush=True)
 return value


def calculate(priors,final):
 known={s:0 for s in ['text2md','planner','renderer']};pool=[];audit=[]
 for e in final['events']:
  p=POINTS[e['severity']];charged=False
  if e['validity']=='confirmed':
   if e['owner'] in known and e['attribution_confidence']=='high':known[e['owner']]+=p;charged=True
   elif e['owner']!='none':pool.append({'event_id':e['id'],'points':p,'candidate_stages':e['owner_candidates']})
  audit.append({'event_id':e['id'],'points_anchor':p,'confirmed_charge':p if charged else 0,'charged_to':e['owner'] if charged else None,'status':'confirmed' if charged else 'unresolved' if any(p['event_id']==e['id'] for p in pool) else 'not_charged'})
 scores={s:{'confirmed_penalty':known[s],'upper_score':max(0,100-known[s]),'lower_score_if_candidate_unresolved_assigned':max(0,100-known[s]-sum(p['points'] for p in pool if s in p['candidate_stages']))} for s in known}
 img=priors['03_image'];visual=[m['score'] for m in img['visual_dimensions'].values() if m['applicable']]
 return {'stage_scores':scores,'deduplicated_penalties':audit,'unresolved_pool':pool,'shared_pool_note':'Each unresolved event has one penalty budget; do not simultaneously add all stage worst-case endpoints.','image_scores':aggregate_image(img),'image_score_requires_review':bool(final['image_review_concerns']),'provisional_local_checks':{s:{'confirmed_issue_count':sum(i['certainty']=='confirmed' for i in v['issues']),'risk_count':sum(i['certainty']=='risk' for i in v['issues'])} for s,v in priors.items()},'penalty_anchors':POINTS}


def main():
 raw={'query':(R.parent/'inputs/query.txt').read_text().strip(),'markdown':(R.parent/'inputs/markdown.md').read_text(),'json':load(R.parent/'inputs/planner.json'),'canvas':load(R.parent/'inputs/canvas.json')}
 assert sha(IMAGE.read_bytes())==EXPECTED_IMAGE
 env_file=Path.home()/'.config/unified-rm-v1/api.env'
 env=dict(l.strip().split('=',1) for l in env_file.read_text().splitlines() if l.strip() and not l.startswith('#'))
 assert env['OPENAI_BASE_URL']=='https://api.openai.com/v1';key=env['OPENAI_API_KEY'].strip();assert key.startswith('sk-')
 frozen={str(p.relative_to(R.parent)):sha(p.read_bytes()) for folder in [R.parent/'inputs',R/'prompts'] for p in folder.glob('*') if p.is_file()}
 if (R/'frozen.json').exists():assert load(R/'frozen.json')==frozen
 else:save(R/'frozen.json',frozen)
 save(R/'process.json',{'status':'running','pid':os.getpid(),'started_at':time.time(),'expected_calls':4})
 priors={}
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
  tasks={executor.submit(call,s,raw,key):s for s in STEPS[:3]}
  for f in concurrent.futures.as_completed(tasks):priors[tasks[f]]=f.result()
 priors={s:priors[s] for s in STEPS[:3]}
 final=call(STEPS[3],raw,key,priors)
 result={'experiment':'unified-rm-v1','case_id':'A04','model':MODEL,'reasoning':'high','independent_outputs':priors,'attribution':final,'scores':calculate(priors,final),'provenance':{'actual_api_calls':4,'manual_scores_supplied':False,'input_contract_verified':True,'image_sha256':EXPECTED_IMAGE,'image_dimensions':raw['canvas'],'scope':'single-case smoke test, not benchmark evidence','citation_adapter_warnings':CITATION_ADAPTER_WARNINGS}}
 save(R/'result.json',result);save(R/'process.json',{'status':'complete','completed_at':time.time(),'expected_calls':4})
 print(json.dumps({'status':'complete','scores':result['scores']},ensure_ascii=False),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save(R/'process.json',{'status':'error','error':str(e),'at':time.time()});print(type(e).__name__+': '+str(e),flush=True);sys.exit(1)
