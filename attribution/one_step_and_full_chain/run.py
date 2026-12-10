from pathlib import Path
import base64,collections,concurrent.futures,fcntl,hashlib,json,os,random,re,shutil,threading,time
import google.auth,google.auth.transport.requests,requests
from jsonschema import Draft202012Validator
from evidence import verify
R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
C=read(R/'config.json');ROWS=read(R/'inputs.json');BASE={x['sample_id']:read(R/'baseline'/(x['sample_id']+'.json')) for x in ROWS}
assert sha((R/'inputs.json').read_bytes())==C['inputs_sha256']
for name,h in C['prompts_sha256'].items():assert sha((R/'prompts'/name).read_bytes())==h
SP={v:(R/'prompts'/f'{v}_system.txt').read_text() for v in C['variants']}
SCHEMAS={v:read(R/'prompts'/f'{v}_schema.json') for v in C['variants']}
CREDS,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
os.environ.update(GOOGLE_CLOUD_PROJECT=C['project'],GOOGLE_CLOUD_LOCATION=C['location'],GOOGLE_GENAI_USE_VERTEXAI='True')
AUTH=threading.Lock();STATE=threading.Lock();STOP=threading.Event();LOCAL=threading.local();ACTIVE={}
ANCHORS={'minor':3,'moderate':8,'major':12,'critical':20}
def token():
    with AUTH:
        if not CREDS.valid:CREDS.refresh(google.auth.transport.requests.Request())
        return CREDS.token
def cost(u,cold=False):
    cache=0 if cold else u.get('cachedContentTokenCount',0)
    return ((u.get('promptTokenCount',0)-cache)*3+cache*.15+(u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0))*15)/1e6
def status(state='running'):
    with STATE:
        counts={v:len(list((R/'results'/v).glob('*.json'))) for v in C['variants']}
        save(R/'process.json',{'pid':os.getpid(),'status':state,'completed':counts,'expected_per_variant':len(ROWS),'active':dict(ACTIVE),'at':time.time()})
def validate(x,v,out):
    Draft202012Validator(SCHEMAS[v]).validate(out)
    image=BASE[x['sample_id']]['image']['output'] if v=='two_full' else out['image']
    att=out if v=='two_full' else out['attribution'];extra=att.get('additional_image_issues',[])
    issues=image['issues']+extra;ids=[i['id'] for i in issues];warnings=[];checks=[]
    assert len(ids)==len(set(ids))
    assert all(re.fullmatch(r'I\d+',i['id']) for i in image['issues'])
    assert all(re.fullmatch(r'X\d+',i['id']) for i in extra)
    assert any(a is not None for a in image['visual'].values())
    for i in issues:
        if i['bbox']:assert i['bbox'][0]<i['bbox'][2] and i['bbox'][1]<i['bbox'][3]
        if i['query_quote'] and i['query_quote'] not in x['query']:warnings.append({'id':i['id'],'reason':'query_quote_not_exact','blocks_charge':False})
    used=[];roots=[];event_ids=[]
    for e in att['events']:
        eid=e['id'];event_ids.append(eid);roots.append(e['root_cause_key'])
        assert re.fullmatch(r'U\d+',eid) and set(e['source_issue_ids'])<=set(ids)
        used+=e['source_issue_ids']
        visible=e.get('final_status','visible')=='visible'
        if visible:assert e['source_issue_ids'],'Visible event must cite an I or X'
        if v=='one_visible':assert e['source_issue_ids']
        if e['owner'] in ['text2md','planner','renderer']:assert e['owner_candidates']==[e['owner']]
        if e['owner']=='shared':assert len(set(e['owner_candidates']))>=2
        for group in ['evidence','repair_evidence']:
            for i,ev in enumerate(e.get(group,[])):
                ok,paths=verify(ev,x);checks.append({'event_id':eid,'group':group,'index':i,'valid':ok,'locations':paths})
                if not ok:warnings.append({'id':eid,'reason':'unverified_evidence','group':group,'source':ev['source'],'pointer':ev['pointer'],'blocks_charge':True})
        sources={ev['source'] for ev in e['evidence']}
        needed=({'image'} if visible else set())|({'query'} if e['owner']=='text2md' else {'markdown','json'} if e['owner']=='planner' else {'json'} if e['owner']=='renderer' else set())
        if not needed<=sources:warnings.append({'id':eid,'reason':'missing_required_source_evidence','blocks_charge':True})
        if e.get('final_status')=='repaired':
            assert e['repair_stage'] in ['planner','renderer'] and len(e['repair_evidence'])>=2
            assert e['stage_states'][e['repair_stage']]=='repaired'
            if not ({'json'} if e['repair_stage']=='planner' else {'image'})<={ev['source'] for ev in e['repair_evidence']}:
                warnings.append({'id':eid,'reason':'repair_evidence_missing_repair_stage','blocks_charge':True})
    used += [a['issue_id'] for a in att['rejected_issues']]
    assert collections.Counter(used)==collections.Counter(ids),'Every image I/X needs exactly one disposition'
    assert len(event_ids)==len(set(event_ids)) and len(roots)==len(set(roots))
    if v!='one_visible':
        assert {a['transition'] for a in att['coverage']}=={'query_to_md','md_to_json','json_to_image'}
        assert all(set(a['event_ids'])<=set(event_ids) for a in att['coverage'])
    return image,att,warnings,checks
def prepare():
    old=Path(C['source_remote']);(R/'images').mkdir(exist_ok=True);attempts=[]
    for x in ROWS:
        sid=x['sample_id'];src=old/'images'/(sid+'.png');dst=R/'images'/src.name
        assert sha(src.read_bytes())==x['image_sha256']
        if not dst.exists():os.link(src,dst)
        assert BASE[sid]['model']==C['model'] and BASE[sid]['level']=='HIGH'
        for step in ['image','union']:
            assert BASE[sid][step]['thinking_level']=='HIGH'
        for p in (old/'runs/HIGH'/sid).glob('*/attempt-*/receipt.json'):
            attempts.append({'sample_id':sid,'step':p.parts[-3],'receipt':read(p)})
    save(R/'baseline-attempts.json',attempts)
    save(R/'input-audit.json',{'checked_images':100,'all_original_sha256_match':True,'same_inputs_for_all_variants':True,'baseline_sample_count':100})
def task(x,v):
    sid=x['sample_id'];result_path=R/'results'/v/(sid+'.json')
    if result_path.exists():return True
    key=v+'/'+sid
    with STATE:ACTIVE[key]=time.time()
    try:
        data={'query':x['query'],'markdown_lines':[{'line':i+1,'text':line} for i,line in enumerate(x['markdown'].splitlines())],'planner_json':x['json'],'planner_canvas':x['canvas'],'image_dimensions':x['image_dimensions'],'json_bbox_order':x['source']['bbox_order']}
        if v=='two_full':data['image_issues']=BASE[sid]['image']['output']['issues']
        b=(R/'images'/(sid+'.png')).read_bytes();assert sha(b)==x['image_sha256']
        payload={'systemInstruction':{'parts':[{'text':SP[v]}]},'contents':[{'role':'user','parts':[{'text':json.dumps(data,ensure_ascii=False,separators=(',',':'))},{'inlineData':{'mimeType':'image/png','data':base64.b64encode(b).decode()}}]}],'generationConfig':{'thinkingConfig':{'thinkingLevel':'HIGH'},'maxOutputTokens':C['max_output_tokens'],'temperature':C['temperature'],'mediaResolution':C['media_resolution'],'responseMimeType':'application/json','responseJsonSchema':SCHEMAS[v]}}
        digest=sha(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode());d=R/'runs'/v/sid
        if not hasattr(LOCAL,'http'):LOCAL.http=requests.Session()
        for n in range(1,C['max_attempts']+1):
            if STOP.is_set():return False
            a=d/f'attempt-{n:02d}'
            if (a/'receipt.json').exists() or (a/'error.json').exists():continue
            start=time.time();save(a/'intent.json',{'sample_id':sid,'variant':v,'model':C['model'],'thinking_level':'HIGH','request_sha256':digest,'input_fields':list(data)+['image'],'image_sha256':x['image_sha256'],'started_at':start,'historical_outputs_supplied':v=='two_full','historical_output_fields':['image.issues'] if v=='two_full' else []})
            raw=None
            try:
                resp=LOCAL.http.post(f"https://aiplatform.googleapis.com/v1/projects/{C['project']}/locations/global/publishers/google/models/{C['model']}:generateContent",json=payload,headers={'Authorization':'Bearer '+token()},timeout=(30,C['read_timeout_seconds']))
                if resp.status_code!=200:
                    save(a/'error.json',{'status':resp.status_code,'body':resp.text[:1800],'elapsed_seconds':time.time()-start})
                    if resp.status_code in [401,403]:STOP.set();return False
                    if resp.status_code not in [429,500,502,503,504]:return False
                    time.sleep(10*n);continue
                raw=resp.json();save(a/'response.json',raw);u=raw.get('usageMetadata',{})
                receipt={'usage':u,'estimated_usd':cost(u),'cold_estimated_usd':cost(u,True),'elapsed_seconds':time.time()-start,'model_version':raw.get('modelVersion'),'response_id':raw.get('responseId'),'finished_at':time.time()};save(a/'receipt.json',receipt)
                assert str(raw.get('modelVersion','')).startswith(C['model'])
                cand=raw.get('candidates',[]);assert len(cand)==1 and cand[0].get('finishReason')=='STOP'
                out=json.loads(''.join(p.get('text','') for p in cand[0].get('content',{}).get('parts',[]) if not p.get('thought')))
                im,att,warnings,checks=validate(x,v,out)
                valid={'output':out,'receipt':receipt,'warnings':warnings,'evidence_checks':checks,'request_sha256':digest,'attempt':n};save(d/'valid.json',valid)
                vs=[z for z in im['visual'].values() if z is not None];aes=sum(vs)/len(vs);blocked={w['id'] for w in warnings if w.get('blocks_charge')}
                charges=[{'event_id':e['id'],'owner':e['owner'],'charged_points':ANCHORS[e['severity']] if e.get('final_status','visible')=='visible' and e['validity']=='confirmed' and e['attribution_confidence']=='high' and e['owner'] in ['text2md','planner','renderer'] and e['id'] not in blocked else 0} for e in att['events']]
                step1=BASE[sid]['image']['receipt'] if v=='two_full' else None
                result={'sample_id':sid,'variant':v,'model':C['model'],'level':'HIGH','image':{'output':im,'reused_baseline_step1':v=='two_full'},'union':{'output':att,'warnings':warnings},'scores':{'alignment':im['alignment'],'aes':aes,'global':(im['alignment']+aes)/2,'charges':charges,'stage':{s:max(0,100-sum(z['charged_points'] for z in charges if z['owner']==s)) for s in ['text2md','planner','renderer']}},'receipt':receipt,'reused_step1_receipt':step1,'cost_successful_usd':receipt['estimated_usd']+(step1['estimated_usd'] if step1 else 0),'cost_cold_usd':receipt['cold_estimated_usd']+(step1['cold_estimated_usd'] if step1 else 0),'evidence_checks':checks,'request_sha256':digest}
                save(result_path,result);print(json.dumps({'variant':v,'sample':sid,'issues':len(im['issues']),'events':len(att['events']),'cost':result['cost_successful_usd']}),flush=True);return True
            except Exception as e:
                save(a/'error.json',{'kind':'validation' if raw else 'transport_or_auth','type':type(e).__name__,'error':str(e)[:2000],'usage_unavailable':raw is None,'elapsed_seconds':time.time()-start})
                if type(e).__name__=='RefreshError':STOP.set();return False
        return False
    except Exception as e:
        save(R/'errors'/v/(sid+'.json'),{'type':type(e).__name__,'error':str(e)[:2000]});return False
    finally:
        with STATE:ACTIVE.pop(key,None)
        status('auth_blocked' if STOP.is_set() else 'running')
if __name__=='__main__':
    lock=(R/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        status('preparing');token();prepare();status()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            pilot=list(pool.map(lambda v:task(ROWS[0],v),C['variants']))
        save(R/'pilot.json',dict(zip(C['variants'],pilot)))
        if not all(pilot):raise RuntimeError('Pilot failed; inspect before full run')
        jobs=[(x,v) for x in ROWS[1:] for v in C['variants']];random.Random(20261211).shuffle(jobs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=C['workers']) as pool:
            done=list(pool.map(lambda p:task(*p),jobs))
        status('complete' if all(done) else 'auth_blocked' if STOP.is_set() else 'partial')
    except Exception as e:
        status('auth_blocked' if type(e).__name__=='RefreshError' or STOP.is_set() else 'blocked')
        save(R/'fatal.json',{'type':type(e).__name__,'error':str(e)[:2000]});raise
