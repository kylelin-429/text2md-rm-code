"""Frozen dev-only teacher experiments. Standard library, durable paid-call receipts."""
import argparse, base64, concurrent.futures, fcntl, hashlib, importlib.util, json, math, os, random, time, urllib.error, urllib.request, uuid
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODEL='gpt-6.2-sol'
ORDERS={'ab':{'A':'a','B':'b'},'ba':{'A':'b','B':'a'}}
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def wire_bytes(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.'+str(uuid.uuid4())+'.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
def lines(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def schema_validate(x,s,path='$'):
    types=s.get('type');types=types if isinstance(types,list) else [types]
    matched=any({'object':isinstance(x,dict),'array':isinstance(x,list),'string':isinstance(x,str),'integer':type(x)==int,'number':type(x) in (int,float),'null':x is None,'boolean':type(x)==bool}.get(t,False) for t in types)
    assert matched,(path,types,type(x).__name__)
    if 'enum' in s:assert x in s['enum'],(path,'enum')
    if isinstance(x,dict):
        assert set(s.get('required',[]))<=set(x),(path,'required')
        if s.get('additionalProperties') is False:assert set(x)<=set(s['properties']),(path,'unknown field')
        for k,v in x.items():schema_validate(v,s['properties'][k],path+'.'+k)
    elif isinstance(x,list):
        for i,v in enumerate(x):schema_validate(v,s['items'],path+'['+str(i)+']')
    elif type(x) in (int,float):
        assert math.isfinite(x),(path,'nonfinite')
        if 'minimum' in s:assert x>=s['minimum'],(path,'minimum')
        if 'maximum' in s:assert x<=s['maximum'],(path,'maximum')

class Experiment:
    def __init__(self,data,env_file):
        self.data=Path(data);self.env_file=Path(env_file)
        self.frozen=read(ROOT/'frozen_versions.json')
        for p,h in self.frozen.items():assert sha((ROOT/p).read_bytes())==h,('frozen file changed',p)
        source=lines(self.data/'dev/pairs.jsonl');assert len(source)==100
        self.pairs=[]
        for p in source:
            assert p['split']=='dev'
            cs=[]
            for c in p['candidates']:
                assert c['query']==p['query'] and c['query_id']==p['query_id']
                cs.append({k:c[k] for k in ('slot','markdown','image_path')})
            assert {c['slot'] for c in cs}=={'a','b'}
            self.pairs.append({k:p[k] for k in ('pair_id','query_id','query')}|{'candidates':cs})
        assert len({p['pair_id'] for p in self.pairs})==100
        assert len({p['query_id'] for p in self.pairs})==100
        self.byid={p['pair_id']:p for p in self.pairs}
        self.config={'model':MODEL,'reasoning':'high','image_detail':'high','split':'dev','expected_pairs':100,'input_jsonl_sha256':sha((self.data/'dev/pairs.jsonl').read_bytes()),'versions':self.frozen,'max_output_tokens':{'observe':8192,'rubric':8192,'score':16384},'orders':ORDERS,'tie_policy':'strict=0; secondary half_credit=0.5','test_accessed':False,'decision_wire_json':'preserve schema property order; hash exact wire bytes','preparation_cache':'Existing independent observations and candidate-blind rubrics reused unchanged; their wire serialization sorted schema keys, recorded in archived request hashes'}
        if (ROOT/'config.json').exists():assert read(ROOT/'config.json')==self.config
        else:save(ROOT/'config.json',self.config)
        spec=importlib.util.spec_from_file_location('aggregation',ROOT/'versions/sp_v12/aggregation.py')
        self.agg=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.agg)
        self.key=None
    def credential(self):
        env=dict(line.strip().split('=',1) for line in self.env_file.read_text().splitlines() if line.strip() and not line.startswith('#'))
        assert env['OPENAI_BASE_URL']=='https://api.openai.com/v1'
        self.key=env['OPENAI_API_KEY'].strip();assert self.key.startswith('sk-')
        save(ROOT/'credential-provenance.json',{'fingerprint':sha(self.key.encode())[:12],'base_url':env['OPENAI_BASE_URL'],'secret_file':str(self.env_file),'at':time.time()})
    def image(self,c):
        path=self.data/c['image_path'];raw=path.read_bytes();assert sha(raw)==path.stem
        assert raw.startswith(b'\x89PNG\r\n\x1a\n')
        return {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(raw).decode(),'detail':'high'}
    def directory(self,kind,key,version=None):
        return ROOT/'runs'/('preparation' if kind!='score' else version)/kind/sha(key.encode())[:24]
    def observation_dir(self,c):return self.directory('observe',Path(c['image_path']).stem)
    def rubric_dir(self,p):return self.directory('rubric',sha(p['query'].encode()))
    def score_dir(self,p,order,version):return self.directory('score',p['pair_id']+'/'+order,version)
    def prep_value(self,d):return read(d/'valid.json')['evaluation']
    def payload(self,job):
        kind,p,extra=job
        if kind=='observe':
            c=extra;v=ROOT/'versions/sp_v15';system=(v/'observer_system.txt').read_text();schema=read(v/'observer_schema.json')
            content=[{'type':'input_text','text':'Inspect only this image. Record directly visible facts and scoped visual assessments without guessing any request or preferred result.'},self.image(c)]
            d=self.observation_dir(c);meta={'kind':kind,'image_sha256':Path(c['image_path']).stem}
        elif kind=='rubric':
            v=ROOT/'versions/sp_v16';system=(v/'rubric_system.txt').read_text();schema=read(v/'rubric_schema.json')
            content=[{'type':'input_text','text':json.dumps({'original_request':{'prompt':p['query'],'aspect_ratio':None}},ensure_ascii=False)}]
            d=self.rubric_dir(p);meta={'kind':kind,'query_sha256':sha(p['query'].encode())}
        else:
            version,order=extra;v=ROOT/'versions'/version;system=(v/'system_prompt.txt').read_text();schema=read(v/'schema.json')
            q=json.dumps({'original_request':{'prompt':p['query'],'aspect_ratio':None}},ensure_ascii=False)
            content=[{'type':'input_text','text':(v/'user_prompt.txt').read_text().replace('{{query_json}}',q)}]
            dependencies={}
            if version=='sp_v16':
                rubric=self.prep_value(self.rubric_dir(p));rubric={**rubric,'items':rubric['items']+[read(v/'plan_item.json')]}
                content.append({'type':'input_text','text':json.dumps({'shared_rubric':rubric},ensure_ascii=False)})
                dependencies['rubric']=sha(canonical(rubric))
            cs={c['slot']:c for c in p['candidates']}
            for label,slot in ORDERS[order].items():
                c=cs[slot];item={'candidate_label':label,'candidate_markdown':c['markdown'],'following_image_belongs_to':label}
                if version=='sp_v15':
                    item['independent_image_observations']=self.prep_value(self.observation_dir(c));dependencies[label]=sha(canonical(item['independent_image_observations']))
                content.extend([{'type':'input_text','text':json.dumps(item,ensure_ascii=False)},self.image(c)])
            d=self.score_dir(p,order,version)
            meta={'kind':kind,'version':version,'pair_id':p['pair_id'],'order':order,'display_to_slot':ORDERS[order],'query_sha256':sha(p['query'].encode()),'dependencies':dependencies,
                  'candidates':{label:{'md_sha256':sha(cs[slot]['markdown'].encode()),'image_sha256':Path(cs[slot]['image_path']).stem} for label,slot in ORDERS[order].items()}}
        body={'model':MODEL,'reasoning':{'effort':'high'},'max_output_tokens':self.config['max_output_tokens'][kind],'store':False,'input':[{'role':'system','content':system},{'role':'user','content':content}],'text':{'format':{'type':'json_schema','name':'pairwise_md_image' if kind=='score' else kind+'_evidence','strict':True,'schema':schema}}}
        return d,body,schema,meta
    def validate_value(self,value,schema,job):
        schema_validate(value,schema)
        kind,p,extra=job
        if kind=='rubric':
            items=value['items'];assert 3<=len(items)<=9
            assert [x['id'] for x in items]==['R'+str(i+1).zfill(2) for i in range(len(items))]
            for x in items:
                if x['kind']=='requirement':
                    # NBSP is a typographic space, not a different requirement. No fuzzy matching.
                    assert x['source_quote'] and x['source_quote'].replace('\u00a0',' ') in p['query'].replace('\u00a0',' '),('source_quote not exact',x['id'])
                else:assert x['evidence_chain']=='query_to_image'
            assert sum(x['kind']=='requirement' for x in items)<=5
            assert 2<=sum(x['kind']=='visual_quality' for x in items)<=4
        if kind=='score':
            version,order=extra
            assert list(value)==list(schema['properties']),('decision output order mismatch',list(value))
            base={k:v for k,v in value.items() if k!='rubric_scores'};self.agg.validate(base)
            if version=='sp_v16':
                expected={x['id'] for x in self.prep_value(self.rubric_dir(p))['items']}|{'PLAN'}
                rows=value['rubric_scores'];assert len(rows)==len(expected) and {x['rubric_id'] for x in rows}==expected
                for row in rows:
                    for label in ('A','B'):assert (row[label]['score'] is None)==(row[label]['status']=='unjudgeable')
        return value
    def call(self,job):
        kind,p,extra=job
        d=self.job_dir(job)
        d.mkdir(parents=True,exist_ok=True)
        if (d/'valid.json').exists():return 'cached'
        if (d/'intent.json').exists() and not (d/'response.json').exists():return 'needs_inspection'
        try:
            d,body,schema,meta=self.payload(job)
            wire=wire_bytes(body);request_hash=sha(wire)
            if (d/'response.json').exists():
                assert read(d/'intent.json')['request_sha256']==request_hash,'Request changed after call'
                raw=read(d/'response.json')
            else:
                intent={**meta,'at':time.time(),'request_sha256':request_hash,'client_request_id':str(uuid.uuid4()),'credential_fingerprint':sha(self.key.encode())[:12]}
                save(d/'intent.json',intent)
                for attempt in range(7):
                    req=urllib.request.Request('https://api.openai.com/v1/responses',data=wire,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json','X-Client-Request-Id':intent['client_request_id']},method='POST')
                    try:
                        with urllib.request.urlopen(req,timeout=900) as response:
                            raw=json.loads(response.read());save(d/'response.json',raw)
                            save(d/'receipt.json',{'at':time.time(),'status':response.status,'headers':{k:v for k,v in response.headers.items() if k.lower().startswith(('x-request-id','x-ratelimit-'))}})
                        break
                    except urllib.error.HTTPError as e:
                        message=e.read().decode(errors='replace')[:1800]
                        save(d/f'rejected-{attempt}.json',{'at':time.time(),'status':e.code,'message':message})
                        if e.code!=429 or attempt==6:raise RuntimeError('HTTP '+str(e.code)+': '+message)
                        time.sleep(min(60,5*2**attempt))
            assert raw.get('status')=='completed',('incomplete',raw.get('incomplete_details'))
            assert raw.get('model','').startswith(MODEL),('unexpected model',raw.get('model'))
            text=''.join(c['text'] for o in raw.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
            value=self.validate_value(json.loads(text),schema,job)
            notes=[]
            if kind=='rubric':
                notes=[{'rubric_id':x['id'],'normalization':'NBSP equivalent to ordinary space; original response unchanged'} for x in value['items'] if x['kind']=='requirement' and x['source_quote'] not in p['query']]
            save(d/'valid.json',{**meta,'evaluation':value,'response_id':raw['id'],'model_returned':raw['model'],'usage':raw.get('usage',{}),'validation_notes':notes,'output_key_order':list(value)})
            return 'completed'
        except Exception as e:
            save(d/'error.json',{'at':time.time(),'type':type(e).__name__,'error':str(e)[:1800]});return 'error'
    def execute(self,jobs,workers):
        random.Random(20261202).shuffle(jobs);counts={};last=0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_jobs={pool.submit(self.call,job):job for job in jobs}
            for f in concurrent.futures.as_completed(future_jobs):
                result=f.result();counts[result]=counts.get(result,0)+1
                if result in ('error','needs_inspection'):
                    job=future_jobs[f];print(json.dumps({'event':result,'kind':job[0],'pair_id':job[1]['pair_id'],'extra':job[2] if job[0]=='score' else None}),flush=True)
                if time.time()-last>20:
                    print(json.dumps({'progress':counts,'jobs':len(jobs),'at':time.time()}),flush=True);self.report();last=time.time()
        self.report();return counts
    def report(self):
        gold={p['pair_id']:p for p in lines(self.data/'dev/pairs.jsonl')}
        old=read(ROOT/'baseline-v12-pairs.json');baseline={p['pair_id']:p for p in old}
        summaries={};allrows={}
        def metric(rows):
            complete=[r for r in rows if r['result']!='pending'];n=len(complete)
            c=sum(r['result']=='correct' for r in complete);t=sum(r['result']=='tie' for r in complete)
            return {'completed_pairs':n,'correct':c,'wrong':n-c-t,'ties':t,'strict_hpa':c/n if n else None,'half_credit_hpa':(c+t*.5)/n if n else None}
        for version in ('sp_v12','sp_v15','sp_v16'):
            valid=[read(p) for p in (ROOT/'runs'/version/'score').glob('*/valid.json')]
            scored={(v['pair_id'],v['order']):v for v in valid};rows=[];conflicts=0;shown={'A':0,'B':0,'tie':0}
            for v in valid:
                s=v['evaluation']['overall_scores'];delta=s['A']['score']-s['B']['score'];shown['A' if delta>0 else 'B' if delta<0 else 'tie']+=1
            for pair in self.pairs:
                pid=pair['pair_id'];rounds={o:scored[pid,o]['evaluation'] for o in ORDERS if (pid,o) in scored}
                agg=self.agg.aggregate({o:{k:v for k,v in e.items() if k!='rubric_scores'} for o,e in rounds.items()}) if len(rounds)==2 else None
                winner=gold[pid]['label']['winner_slot'];margin=Decimal(agg['canonical_a_minus_b_exact'])*(1 if winner=='a' else -1) if agg else None
                row={'pair_id':pid,'query_id':pair['query_id'],'query':pair['query'],'human_winner':winner,'category':gold[pid]['metadata']['case']['category'],'aggregation':agg,'rounds':rounds,'margin':float(margin) if margin is not None else None,'result':'pending' if margin is None else 'correct' if margin>0 else 'wrong' if margin<0 else 'tie'}
                rows.append(row)
                if agg and agg['consistency']=='opposite_direction':conflicts+=1
            s=metric(rows);complete=[r for r in rows if r['result']!='pending']
            s.update({'completed_calls':len(valid),'expected_calls':200,'conflicts':conflicts,'displayed_preference':shown,'gains_vs_original':sum(r['result']=='correct' and baseline[r['pair_id']]['result']!='correct' for r in complete),'regressions_vs_original':sum(r['result']!='correct' and baseline[r['pair_id']]['result']=='correct' for r in complete)})
            save(ROOT/'runs'/version/'pair_results.json',rows);summaries[version]=s;allrows[version]=rows
        combined=[]
        for r in allrows['sp_v12']:
            oldrow=baseline[r['pair_id']]
            if r['aggregation']:
                oldagg=oldrow['aggregation'];newagg=r['aggregation']
                delta=(Decimal(oldagg['canonical_a_minus_b_exact'])+Decimal(newagg['canonical_a_minus_b_exact']))/2
                margin=delta*(1 if r['human_winner']=='a' else -1)
                combined.append({**r,'rounds':{},'aggregation':None,'margin':float(margin),'canonical_a_minus_b_exact':str(delta),'result':'correct' if margin>0 else 'wrong' if margin<0 else 'tie'})
        summaries['sp_v12_four_calls']=metric(combined);save(ROOT/'runs/sp_v12_four_calls/pair_results.json',combined)
        usage={};states={}
        for family,kind in [('preparation','observe'),('preparation','rubric'),('sp_v12','score'),('sp_v15','score'),('sp_v16','score')]:
            paths=list((ROOT/'runs'/family/kind).glob('*/response.json'));u={'responses':len(paths),'input_tokens':0,'output_tokens':0,'cached_tokens':0,'reasoning_tokens':0}
            for path in paths:
                raw=read(path);z=raw.get('usage') or {}
                for k in ('input_tokens','output_tokens'):u[k]+=z.get(k,0)
                u['cached_tokens']+=(z.get('input_tokens_details') or {}).get('cached_tokens',0)
                u['reasoning_tokens']+=(z.get('output_tokens_details') or {}).get('reasoning_tokens',0)
            key=family+'/'+kind;usage[key]=u
            ds=list((ROOT/'runs'/family/kind).glob('*'))
            states[key]={'valid':sum((d/'valid.json').exists() for d in ds),'errors':sum((d/'error.json').exists() and not (d/'valid.json').exists() for d in ds),'uncertain_requests':sum((d/'intent.json').exists() and not (d/'response.json').exists() for d in ds)}
        summary={'updated_at':time.time(),'baseline_original':{'correct':60,'wrong':35,'ties':5,'strict_hpa':.60,'half_credit_hpa':.625},'experiments':summaries,'usage':usage,'states':states,'test_accessed':False}
        save(ROOT/'summary.json',summary);return summary

def main():
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['preflight','all','report','verify']);a.add_argument('--data',required=True);a.add_argument('--env-file',default=str(Path.home()/'.config/md-teacher-1202/api.env'));a.add_argument('--workers',type=int,default=24);args=a.parse_args()
    ex=Experiment(args.data,args.env_file)
    if args.stage=='report':print(json.dumps(ex.report(),ensure_ascii=False));return
    for p in ex.pairs:
        for c in p['candidates']:
            path=ex.data/c['image_path'];assert sha(path.read_bytes())==path.stem
    if args.stage=='verify':print(json.dumps({'verified_pairs':100,'verified_images':200,'frozen_files':len(ex.frozen)}));return
    ex.credential()
    with (ROOT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(ROOT/'process.json',{'pid':os.getpid(),'started_at':time.time(),'stage':args.stage,'status':'running'})
        pairs=ex.pairs[:2] if args.stage=='preflight' else ex.pairs
        preparation=[]
        for p in pairs:
            preparation += [('observe',p,c) for c in p['candidates']]+[('rubric',p,None)]
            preparation += [('score',p,('sp_v12',o)) for o in ORDERS]
        counts=ex.execute(preparation,args.workers)
        if any(counts.get(k,0) for k in ('error','needs_inspection')):raise RuntimeError('Preparation or baseline needs inspection; no dependent calls launched')
        decisions=[('score',p,(v,o)) for p in pairs for v in ('sp_v15','sp_v16') for o in ORDERS]
        counts=ex.execute(decisions,args.workers)
        summary=ex.report();save(ROOT/'process.json',{'pid':os.getpid(),'ended_at':time.time(),'stage':args.stage,'status':'complete' if not any(counts.get(k,0) for k in ('error','needs_inspection')) else 'incomplete'})
        print(json.dumps({'event':'stage_done','stage':args.stage,'experiments':summary['experiments']}),flush=True)
if __name__=='__main__':main()
