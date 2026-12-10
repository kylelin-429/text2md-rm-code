"""Two-stage Batch execution with durable intents and a hard, shared API budget.

Reservations cover future merges as well as submitted requests. An ambiguous
submission is reconciled, never blindly retried. Missing usage stays reserved.
"""
import argparse, contextlib, fcntl, hashlib, json, math, os, pathlib, sqlite3, time
from decimal import Decimal, ROUND_CEILING
import terra_prompts as prompts

ROOT=pathlib.Path(os.environ.get('QPE_EXPERIMENT_ROOT','/home/coder/qpe_gemini10m_terra_batch_20261128'))
EXPERIMENT='qpe-argon-prism-vqa-20261129'
LIMIT_MICROS=200_000_000
MAX_BYTES=65536
INPUT_MARGIN=8192
MAX_OUTPUT=16384
# Every allowed request is text-only, without prior conversation or tools,
# and bounded below the published272K short-context input threshold. Reserve
# the maximum applicable30m Batch input rate($0.625/M), plus output($2.50/M).
# Cache writes replace the input rate; they are not an additive surcharge.
SHORT_CONTEXT_LIMIT=272000
assert MAX_BYTES+INPUT_MARGIN<SHORT_CONTEXT_LIMIT
STAGE_BOUND=((MAX_BYTES+INPUT_MARGIN)*5+MAX_OUTPUT*20+7)//8
TERMINAL={'completed','failed','expired','cancelled'}

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def sha(value):return hashlib.sha256(value).hexdigest()
def save(path,value):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(canonical(value)+b'\n');temp.replace(path)
def read(path):return json.loads(pathlib.Path(path).read_text())
def jsonl(path):
    return [json.loads(l) for l in pathlib.Path(path).open()] if pathlib.Path(path).exists() else []

@contextlib.contextmanager
def locked(path):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);yield

class Budget:
    def __init__(self,path=None,limit=LIMIT_MICROS):
        self.path=pathlib.Path(path or ROOT/'budget.sqlite');self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,timeout=60,isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, bound INTEGER NOT NULL, actual INTEGER, state TEXT NOT NULL, batch_id TEXT, request_sha TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value INTEGER)')
        self.db.execute('CREATE TABLE IF NOT EXISTS usage_evidence (id TEXT PRIMARY KEY, body TEXT, conservative INTEGER)')
        self.db.execute('INSERT OR IGNORE INTO config VALUES (?,?)',('limit',limit))
        self.limit=self.db.execute('SELECT value FROM config WHERE key=?',('limit',)).fetchone()[0]
        assert self.limit==limit,'Budget cap changed'
        version=self.db.execute("SELECT value FROM config WHERE key='reservation_version'").fetchone()
        if version is None:
            assert self.db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]==0,'Existing ledger requires the audited short-context migration'
            self.db.execute("INSERT INTO config VALUES ('reservation_version',2)")
        else:assert version[0]==2,'Unknown reservation policy version'
    def total(self):
        return self.db.execute("SELECT COALESCE(SUM(COALESCE(actual,bound)),0) FROM calls WHERE state!='released'").fetchone()[0]
    def reserve(self,items):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            extra=0
            for cid,bound in items.items():
                old=self.db.execute('SELECT bound,state FROM calls WHERE id=?',(cid,)).fetchone()
                if old:assert old[0]==bound and old[1]!='released','Reservation identity changed'
                else:extra+=bound
            if self.total()+extra>self.limit:
                self.db.execute('ROLLBACK');return False
            for cid,bound in items.items():
                self.db.execute('INSERT OR IGNORE INTO calls(id,bound,state) VALUES (?,?,?)',(cid,bound,'reserved'))
            self.db.execute('COMMIT');return True
        except BaseException:
            if self.db.in_transaction:self.db.execute('ROLLBACK')
            raise
    def bind(self,cid,request_hash,batch_id=None):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            old=self.db.execute('SELECT request_sha,state,batch_id FROM calls WHERE id=?',(cid,)).fetchone()
            assert old and old[1]!='released'
            assert old[0] in [None,request_hash],'Changed request under existing reservation'
            assert old[2] in [None,batch_id] or batch_id is None,'Duplicate batch for request'
            self.db.execute('UPDATE calls SET request_sha=?,state=?,batch_id=COALESCE(?,batch_id) WHERE id=?',
                (request_hash,'submitted' if batch_id else 'intent',batch_id,cid))
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK');raise
    def tighten_request_bounds(self,requests):
        # Both future stages are initially funded at STAGE_BOUND. Once the
        # exact text-only request is immutable, replace only its input-size
        # ceiling. Keep the same8192-token margin and maximum output; the
        # bounded request contract fixes the applicable short-context rates.
        entries=[]
        for request in requests:
            body=request['body'];bounded(body)
            assert not body.get('tools') and len(body['input'])==2
            assert all(m['role'] in ['system','user'] and isinstance(m['content'],str) for m in body['input'])
            encoded=canonical(body);input_bound=len(encoded)+INPUT_MARGIN
            bound=(input_bound*5+MAX_OUTPUT*20+7)//8
            assert 0<bound<=STAGE_BOUND
            entries.append((request['custom_id'],sha(encoded),input_bound,bound))
        self.db.execute('BEGIN IMMEDIATE');saved=0;changed=0
        try:
            for key,request_hash,input_bound,bound in entries:
                old=self.db.execute('SELECT bound,actual,state,request_sha FROM calls WHERE id=?',(key,)).fetchone()
                assert old and old[2]!='released' and old[3]==request_hash,'Cannot change an unbound/released request identity'
                assert bound<=old[0],'Request bound must never increase'
                if old[1] is not None:
                    assert old[1]<=bound,'Observed usage contradicts the proposed bound'
                    evidence=self.db.execute('SELECT body FROM usage_evidence WHERE id=?',(key,)).fetchone();assert evidence
                    assert json.loads(evidence[0])['input_tokens']<=input_bound
                    continue  # Settled cost is immutable; it is never a refund.
                if bound<old[0]:
                    self.db.execute('UPDATE calls SET bound=? WHERE id=?',(bound,key))
                    saved+=old[0]-bound;changed+=1
            assert self.total()<=self.limit
            self.db.execute('COMMIT')
            return {'requests_checked':len(entries),'pending_bounds_reduced':changed,'reservation_released_usd':saved/1e6}
        except BaseException:
            self.db.execute('ROLLBACK');raise
    def settle(self,cid,usage):
        row=self.db.execute('SELECT bound,actual,state FROM calls WHERE id=?',(cid,)).fetchone();assert row
        if not usage or 'input_tokens' not in usage or 'output_tokens' not in usage:return
        inp,out=int(usage['input_tokens']),int(usage['output_tokens'])
        assert 0<=inp<=MAX_BYTES+INPUT_MARGIN and 0<=out<=MAX_OUTPUT,'Usage exceeds reserved token bound'
        detail=usage.get('input_tokens_details') or {}
        cached=int(detail.get('cached_tokens',0));assert 0<=cached<=inp
        writes=detail.get('cache_write_tokens_details')
        conservative=writes is None
        if writes is None:
            # Older envelopes may omit cache-write accounting. Charge an upper
            # bound for the requested default30m lifetime, never undercount it.
            w30=inp-cached;w12=0
        else:
            w30=int(writes.get('ttl_30m_tokens',0));w12=int(writes.get('ttl_12h_tokens',0))
            assert w30>=0 and w12>=0 and w30+w12==int(detail.get('cache_write_tokens',w30+w12))
        assert cached+w30+w12<=inp
        cost=int((Decimal(inp-cached-w30-w12)*Decimal('.5')+Decimal(cached)*Decimal('.025')
            +Decimal(w30)*Decimal('.625')+Decimal(w12)*Decimal('1.25')+Decimal(out)*Decimal('2.5')).to_integral_value(rounding=ROUND_CEILING))
        assert cost<=row[0]
        if row[1] is not None:assert row[1]==cost,'Usage changed after settlement';return
        self.db.execute('INSERT OR REPLACE INTO usage_evidence VALUES (?,?,?)',(cid,json.dumps(usage),int(conservative)))
        self.db.execute('UPDATE calls SET actual=?,state=? WHERE id=?',(cost,'settled',cid))
    def release(self,cid):
        row=self.db.execute('SELECT state FROM calls WHERE id=?',(cid,)).fetchone()
        if row:
            assert row[0] in ['reserved','released'],'Cannot release a submitted or ambiguous request'
            self.db.execute("UPDATE calls SET state='released',actual=0 WHERE id=?",(cid,))
    def report(self):
        rows=self.db.execute('SELECT state,COUNT(*),COALESCE(SUM(actual),0),COALESCE(SUM(CASE WHEN actual IS NULL THEN bound ELSE 0 END),0) FROM calls GROUP BY state').fetchall()
        return {'hard_cap_usd':self.limit/1e6,'committed_upper_bound_usd':self.total()/1e6,
            'remaining_uncommitted_usd':(self.limit-self.total())/1e6,
            'usage_cost_usd':sum(r[2] for r in rows)/1e6,
            'reserved_or_unknown_cost_usd':sum(r[3] for r in rows if r[0]!='released')/1e6,
            'conservative_usage_rows':self.db.execute('SELECT COUNT(*) FROM usage_evidence WHERE conservative=1').fetchone()[0],
            'counts':{r[0]:r[1] for r in rows},'at':time.time()}

def api(method,path,**kw):
    import requests
    env={}
    for line in pathlib.Path('/home/coder/image2md/.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k,v=line.split('=',1);env[k.strip()]=v.strip().strip('\"\'')
    base=env.get('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/')
    assert base=='https://api.openai.com/v1'
    headers={'Authorization':'Bearer '+env['OPENAI_API_KEY'],**kw.pop('headers',{})}
    for attempt in range(3 if method=='GET' else 1):
        try:
            r=requests.request(method,base+path,headers=headers,timeout=(20,90),**kw)
            if not r.ok:raise RuntimeError(f'{method} {path}: HTTP {r.status_code}: '+r.text[:400])
            return r
        except (requests.RequestException,RuntimeError):
            if method!='GET' or attempt==2:raise
            time.sleep(2**attempt)

def cid(rank,kind):return f'r{rank:08d}-{kind}-a0'
def bounded(body):
    assert set(body)=={'model','reasoning','prompt_cache_options','input','max_output_tokens','store','text'},'Unbounded request fields'
    assert body['model']=='gpt-6.1-terra' and body['max_output_tokens']==MAX_OUTPUT
    assert body['reasoning']=={'effort':'medium'} and body['store'] is False
    assert body['prompt_cache_options']=={'mode':'explicit','ttl':'30m'},'Unexpected cache lifetime'
    assert isinstance(body['input'],list) and len(body['input'])==2
    for message,role in zip(body['input'],['system','user']):
        assert set(message)=={'role','content'} and message['role']==role and isinstance(message['content'],str),'Only two text messages are bounded'
    assert len(canonical(body))<=MAX_BYTES,'Request exceeds bounded bytes; never silently truncate'

def prepare(group):
    g=ROOT/'groups'/group;g.mkdir(parents=True,exist_ok=True)
    if (g/'prepared.json').exists():
        previous=read(g/'prepared.json')
        assert previous['source_sha256']==sha((g/'source.jsonl').read_bytes())
        assert previous['qpe_sha256']==sha((g/'qpe.jsonl').read_bytes())
        return previous
    sources=jsonl(g/'source.jsonl');qpes={x['shuffle_rank']:x for x in jsonl(g/'qpe.jsonl')}
    rows=[];rejected=[];requests_out=[];reservations={}
    for s in sources:
        rank=s['shuffle_rank'];q=qpes.get(rank)
        try:
            assert q and q['ok'],'qpe_generation_failed'
            assert q['query_sha256']==sha(s['source']['orig_prompt'].encode()),'query_identity_mismatch'
            prompts.check_source(s['source']);body=prompts.request('extract',s['source'],q);bounded(body)
        except (AssertionError,ValueError,KeyError) as e:
            rejected.append({'shuffle_rank':rank,'source_id':s['source_id'],'error':str(e)});continue
        rows.append(rank)
        for kind in ['extract','merge']:reservations[cid(rank,kind)]=STAGE_BOUND
        requests_out.append({'custom_id':cid(rank,'extract'),'method':'POST','url':'/v1/responses','body':body})
    b=Budget()
    for row in rejected:
        for kind in ['extract','merge']:b.release(cid(row['shuffle_rank'],kind))
    assert b.reserve(reservations),'BUDGET_ADMISSION_DENIED'
    stage=g/'extract';stage.mkdir(exist_ok=True)
    temp=stage/'input.tmp';temp.write_bytes(b''.join(canonical(x)+b'\n' for x in requests_out));temp.replace(stage/'input.jsonl')
    out={'group':group,'ranks':rows,'rejected':rejected,'source_rows':len(sources),
        'input_sha256':sha((stage/'input.jsonl').read_bytes()),
        'source_sha256':sha((g/'source.jsonl').read_bytes()),'qpe_sha256':sha((g/'qpe.jsonl').read_bytes()),'prepared_at':time.time()}
    save(g/'prepared.json',out);save(ROOT/'budget-report.json',b.report());return out

def reconcile(tag,input_file):
    cursor=None;hits=[]
    for _ in range(200):
        params={'limit':100}
        if cursor:params['after']=cursor
        page=api('GET','/batches',params=params).json()
        hits.extend(x for x in page['data'] if x.get('metadata',{}).get('experiment')==EXPERIMENT and x.get('metadata',{}).get('tag')==tag)
        if not page.get('has_more'):break
        cursor=page['last_id']
    assert len(hits)==1,'Ambiguous submission: no automatic retry; reconcile remote batch by experiment/tag'
    assert hits[0]['input_file_id']==input_file
    return hits[0]

def tighten_stage_bounds(directory,input_hash,rows=None,budget=None):
    receipt=directory/'request-bounds-v2.json'
    if receipt.exists():
        result=read(receipt);assert result['input_sha256']==input_hash;return result
    result=(budget or Budget()).tighten_request_bounds(rows if rows is not None else jsonl(directory/'input.jsonl'))
    result.update({'input_sha256':input_hash,'input_margin_tokens':INPUT_MARGIN,'max_output_tokens':MAX_OUTPUT,
        'input_ceiling':'UTF-8 bytes of the complete serialized text request plus margin',
        'reserved_input_usd_per_million':0.625,'reserved_output_usd_per_million':2.5,
        'context_tier':'short','short_context_token_threshold':SHORT_CONTEXT_LIMIT,
        'request_contract':'Two text messages; no tools/history; explicit30m cache; unchanged output ceiling',
        'at':time.time()})
    save(receipt,result);return result

def submit(group,kind):
    d=ROOT/'groups'/group/kind
    if (d/'state.json').exists():
        state=read(d/'state.json');assert state['input_sha256']==sha((d/'input.jsonl').read_bytes())
        tighten_stage_bounds(d,state['input_sha256'])
        return state
    rows=jsonl(d/'input.jsonl')
    if not rows:
        save(d/'complete.json',{'rows':0,'accepted':[],'rejected':[]});return None
    assert len(rows)<=50000 and (d/'input.jsonl').stat().st_size<200_000_000
    b=Budget();hashes={x['custom_id']:sha(canonical(x['body'])) for x in rows}
    for x in rows:bounded(x['body']);b.bind(x['custom_id'],hashes[x['custom_id']])
    tighten_stage_bounds(d,sha((d/'input.jsonl').read_bytes()),rows,b)
    uploaded=d/'uploaded.json'
    if uploaded.exists():up=read(uploaded)
    else:
        with (d/'input.jsonl').open('rb') as f:
            up=api('POST','/files',files={'file':(group+'-'+kind+'.jsonl',f,'application/jsonl')},data={'purpose':'batch'}).json()
        assert up['bytes']==(d/'input.jsonl').stat().st_size;save(uploaded,up)
    tag=group+'-'+kind
    body={'input_file_id':up['id'],'endpoint':'/v1/responses','completion_window':'24h',
          'metadata':{'experiment':EXPERIMENT,'tag':tag,'model':'gpt-6.1-terra'}}
    if (d/'intent.json').exists():batch=reconcile(tag,up['id'])
    else:
        save(d/'intent.json',{'body':body,'at':time.time(),'input_sha256':sha((d/'input.jsonl').read_bytes())})
        batch=api('POST','/batches',json=body,headers={'Idempotency-Key':EXPERIMENT+'-'+tag}).json()
    state={'batch_id':batch['id'],'ids':list(hashes),'request_hashes':hashes,
           'input_sha256':sha((d/'input.jsonl').read_bytes()),'input_file_id':up['id']}
    save(d/'state.json',state);save(d/'status.json',batch)
    for key,h in hashes.items():b.bind(key,h,batch['id'])
    print(json.dumps({'event':'batch_submitted','group':group,'stage':kind,'batch_id':batch['id'],'requests':len(rows)}),flush=True)
    return state

def collect(group,kind):
    g=ROOT/'groups'/group;d=g/kind
    if (d/'complete.json').exists():return read(d/'complete.json')
    state=read(d/'state.json');batch=api('GET','/batches/'+state['batch_id']).json();save(d/'status.json',batch)
    if batch['status'] not in TERMINAL:return None
    records={}
    for field in ['output_file_id','error_file_id']:
        if not batch.get(field):continue
        path=d/(field+'.jsonl')
        if not path.exists():
            raw=api('GET','/files/'+batch[field]+'/content').content
            temp=path.with_suffix('.tmp');temp.write_bytes(raw);temp.replace(path)
        for rec in jsonl(path):
            key=rec['custom_id'];assert key in state['ids'] and key not in records
            records[key]=rec
    sources={x['shuffle_rank']:x for x in jsonl(g/'source.jsonl')}
    qpes={x['shuffle_rank']:x for x in jsonl(g/'qpe.jsonl')}
    accepted=[];rejected=[];b=Budget()
    for key in state['ids']:
        rank=int(key.split('-')[0][1:]);rec=records.get(key,{})
        response=rec.get('response') or {};body=response.get('body') or {};usage=body.get('usage')
        b.settle(key,usage)
        try:
            assert response.get('status_code')==200 and body.get('status')=='completed', 'api_not_completed: '+str(rec.get('error') or body.get('error') or body.get('incomplete_details'))[:200]
            assert body.get('model')=='gpt-6.1-terra' or body.get('model','').startswith('gpt-6.1-terra-'),'wrong_model'
            txt=''.join(c.get('text','') for x in body.get('output',[]) if x.get('type')=='message' for c in x.get('content',[]) if c.get('type')=='output_text')
            value=json.loads(txt);prompts.validate(kind,value,sources[rank]['source'],qpes[rank])
            save(d/'parsed'/f'{rank:08d}.json',{'shuffle_rank':rank,'result':value,'usage':usage,'batch_id':batch['id']})
            accepted.append(rank)
        except (AssertionError,ValueError,KeyError,TypeError) as e:
            rejected.append({'shuffle_rank':rank,'error':str(e)[:400]})
            if kind=='extract':b.release(cid(rank,'merge'))
    result={'stage':kind,'batch_id':batch['id'],'status':batch['status'],'rows':len(state['ids']),
            'accepted':accepted,'rejected':rejected,'errors':batch.get('errors'),'collected_at':time.time()}
    save(d/'complete.json',result);save(ROOT/'budget-report.json',b.report())
    return result

def prepare_merge(group):
    g=ROOT/'groups'/group;d=g/'merge';d.mkdir(exist_ok=True)
    if (d/'prepared.json').exists():return
    complete=read(g/'extract'/'complete.json');rows=[];rejected=[];b=Budget()
    sources={x['shuffle_rank']:x for x in jsonl(g/'source.jsonl')};qpes={x['shuffle_rank']:x for x in jsonl(g/'qpe.jsonl')}
    for rank in complete['accepted']:
        value=read(g/'extract'/'parsed'/f'{rank:08d}.json')['result']
        try:
            body=prompts.request('merge',sources[rank]['source'],qpes[rank],value);bounded(body)
        except AssertionError as e:
            rejected.append({'shuffle_rank':rank,'error':str(e)});b.release(cid(rank,'merge'));continue
        rows.append({'custom_id':cid(rank,'merge'),'method':'POST','url':'/v1/responses','body':body})
    tmp=d/'input.tmp';tmp.write_bytes(b''.join(canonical(x)+b'\n' for x in rows));tmp.replace(d/'input.jsonl')
    save(d/'prepared.json',{'rows':len(rows),'rejected':rejected,'input_sha256':sha((d/'input.jsonl').read_bytes())})

def export(group):
    g=ROOT/'groups'/group
    if (g/'complete.json').exists():return read(g/'complete.json')
    final=read(g/'merge'/'complete.json');sources={x['shuffle_rank']:x for x in jsonl(g/'source.jsonl')}
    qpes={x['shuffle_rank']:x for x in jsonl(g/'qpe.jsonl')};out=[]
    for rank in final['accepted']:
        item=sources[rank];source=item['source'];q=qpes[rank]
        extract=read(g/'extract'/'parsed'/f'{rank:08d}.json');merge=read(g/'merge'/'parsed'/f'{rank:08d}.json')
        prompts.validate('extract',extract['result'],source,q);prompts.validate('merge',merge['result'],source,q)
        out.append({'id':source['id'],'shuffle_rank':rank,'orig_prompt':source['orig_prompt'],
            'markdown':merge['result']['markdown'],'original_gemini_markdown':source['gemini_markdown'],
            'gemini_aspect_ratio':source['gemini_aspect_ratio'],'source':source,
            'source_sha256':item['source_sha256'],'source_row':item['source_row'],
            'qpe_description':q['positive_prompt'],'qpe_aspect_ratio':q['qpe_aspect_ratio'],
            'qpe_revision':q['qpe_revision'],'extracted_dimensions':extract['result'],
            'merge_audit':{k:v for k,v in merge['result'].items() if k!='markdown'},
            'terra_model':'gpt-6.1-terra','batch_ids':[extract['batch_id'],merge['batch_id']]})
    path=g/'refined.jsonl';tmp=path.with_suffix('.tmp');tmp.write_bytes(b''.join(canonical(x)+b'\n' for x in out));tmp.replace(path)
    result={'group':group,'source_rows':len(sources),'refined_rows':len(out),'sha256':sha(path.read_bytes()),'finished_at':time.time()}
    save(g/'complete.json',result);save(ROOT/'budget-report.json',Budget().report());return result

def advance(group):
    g=ROOT/'groups'/group
    with locked(g/'pipeline.lock'):
        if (g/'complete.json').exists():return read(g/'complete.json')
        prepare(group);submit(group,'extract')
        if not collect(group,'extract'):return None
        prepare_merge(group);submit(group,'merge')
        if not collect(group,'merge'):return None
        return export(group)

def advance_resilient(group):
    import requests
    try:return advance(group)
    except (requests.RequestException,RuntimeError) as e:
        # A POST intent remains durable. The next pass reconciles it before any
        # further submission; unreconciled/duplicate intents raise AssertionError.
        event={'event':'api_wait_retry','group':group,'error':type(e).__name__+': '+str(e)[:500],'at':time.time()}
        save(ROOT/'api-retry-error.json',event);print(json.dumps(event),flush=True);return None

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['advance','watch','budget']);a.add_argument('--group',default='pilot000')
    args=a.parse_args()
    if args.mode=='budget':print(json.dumps(Budget().report(),indent=2))
    elif args.mode=='advance':print(json.dumps(advance(args.group)))
    else:
        while True:
            result=advance_resilient(args.group)
            if result:print(json.dumps(result),flush=True);break
            time.sleep(30)
