"""Low-concurrency recovery after the main runner exhausts transient errors."""
from pathlib import Path
import concurrent.futures, json, os, time, fcntl
import run as runner

R=Path(__file__).resolve().parent;read=lambda p:json.loads(p.read_text())
lock=(R/'recovery.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
runner.C['max_attempts']=6;runner.C['retry_backoff_base_seconds']=10
# Preserve generation settings; allow slow service responses more time before
# retrying and potentially paying for another identical request.
runner.C['read_timeout_seconds']=2400
protocol={'workers':2,'initial_attempts':3,'max_total_attempts':6,'cooldown_seconds':60,
          'retry_backoff_base_seconds':10,'read_timeout_seconds':2400,'same_model_prompts_schema_images':True,
          'eligible_errors':['HTTP 429/500/502/503/504','ReadTimeout','ConnectionError']}
runner.save(R/'recovery-protocol.json',protocol)
previous=read(R/'recovery.json') if (R/'recovery.json').exists() else {}
active={};seen=set(previous.get('retried',[]));outcomes=previous.get('outcomes',{})
def state(status):
    runner.save(R/'recovery.json',{'status':status,'pid':os.getpid(),'at':time.time(),
        'active':list(active.values()),'retried':sorted(seen),'outcomes':outcomes,**protocol})
def eligible(x):
    sid=x['sample_id'];d=R/'runs/HIGH'/sid
    if (R/'results/HIGH'/(sid+'.json')).exists():return False
    step='02_union' if (d/'01_image/valid.json').exists() else '01_image'
    p=d/step/'attempt-03/error.json'
    if not p.exists() or time.time()-p.stat().st_mtime<60:return False
    e=read(p)
    return e.get('status') in [429,500,502,503,504] or e.get('type') in ['ReadTimeout','ConnectionError']
state('watching')
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    while True:
        for f in list(active):
            if f.done():
                sid=active.pop(f)
                try:outcomes[sid]=bool(f.result())
                except Exception as e:outcomes[sid]=False;print(repr(e),flush=True)
                print(json.dumps({'recovered':sid,'complete':outcomes[sid]}),flush=True)
        for x in runner.ROWS:
            sid=x['sample_id']
            if len(active)<2 and sid not in seen and eligible(x):
                seen.add(sid);active[pool.submit(runner.task,(x,'HIGH'))]=sid
        primary=read(R/'process.json')
        # A newly exhausted main-worker error may still be in its cooldown.
        untried=[]
        for x in runner.ROWS:
            sid=x['sample_id']
            if sid in seen or (R/'results/HIGH'/(sid+'.json')).exists():continue
            untried.extend((R/'runs/HIGH'/sid).glob('*/attempt-03/error.json'))
        if primary['status'] in ['complete','partial','failed','blocked'] and not active:
            waiting=False
            for p in untried:
                e=read(p)
                if (e.get('status') in [429,500,502,503,504] or e.get('type') in ['ReadTimeout','ConnectionError']) and time.time()-p.stat().st_mtime<60:waiting=True
            if not waiting:break
        state('running' if active else 'watching');time.sleep(10)
count=len(list((R/'results/HIGH').glob('*.json')))
state('complete' if count==len(runner.ROWS) else 'partial')
