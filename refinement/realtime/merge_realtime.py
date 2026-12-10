import concurrent.futures as cf,fcntl,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['QPE_EXPERIMENT_ROOT']=str(ROOT)
import terra_prompts as prompts
from merge_orchestrate import source
from realtime_common import call,parse_response,save,canonical,sha
CASES=[json.loads(s) for s in (ROOT/'cases.jsonl').read_text().splitlines()]
QPES={r['shuffle_rank']:r for r in [json.loads(s) for s in (ROOT/'qpe-query-raw.jsonl').read_text().splitlines()]}
class PendingBatch(Exception):pass
def stage(i,kind,src,q,extracted=None):
 group=ROOT/'groups'/f'base-{(i//128)*128:04d}'/kind
 parsed=group/'parsed'/f'{i:08d}.json'
 if parsed.exists():
  r=json.loads(parsed.read_text());prompts.validate(kind,r['result'],src,q);return r['result'],{'transport':'batch','id':r['batch_id']}
 if ((group/'state.json').exists() or (group/'intent.json').exists()) and not (group/'complete.json').exists():raise PendingBatch()
 for attempt in range(3):
  path=ROOT/'realtime/cases'/f'{i:04d}'/kind/str(attempt)
  body=prompts.request(kind,src,q,extracted)
  response=call(path,'/responses',body)
  assert response.get('model')=='gpt-6.1-terra' or response.get('model','').startswith('gpt-6.1-terra-')
  try:
   value=parse_response(response);prompts.validate(kind,value,src,q)
  except (AssertionError,ValueError,KeyError) as e:save(path/'invalid.json',dict(error=str(e)));continue
  save(path/'parsed.json',value);return value,{'transport':'realtime','id':response['id']}
 raise ValueError(kind+' validation failed after three realtime attempts')
def worker(i):
 c=CASES[i];q=QPES[i];s=source(c);src=s['source']
 assert q['ok'];prompts.check_source(src)
 ex,ex_origin=stage(i,'extract',src,q)
 merged,merge_origin=stage(i,'merge',src,q,ex)
 out=dict(id=c['id'],shuffle_rank=i,source_row=i,source=src,source_sha256=s['source_sha256'],
  orig_prompt=c['query'],markdown=merged['markdown'],original_gemini_markdown=c['original_markdown'],
  gemini_aspect_ratio=src['gemini_aspect_ratio'],qpe_description=q['positive_prompt'],qpe_aspect_ratio=q['qpe_aspect_ratio'],qpe_revision=q['qpe_revision'],
  extracted_dimensions=ex,merge_audit={k:v for k,v in merged.items() if k!='markdown'},terra_model='gpt-6.1-terra',
  stage_origins={'extract':ex_origin,'merge':merge_origin},
  batch_ids=[x['id'] for x in [ex_origin,merge_origin] if x['transport']=='batch'],
  realtime_response_ids=[x['id'] for x in [ex_origin,merge_origin] if x['transport']=='realtime'])
 save(ROOT/'realtime/merged'/f'{i:04d}.json',out)
 return i
def update():
 data=[json.loads(p.read_text()) for p in sorted((ROOT/'realtime/merged').glob('*.json'))]
 body=b''.join(canonical(x)+b'\n' for x in data)
 p=ROOT/'all-refined.jsonl';t=p.with_suffix('.tmp');t.write_bytes(body);t.replace(p)
 inputs=[]
 for row in data:
  i=row['source_row'];c=CASES[i];r=c['render_input']
  inputs.append(dict(index=i,id=c['id']+'--qpe4d',source_case_id=c['case_id'],dataset=c['dataset'],user_prompt=c['query'],markdown=row['markdown'],format_valid=True,width=r['width'],height=r['height'],md2json_seed=r['md2json_seed'],image_seed=r['image_seed'],in_metrics=c['in_metrics'],category=c['category'],baseline_image_s3=c['baseline_image_s3'],refinement_batch_ids=row['batch_ids'],refinement_api_response_ids=row['realtime_response_ids']))
 p=ROOT/'render-inputs.jsonl';t=p.with_suffix('.tmp');t.write_bytes(b''.join(canonical(x)+b'\n' for x in inputs));t.replace(p)
 save(ROOT/'merge-progress.json',dict(at=time.time(),refined=len(data),expected=1083,prism=sum(r['dataset']=='prism' for r in inputs),vqa=sum(r['dataset']=='vqa' for r in inputs),transport='realtime',concurrency=48))
 return {r['source_row'] for r in data}
def main():
 with (ROOT/'merge.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for d in ['realtime/merged','realtime/errors']:(ROOT/d).mkdir(parents=True,exist_ok=True)
  done=update();last=0;futures={};blocked={}
  with cf.ThreadPoolExecutor(max_workers=48) as pool:
   while len(done)<1083:
    active=set(futures.values())
    for i in sorted(range(1083),key=lambda i:(i if i<700 else i-700,i)):
     if len(futures)>=48:break
     if i in done or i in active or (ROOT/'realtime/errors'/f'{i:04d}.json').exists() or blocked.get(i,0)>time.time():continue
     futures[pool.submit(worker,i)]=i
    ready,_=cf.wait(futures,timeout=1,return_when=cf.FIRST_COMPLETED) if futures else (set(),set())
    for f in ready:
     i=futures.pop(f)
     try:f.result();done.add(i)
     except PendingBatch:blocked[i]=time.time()+5
     except Exception as e:save(ROOT/'realtime/errors'/f'{i:04d}.json',dict(index=i,error=repr(e),at=time.time()));print(json.dumps(dict(event='error',index=i,error=str(e)[:300])),flush=True)
    if time.time()-last>5:
     done=update();last=time.time();print(json.dumps(dict(event='merge_realtime',refined=len(done),running=len(futures))),flush=True)
    if not futures:time.sleep(1)
    errors=list((ROOT/'realtime/errors').glob('*.json'))
    if len(done)+len(errors)==1083:save(ROOT/'merge-terminal-failures.json',dict(failed=[p.stem for p in errors]));return
  update();save(ROOT/'merge-complete.json',dict(at=time.time(),refined=1083,transport='realtime'))
if __name__=='__main__':main()
