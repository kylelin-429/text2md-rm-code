import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
os.environ['QPE_EXPERIMENT_ROOT']=str(ROOT)
import batch_pipeline as bp

def lines(path):
    if not path.exists():return []
    return [json.loads(s) for s in path.read_bytes().split(b'\n')[:-1] if s]
def immutable(path,rows):
    body=b''.join(bp.canonical(x)+b'\n' for x in rows)
    if path.exists():assert path.read_bytes()==body
    else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body)

def source(case,attempt=0):
    value=dict(id=case['id'],dataset=case['dataset'],case_id=case['case_id'],
        orig_prompt=case['query'],gemini_markdown=case['original_markdown'],
        gemini_aspect_ratio=case['render_input'].get('aspect_ratio',case['render_input']['width']/case['render_input']['height']),
        width=case['render_input']['width'],height=case['render_input']['height'],
        md2json_seed=case['render_input']['md2json_seed'],image_seed=case['render_input']['image_seed'],
        category=case['category'],in_metrics=case['in_metrics'],baseline_image_s3=case['baseline_image_s3'])
    return dict(shuffle_rank=case['cohort_index']+1083*attempt,source_row=case['cohort_index'],
        source_id=case['id'],source=value,source_sha256=bp.sha(bp.canonical(value)))

def update_outputs(cases):
    chosen={};attempts={}
    for group in sorted((ROOT/'groups').glob('*')):
        if not (group/'complete.json').exists():continue
        for s in lines(group/'source.jsonl'):attempts[s['source_row']]=max(attempts.get(s['source_row'],-1),s['shuffle_rank']//1083)
        for row in lines(group/'refined.jsonl'):
            i=row['source_row']
            if i not in chosen or row['shuffle_rank']<chosen[i]['shuffle_rank']:chosen[i]=row
    ordered=[chosen[i] for i in sorted(chosen)]
    body=b''.join(bp.canonical(x)+b'\n' for x in ordered)
    p=ROOT/'all-refined.jsonl';t=p.with_suffix('.tmp');t.write_bytes(body);t.replace(p)
    render=[]
    for i,row in sorted(chosen.items()):
        c=cases[i]
        render.append(dict(index=i,id=c['id']+'--qpe4d',source_case_id=c['case_id'],dataset=c['dataset'],
            user_prompt=c['query'],markdown=row['markdown'],format_valid=True,
            width=c['render_input']['width'],height=c['render_input']['height'],
            md2json_seed=c['render_input']['md2json_seed'],image_seed=c['render_input']['image_seed'],
            in_metrics=c['in_metrics'],category=c['category'],baseline_image_s3=c['baseline_image_s3'],
            refinement_batch_ids=row['batch_ids']))
    p=ROOT/'render-inputs.jsonl';t=p.with_suffix('.tmp');t.write_bytes(b''.join(bp.canonical(x)+b'\n' for x in render));t.replace(p)
    bp.save(ROOT/'merge-progress.json',dict(at=time.time(),refined=len(chosen),expected=1083,
        prisma=sum(cases[i]['dataset']=='prism' for i in chosen),vqa=sum(cases[i]['dataset']=='vqa' for i in chosen),
        budget=bp.Budget().report(),completed_attempts=attempts))
    return chosen,attempts

def main():
    with (ROOT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        access=bp.api('GET','/models/gpt-6.1-terra').json();assert access['id']=='gpt-6.1-terra'
        bp.save(ROOT/'terra-model-access.json',access)
        while not (ROOT/'cases.jsonl').exists():time.sleep(10)
        cases=lines(ROOT/'cases.jsonl');assert len(cases)==1083
        inputs={x['shuffle_rank']:x for x in lines(ROOT/'query-sources.jsonl')}
        while True:
            qpes={x['shuffle_rank']:x for x in lines(ROOT/'qpe-query-raw.jsonl')}
            chosen,attempts=update_outputs(cases)
            for start in range(0,1083,128):
                end=min(start+128,1083);group=f'base-{start:04d}';g=ROOT/'groups'/group
                if not all(i in qpes for i in range(start,end)):continue
                src=[];qs=[]
                for i in range(start,end):
                    q=dict(qpes[i]);assert q['source_sha256']==inputs[i]['source_sha256']
                    assert inputs[i]['source']['orig_prompt']==cases[i]['query']
                    q['query_sha256']=bp.sha(cases[i]['query'].encode());src.append(source(cases[i]));qs.append(q)
                immutable(g/'source.jsonl',src);immutable(g/'qpe.jsonl',qs)
                if not (g/'prepared.json').exists():bp.prepare(group)
                bp.advance_resilient(group)
            chosen,attempts=update_outputs(cases)
            # Retry only failed validation/API cases, at most twice; never select by image or score.
            for i,attempt in sorted(attempts.items()):
                if i in chosen or attempt>=2 or i not in qpes:continue
                next_attempt=attempt+1;group=f'retry-{next_attempt}-{i:04d}';g=ROOT/'groups'/group
                s=source(cases[i],next_attempt);q=dict(qpes[i]);q.update(shuffle_rank=s['shuffle_rank'],
                    query_sha256=bp.sha(cases[i]['query'].encode()),qpe_reused_from_rank=i)
                immutable(g/'source.jsonl',[s]);immutable(g/'qpe.jsonl',[q])
                if not (g/'prepared.json').exists():bp.prepare(group)
                bp.advance_resilient(group)
            chosen,attempts=update_outputs(cases)
            print(json.dumps(dict(event='merge_progress',qpe=len(qpes),refined=len(chosen),total=1083)),flush=True)
            if len(chosen)==1083:
                bp.save(ROOT/'merge-complete.json',dict(at=time.time(),refined=1083,budget=bp.Budget().report()));return
            if len(attempts)==1083 and all(i in chosen or a>=2 for i,a in attempts.items()):
                bp.save(ROOT/'merge-terminal-failures.json',dict(at=time.time(),failed=[cases[i]['id'] for i in attempts if i not in chosen]));return
            time.sleep(20)

if __name__=='__main__':main()
