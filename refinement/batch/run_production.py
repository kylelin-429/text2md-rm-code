"""Bounded rolling QPE -> extract Batch -> merge Batch over the frozen shuffle.

Run only after the human-readable pilot audit is recorded. No API requests
outside Batch, no new GPU jobs, no interference with other devbox workloads.
"""
import fcntl,gzip,hashlib,json,os,pathlib,subprocess,time,traceback,sys
import batch_pipeline as bp
ROOT=bp.ROOT
PY='/home/coder/rm_student/.venv/bin/python'
GROUP_SIZE=1024
QPE_CHUNK_SIZE=256
MAX_BATCH_GROUPS=8  # The shared hard-cap ledger also limits in-flight admission.
MAX_QPE_GPUS=4  # Existing devbox only; claims also cover workers still loading.
PREFERRED_ADMISSION_ROWS=32  # Prefer larger groups while they remain financially possible.
MIN_ADMISSION_ROWS=1  # Fully funded tiny groups may overlap once the remaining total budget is small.
MIN_RETENTION_ROWS=32  # Pool tiny groups before evaluating aggregate acceptance.
TARGET_FINAL_ROWS=70_000  # Latest user instruction: validated final MDs, not source rows.

def final_row_room(final_rows,pending_counts,target=TARGET_FINAL_ROWS):
    pending_max=sum(pending_counts)
    assert final_rows>=0 and all(n>=0 for n in pending_counts)
    assert final_rows+pending_max<=target,'Existing pending work could exceed the final-row target; stop admission and reconcile'
    return target-final_rows-pending_max

def admission_budget_rows(budget):
    committed,actual=budget.db.execute("SELECT COALESCE(SUM(CASE WHEN state!='released' THEN COALESCE(actual,bound) ELSE 0 END),0),COALESCE(SUM(actual),0) FROM calls").fetchone()
    assert 0<=actual<=committed<=budget.limit
    return (budget.limit-committed)//(2*bp.STAGE_BOUND),(budget.limit-actual)//(2*bp.STAGE_BOUND)

def new_group_count(capacity,target_room,source_remaining,pending_groups,max_budget_rows=None):
    # Known spend eventually leaves too little money for even32 fully bounded
    # rows. Waiting for pending batches then cannot restore the preferred size.
    # Allow overlapping small groups, still funded by CURRENT uncommitted money.
    if max_budget_rows is not None:assert max_budget_rows>=capacity>=0
    budget_tail=max_budget_rows is not None and max_budget_rows<PREFERRED_ADMISSION_ROWS
    floor=PREFERRED_ADMISSION_ROWS if pending_groups and not budget_tail else MIN_ADMISSION_ROWS
    if capacity<floor:return 0
    return int(min(GROUP_SIZE,capacity,target_room,source_remaining))

def status(phase,**kw):
    report={'phase':phase,'at':time.time(),'budget':bp.Budget().report(),**kw}
    bp.save(ROOT/'production-status.json',report)
    print(json.dumps(report),flush=True)

def gpu_free():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [int(x.split(',')[0]) for x in raw.splitlines() if int(x.split(',')[1].strip())<1000 and int(x.split(',')[2].strip())==0]

def launch_qpe(group,free):
    from prepare_index import select
    g=ROOT/'groups'/group;plan=bp.read(g/'plan.json')
    if not (g/'source.jsonl').exists():select(plan['start'],plan['count'],g/'source.jsonl')
    source=bp.jsonl(g/'source.jsonl');processes=[]
    # Save the original worker split; retries must not silently alter batch layout.
    split_path=g/'qpe-split.json'
    if split_path.exists():split=bp.read(split_path)
    else:
        # Keep spare cards useful when budget admission yields a partial group.
        n=min(len(free),4,max(1,(len(source)+127)//128));split=[list(range(k,len(source),n)) for k in range(n)];bp.save(split_path,split)
    assert len(free)>=len(split),'Insufficient idle GPUs for recorded replica layout'
    for worker,indices in enumerate(split):
        inp=g/f'source-worker{worker}.jsonl';out=g/f'qpe-worker{worker}.jsonl'
        raw=b''.join(bp.canonical(source[i])+b'\n' for i in indices)
        if inp.exists():assert inp.read_bytes()==raw
        else:inp.write_bytes(raw)
        if len(bp.jsonl(out))==len(indices):continue
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(free[worker]);env['OMP_NUM_THREADS']='8';env['TOKENIZERS_PARALLELISM']='false'
        with (g/f'qpe-worker{worker}.log').open('ab') as log:
            p=subprocess.Popen([PY,'-u',str(ROOT/'qpe_generate.py'),'--input',str(inp),'--output',str(out),'--max-num-seqs',str(QPE_CHUNK_SIZE),'--chunk-size',str(QPE_CHUNK_SIZE)],
                cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(p)
        bp.save(g/f'worker{worker}-process.json',{'pid':p.pid,'gpu':free[worker],'started_at':time.time()})
    return processes

def assemble_qpe(group):
    g=ROOT/'groups'/group;plan=bp.read(g/'plan.json');out=[]
    for k in range(len(bp.read(g/'qpe-split.json'))):out.extend(bp.jsonl(g/f'qpe-worker{k}.jsonl'))
    assert len(out)==plan['count'] and {x['shuffle_rank'] for x in out}==set(range(plan['start'],plan['start']+plan['count']))
    temp=g/'qpe.tmp';temp.write_bytes(b''.join(bp.canonical(x)+b'\n' for x in sorted(out,key=lambda x:x['shuffle_rank'])));temp.replace(g/'qpe.jsonl')

def available_qpe_gpus(active):
    claimed=[gpu for job in active.values() for gpu in job['gpus']]
    assert len(claimed)==len(set(claimed))<=MAX_QPE_GPUS
    # A new child can still look idle to nvidia-smi before CUDA initializes.
    # Keep its explicit claim until the whole group's children have exited.
    return [gpu for gpu in gpu_free() if gpu not in claimed][:MAX_QPE_GPUS-len(claimed)]

def start_qpe_group(group,active,free):
    claimed={gpu for job in active.values() for gpu in job['gpus']}
    assert group not in active and free and len(free)==len(set(free))
    assert not claimed.intersection(free) and len(claimed)+len(free)<=MAX_QPE_GPUS
    active[group]={'processes':[],'gpus':tuple(free)}
    processes=launch_qpe(group,free)
    split=bp.read(ROOT/'groups'/group/'qpe-split.json')
    assert 0<len(split)<=len(free)
    active[group]={'processes':processes,'gpus':tuple(free[:len(split)])}
    return processes

def reap_qpe_groups(active):
    for group,job in list(active.items()):
        processes=job['processes']
        if all(p.poll() is not None for p in processes):
            assert all(p.returncode==0 for p in processes),'QPE worker failed; retain outputs and budget for recovery'
            assemble_qpe(group);advance_checked(group);del active[group]

def summary():
    complete=[bp.read(p) for p in sorted((ROOT/'groups').glob('*/complete.json'))]
    budget=bp.Budget().report();bp.save(ROOT/'budget-report.json',budget)
    value={'groups_complete':len(complete),'source_rows':sum(x['source_rows'] for x in complete),
        'refined_rows':sum(x['refined_rows'] for x in complete),'budget':budget,'groups':complete,'at':time.time()}
    bp.save(ROOT/'summary.json',value);return value

def reviewed_retention_exception(record):
    """Resume only an individually reviewed, immutable rejected-row cluster."""
    path=ROOT/'quality-reviews'/(record['group']+'.json')
    if not path.exists():return False
    review=bp.read(path)
    assert review['decision']=='continue_with_rejected_rows_excluded'
    assert review['completion']==record,'Reviewed completion changed'
    files={'source.jsonl','qpe.jsonl','refined.jsonl','complete.json',
           'prepared.json','extract/input.jsonl','extract/output_file_id.jsonl',
           'extract/complete.json','merge/input.jsonl','merge/output_file_id.jsonl',
           'merge/prepared.json','merge/complete.json'}
    assert set(review['artifact_sha256'])==files
    group=ROOT/'groups'/record['group']
    for name,digest in review['artifact_sha256'].items():
        assert bp.sha((group/name).read_bytes())==digest,'Reviewed artifact changed: '+name
    assert review['audit_file']=='quality-review-'+record['group']+'-audit.json'
    audit_path=ROOT/review['audit_file']
    assert bp.sha(audit_path.read_bytes())==review['audit_sha256']
    audit=bp.read(audit_path)
    assert audit['group']==record['group'] and audit['source_rows']==record['source_rows']
    assert audit['validated_exported_rows']==record['refined_rows']
    assert set(audit['rejected_ranks'])==set(review['reviewed_rejected_ranks'])
    assert len(audit['rejected_ranks'])+record['refined_rows']==record['source_rows']
    window=audit['recent_completed_window']
    assert window['source_rows']>=1000 and window['refined_rows']>=0.90*window['source_rows']
    assert record['group'] in window['groups']
    return True

def validate_retention(records):
    large=[];small=[]
    for record in records:
        assert 0<=record['refined_rows']<=record['source_rows'] and record['source_rows']>0
        (large if record['source_rows']>=MIN_RETENTION_ROWS else small).append(record)
    reviewed=[]
    for record in large:
        if record['refined_rows']<0.90*record['source_rows']:
            assert reviewed_retention_exception(record),f"Group {record['group']} acceptance below90%; review failures before continuing"
            reviewed.append(record['group'])
    small.sort(key=lambda r:(r['finished_at'],r['group']),reverse=True)
    window=[];source_rows=refined_rows=0
    for record in small:
        window.append(record['group']);source_rows+=record['source_rows'];refined_rows+=record['refined_rows']
        if source_rows>=MIN_RETENTION_ROWS:break
    evaluated=source_rows>=MIN_RETENTION_ROWS
    if evaluated:
        assert refined_rows>=0.90*source_rows,f'Tiny-group window acceptance below90%: {refined_rows}/{source_rows}; review failures before continuing'
    return {'large_groups_checked':len(large),'small_window_groups':window,
        'small_window_source_rows':source_rows,'small_window_refined_rows':refined_rows,
        'small_gate_evaluated':evaluated,'minimum_window_rows':MIN_RETENTION_ROWS,
        'individually_reviewed_groups':reviewed}

def check_completed_retention():
    result=validate_retention([bp.read(p) for p in (ROOT/'groups').glob('*/complete.json')])
    bp.save(ROOT/'retention-status.json',result)
    return result

def advance_checked(group):
    result=bp.advance_resilient(group)
    if result:check_completed_retention()
    return result

def consolidate():
    targets=list((ROOT/'groups').glob('*/refined.jsonl'))
    targets.sort(key=lambda p:0 if p.parent.name=='pilot000' else bp.read(p.parent/'plan.json')['start'])
    dest=ROOT/'all-refined.jsonl.gz';temp=ROOT/'all-refined.jsonl.gz.tmp'
    count=0;previous=-1;content_hash=hashlib.sha256()
    with gzip.open(temp,'wb',compresslevel=6) as out:
        for p in targets:
            receipt=bp.read(p.parent/'complete.json')
            assert bp.sha(p.read_bytes())==receipt['sha256']
            with p.open('rb') as f:
                for line in f:
                    row=json.loads(line);rank=row['shuffle_rank'];assert rank>previous
                    assert row['gemini_aspect_ratio']==row['source']['gemini_aspect_ratio']
                    assert row['orig_prompt']==row['source']['orig_prompt']
                    assert row['original_gemini_markdown']==row['source']['gemini_markdown']
                    previous=rank;count+=1;content_hash.update(line);out.write(line)
    temp.replace(dest)
    receipt={'path':str(dest),'rows':count,'bytes':dest.stat().st_size,
        'uncompressed_sha256':content_hash.hexdigest(),'sha256':bp.sha(dest.read_bytes())}
    bp.save(ROOT/'delivery.json',receipt);return receipt

def main():
    with (ROOT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gate=bp.read(ROOT/'pilot-review.json');assert gate['approved_for_scale']
        assert gate['pilot_refined_sha256']==bp.read(ROOT/'groups'/'pilot000'/'complete.json')['sha256']
        check_completed_retention()
        index=bp.read(ROOT/'index-ready.json');pilot=bp.read(ROOT/'groups'/'pilot000'/'complete.json')
        total=index['rows'];active_gpu={};last_report=0
        # An interrupted controller must not launch a second copy of live owned GPU workers.
        for p in (ROOT/'groups').glob('*/worker*-process.json'):
            identity=bp.read(p);cmd=pathlib.Path(f"/proc/{identity['pid']}/cmdline")
            assert not cmd.exists() or str(ROOT/'qpe_generate.py').encode() not in cmd.read_bytes(), 'Previous owned GPU worker still running; reconcile before restart'
        while True:
            plans=sorted((ROOT/'groups').glob('batch*/plan.json'))
            pending=[p.parent for p in plans if not (p.parent/'complete.json').exists()]
            for g in pending:
                if (g/'qpe.jsonl').exists():advance_checked(g.name)
            reap_qpe_groups(active_gpu)
            # Any unfinished plan must be recovered before allocating another random prefix.
            plans=sorted((ROOT/'groups').glob('batch*/plan.json'))
            pending=[p.parent for p in plans if not (p.parent/'complete.json').exists()]
            qpe_waiting=[g for g in pending if not (g/'qpe.jsonl').exists() and g.name not in active_gpu]
            if qpe_waiting:
                free=available_qpe_gpus(active_gpu)
                split_path=qpe_waiting[0]/'qpe-split.json'
                required=len(bp.read(split_path)) if split_path.exists() else 1
                if len(free)>=required:
                    group=qpe_waiting.pop(0).name;processes=start_qpe_group(group,active_gpu,free)
                    status('qpe_generating',group=group,pids=[p.pid for p in processes])
            next_rank=max([32]+[bp.read(p)['start']+bp.read(p)['count'] for p in plans])
            budget=bp.Budget();capacity,max_budget_rows=admission_budget_rows(budget)
            final_rows=sum(bp.read(p)['refined_rows'] for p in (ROOT/'groups').glob('*/complete.json'))
            pending_max=sum(bp.read(g/'plan.json')['count'] for g in pending)
            target_room=final_row_room(final_rows,[bp.read(g/'plan.json')['count'] for g in pending])
            group_limit=MAX_BATCH_GROUPS
            count=new_group_count(capacity,target_room,total-next_rank,len(pending),max_budget_rows)
            if not qpe_waiting and len(pending)<group_limit and count>0:
                free=available_qpe_gpus(active_gpu)
                if free:
                    group=f'batch{next_rank:08d}';g=ROOT/'groups'/group
                    entries={bp.cid(rank,kind):bp.STAGE_BOUND for rank in range(next_rank,next_rank+count) for kind in ['extract','merge']}
                    assert budget.reserve(entries),'Budget changed concurrently'
                    bp.save(g/'plan.json',{'start':next_rank,'count':count,'created_at':time.time()})
                    processes=start_qpe_group(group,active_gpu,free)
                    status('qpe_generating',group=group,count=count,pids=[p.pid for p in processes])
            if not active_gpu and not pending and (final_rows>=TARGET_FINAL_ROWS or next_rank>=total or capacity<MIN_ADMISSION_ROWS):
                value=summary();delivery=consolidate();assert delivery['rows']==value['refined_rows']
                reason='target_rows' if final_rows>=TARGET_FINAL_ROWS else ('budget_boundary' if next_rank<total else 'all_source_rows')
                status('finished_'+reason,summary=value,delivery=delivery,target_final_rows=TARGET_FINAL_ROWS)
                bp.save(ROOT/'production-complete.json',{'reason':reason,'target_final_rows':TARGET_FINAL_ROWS,'delivery':delivery,**value});return
            if time.time()-last_report>60:
                value=summary();status('running',next_shuffle_rank=next_rank,active_qpe_group=next(iter(active_gpu)) if len(active_gpu)==1 else None,active_qpe_groups={g:{'gpus':list(job['gpus']),'pids':[p.pid for p in job['processes']]} for g,job in active_gpu.items()},pending_groups=len(pending),refined_rows=value['refined_rows'],target_final_rows=TARGET_FINAL_ROWS,pending_max_final_rows=pending_max)
                last_report=time.time()
            time.sleep(20)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        status('failed',error=type(e).__name__+': '+str(e));traceback.print_exc();sys.exit(1)
