"""Exercise drained-tail admission using the real SQLite money ledger.

No API calls or GPU workers. Extraction and merge settle separately, including
rejections, so the simulation covers pending liability and final-row backfill.
"""
import pathlib,tempfile
import batch_pipeline as bp
from run_production import new_group_count,final_row_room,PREFERRED_ADMISSION_ROWS,validate_retention

usage={'input_tokens':100,'output_tokens':1600,'input_tokens_details':{
    'cache_write_tokens':0,'cache_write_tokens_details':{'ttl_30m_tokens':0,'ttl_12h_tokens':0}}}

def exercise(directory,limit,target):
    budget=bp.Budget(pathlib.Path(directory)/f'{target}.sqlite',limit=limit)
    done=rank=0;pending=[];completed=[];small_tail=False;waited_for_pending=False
    for iteration in range(10000):
        capacity=(budget.limit-budget.total())//(2*bp.STAGE_BOUND)
        room=final_row_room(done,[g['count'] for g in pending],target)
        count=new_group_count(capacity,room,100000-rank,len(pending))
        if count:
            ids=list(range(rank,rank+count));rank+=count
            assert budget.reserve({bp.cid(r,s):bp.STAGE_BOUND for r in ids for s in ['extract','merge']})
            small_tail|=count<PREFERRED_ADMISSION_ROWS and not pending
            pending.append({'ids':ids,'count':count,'stage':'extract'})
        elif pending and 0<capacity<PREFERRED_ADMISSION_ROWS and room:
            waited_for_pending=True
        assert done+sum(g['count'] for g in pending)<=target
        assert budget.total()<=budget.limit
        if pending:
            group=pending[0]
            if group['stage']=='extract':
                accepted=[]
                for r in group['ids']:
                    budget.settle(bp.cid(r,'extract'),usage)
                    if r%17==0:budget.release(bp.cid(r,'merge'))
                    else:accepted.append(r)
                group['accepted']=accepted;group['stage']='merge'
            else:
                for r in group['accepted']:budget.settle(bp.cid(r,'merge'),usage)
                completed.append({'group':str(group['ids'][0]),'source_rows':group['count'],
                    'refined_rows':len(group['accepted']),'finished_at':iteration})
                validate_retention(completed)
                done+=len(group['accepted']);pending.pop(0)
        if not pending and (done==target or (budget.limit-budget.total())//(2*bp.STAGE_BOUND)==0):break
    else:raise AssertionError('Tail admission must terminate')
    assert budget.db.execute("SELECT COUNT(*) FROM calls WHERE state NOT IN ('settled','released')").fetchone()[0]==0
    assert done<=target and budget.total()<=budget.limit
    if done<target:
        assert budget.limit-budget.total()<2*bp.STAGE_BOUND
        assert small_tail and waited_for_pending
    else:assert done==target
    return done,budget.total()

with tempfile.TemporaryDirectory() as directory:
    exercise(directory,12_000_000,10000)
    exercise(directory,12_000_000,80)
print('PASS: drained budget tail, in-flight liability, rejection backfill, exact target, hard cap and no unresolved reservations')
