"""Test tighter worst-case reservations without API calls or real ledgers."""
import copy,pathlib,tempfile
import batch_pipeline as b

def body(text='A tree'):
    return {'model':'gpt-6.1-terra','max_output_tokens':b.MAX_OUTPUT,
            'input':[{'role':'system','content':'Read the text.'},{'role':'user','content':text}]}

def item(key,value):return {'custom_id':key,'body':value}

with tempfile.TemporaryDirectory() as directory:
    root=pathlib.Path(directory);value=body();request=item('extract',value)
    budget=b.Budget(root/'cap.sqlite',limit=b.STAGE_BOUND*2)
    assert budget.reserve({'extract':b.STAGE_BOUND,'future-merge':b.STAGE_BOUND})
    budget.bind('extract',b.sha(b.canonical(value)),'batch-one')
    old=budget.total();result=budget.tighten_request_bounds([request]);new=budget.total()
    expected=(len(b.canonical(value))+b.INPUT_MARGIN)*5+b.MAX_OUTPUT*15
    expected=(expected+3)//4
    assert new==expected+b.STAGE_BOUND<old
    assert budget.db.execute("SELECT bound FROM calls WHERE id='future-merge'").fetchone()[0]==b.STAGE_BOUND
    budget.settle('extract',None)
    assert budget.total()==new,'Unknown usage must retain the entire request upper bound'
    assert budget.tighten_request_bounds([request])['pending_bounds_reduced']==0
    assert budget.reserve({'extra':old-new}) and not budget.reserve({'overflow':1})
    assert budget.total()==budget.limit
    budget.settle('extract',{'input_tokens':10,'output_tokens':50,'input_tokens_details':{
        'cache_write_tokens_details':{'ttl_30m_tokens':0,'ttl_12h_tokens':0},'cache_write_tokens':0}})
    settled=budget.report()['usage_cost_usd']
    budget.tighten_request_bounds([request])
    assert budget.report()['usage_cost_usd']==settled==0.000130
    assert budget.db.execute("SELECT state,batch_id FROM calls WHERE id='extract'").fetchone()==('settled','batch-one')

    rollback=b.Budget(root/'rollback.sqlite')
    requests=[item('one',value),item('two',body('Another tree'))]
    assert rollback.reserve({r['custom_id']:b.STAGE_BOUND for r in requests})
    for r in requests:rollback.bind(r['custom_id'],b.sha(b.canonical(r['body'])),'same-batch')
    bad=copy.deepcopy(requests);bad[1]['body']['input'][1]['content']='Different request'
    try:rollback.tighten_request_bounds(bad);raise RuntimeError('Hash mismatch must fail')
    except AssertionError:pass
    assert rollback.total()==b.STAGE_BOUND*2,'A later failure must roll back the entire tightening transaction'

    maximum=body('');maximum['input'][1]['content']='x'*(b.MAX_BYTES-len(b.canonical(maximum)))
    assert len(b.canonical(maximum))==b.MAX_BYTES
    worst=b.Budget(root/'maximum.sqlite');assert worst.reserve({'max':b.STAGE_BOUND})
    worst.bind('max',b.sha(b.canonical(maximum)))
    assert worst.tighten_request_bounds([item('max',maximum)])['pending_bounds_reduced']==0
    assert worst.total()==b.STAGE_BOUND

    nontext=body();nontext['input'][1]['content']=[{'type':'input_image','image_url':'example'}]
    try:worst.tighten_request_bounds([item('max',nontext)]);raise RuntimeError('Non-text input must fail')
    except AssertionError:pass
    assert worst.total()==b.STAGE_BOUND

print('PASS: deterministic byte bound, future-stage protection, unknown usage, settled-cost preservation, atomic rollback, maximum-size bound, non-text rejection')
