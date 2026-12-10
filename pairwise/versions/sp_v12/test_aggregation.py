from aggregation import validate,aggregate,CHAINS

def e(a,b):return {'assessment_status':'scorable','task_intent':'test','evidence_chains':{k:{'A':{'strengths':[],'issues':[]},'B':{'strengths':[],'issues':[]},'comparison':'observed'} for k in CHAINS},'overall_scores':{'A':{'score':a,'reason':'reason'},'B':{'score':b,'reason':'reason'}},'decisive_tradeoff':'test','input_notes':[]}
# Reverse-order labels must be mapped before averaging.
x=aggregate({'ab':e(90,80),'ba':e(90,70)})
assert x['mean_scores']=={'a':80.0,'b':85.0} and x['winner_slot']=='b' and x['consistency']=='opposite_direction'
# Same underlying winner in both orders.
x=aggregate({'ab':e(91,80),'ba':e(82,90)})
assert x['mean_scores']=={'a':90.5,'b':81.0} and x['winner_slot']=='a' and x['consistency']=='same_direction'
# Exact decimal ties must not be broken by floating point addition.
x=aggregate({'ab':e(85.1,85.2),'ba':e(85.2,85.3)})
assert x['winner_slot']=='tie' and x['mean_scores']=={'a':85.2,'b':85.2}
# Do not discard an orientation tie or average only the available order.
assert aggregate({'ab':e(80,80),'ba':e(81,85)})['consistency']=='one_tie'
assert aggregate({'ab':e(80,80),'ba':e(85,85)})['consistency']=='both_tie'
try:aggregate({'ab':e(90,80)})
except AssertionError:pass
else:raise AssertionError('Partial two-order result was accepted')
for bad in [-1,101,float('nan')]:
 try:validate(e(bad,80))
 except AssertionError:pass
 else:raise AssertionError('Invalid score accepted')
print('PASS: swapped identity mapping, score means, exact ties, order conflicts, partial results and score validation')
