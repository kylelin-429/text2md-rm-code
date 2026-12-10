"""Frozen validation, A/B-to-identity mapping and exact two-order score averaging."""
import math
from decimal import Decimal
ORDERS={'ab':{'A':'a','B':'b'},'ba':{'A':'b','B':'a'}}
CHAINS=['query_to_md','md_to_image','query_to_image']
def validate(x):
 assert set(x)=={'assessment_status','task_intent','evidence_chains','overall_scores','decisive_tradeoff','input_notes'}
 assert x['assessment_status'] in ['scorable','insufficient_evidence']
 assert isinstance(x['task_intent'],str) and isinstance(x['decisive_tradeoff'],str)
 assert isinstance(x['input_notes'],list) and all(isinstance(v,str) for v in x['input_notes'])
 assert set(x['evidence_chains'])==set(CHAINS)
 for c in x['evidence_chains'].values():
  assert set(c)=={'A','B','comparison'} and isinstance(c['comparison'],str)
  for label in ['A','B']:
   assert set(c[label])=={'strengths','issues'}
   for k in ['strengths','issues']:assert isinstance(c[label][k],list) and all(isinstance(v,str) for v in c[label][k])
 assert set(x['overall_scores'])=={'A','B'}
 for value in x['overall_scores'].values():
  assert set(value)=={'score','reason'} and isinstance(value['reason'],str)
  s=value['score'];assert type(s) in [int,float] and math.isfinite(s) and 0<=s<=100
 return x

def mapped_scores(evaluation,order):
 validate(evaluation);assert order in ORDERS
 return {slot:Decimal(str(evaluation['overall_scores'][label]['score'])) for label,slot in ORDERS[order].items()}

def aggregate(rounds):
 assert set(rounds)=={'ab','ba'}
 scores={order:mapped_scores(rounds[order],order) for order in ORDERS}
 means={slot:(scores['ab'][slot]+scores['ba'][slot])/2 for slot in ['a','b']}
 delta=means['a']-means['b']
 deltas={order:row['a']-row['b'] for order,row in scores.items()}
 sign=lambda v:1 if v>0 else -1 if v<0 else 0
 x,y=(sign(deltas[o]) for o in ['ab','ba'])
 consistency='both_tie' if x==y==0 else 'one_tie' if not x or not y else 'same_direction' if x==y else 'opposite_direction'
 return {'mean_scores':{k:float(v) for k,v in means.items()},'mean_scores_exact':{k:str(v) for k,v in means.items()},
  'mapped_order_scores':{o:{k:float(v) for k,v in ss.items()} for o,ss in scores.items()},
  'canonical_a_minus_b':float(delta),'canonical_a_minus_b_exact':str(delta),
  'order_deltas':{o:float(v) for o,v in deltas.items()},'winner_slot':'a' if delta>0 else 'b' if delta<0 else 'tie','consistency':consistency}
