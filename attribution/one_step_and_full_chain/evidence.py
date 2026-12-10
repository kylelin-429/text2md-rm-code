"""Deterministic citation notation normalization; never edits teacher outputs."""
import copy, json, re
ANCHORS={'minor':3,'moderate':8,'major':12,'critical':20}

def pointer_value(obj,p):
 for k in p.lstrip('/').split('/'):
  k=k.replace('~1','/').replace('~0','~')
  obj=obj[int(k)] if isinstance(obj,list) else obj[k]
 return obj

def verify(ev,x):
 src,p,q=ev['source'],ev['pointer'].strip(),ev['quote']
 if src=='image':return q=='' and bool(ev['observation_zh']),[]
 if src=='query':return bool(q) and q in x['query'],['query']
 if src=='markdown':
  pieces=[s.strip() for s in p.split(',')]
  cited=[];lines=x['markdown'].splitlines()
  for part in pieces:
   m=re.fullmatch(r'L(\d+)(?:-L?(\d+))?',part)
   if not m:return False,[]
   a,b=int(m[1]),int(m[2] or m[1])
   if not 1<=a<=b<=len(lines):return False,[]
   cited.append('\n'.join(lines[a-1:b]))
  text='\n'.join(cited)
  if q and q in text:return True,pieces
  # Some outputs quote two explicitly cited excerpts separated by " / ".
  parts=q.split(' / ')
  return len(parts)>1 and all(s and s in text for s in parts),pieces
 if src=='json':
  paths=[];texts=[]
  for part in p.split(','):
   # Accept a display label before an otherwise exact JSON pointer.
   part=re.sub(r'^<[^>]+>\s*','',part.strip()).strip("'\"`")
   path='/'+part.lstrip('/')
   try:v=pointer_value(x['json'],path)
   except (KeyError,IndexError,TypeError,ValueError):return False,[]
   paths.append(path)
   texts.append(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False,separators=(',',':')))
  norm=lambda s:re.sub(r'\s+','',s)
  if q and any(q in t or norm(q) in norm(t) for t in texts):return True,paths
  parts=q.split(' / ')
  return len(parts)>1 and all(s and any(s in t or norm(s) in norm(t) for t in texts) for s in parts),paths
 return False,[]

def audited(result,x):
 out=copy.deepcopy(result);warnings=[];checks=[]
 for e in out['union']['output']['events']:
  for i,ev in enumerate(e['evidence']):
   valid,paths=verify(ev,x)
   checks.append({'event_id':e['id'],'evidence_index':i,'valid':valid,'resolved_locations':paths})
   if not valid:warnings.append({'id':e['id'],'reason':'unverified_evidence','source':ev['source'],'pointer':ev['pointer'],'blocks_charge':True})
  sources={ev['source'] for ev in e['evidence']};owner=e['owner']
  needed={'image'}|({'query'} if owner=='text2md' else {'markdown','json'} if owner=='planner' else {'json'} if owner=='renderer' else set())
  if not needed<=sources:warnings.append({'id':e['id'],'reason':'missing_required_source_evidence','blocks_charge':True})
 blocked={w['id'] for w in warnings}
 out['raw_validation_warnings']=out['union']['warnings']
 out['raw_scores']=out['scores']
 out['union']['warnings']=warnings
 charges=[]
 for e in out['union']['output']['events']:
  charge=e['validity']=='confirmed' and e['attribution_confidence']=='high' and e['owner'] in ['text2md','planner','renderer'] and e['id'] not in blocked
  charges.append({'event_id':e['id'],'owner':e['owner'],'points_anchor':ANCHORS[e['severity']],'charged_points':ANCHORS[e['severity']] if charge else 0,'charge_blocked_by_evidence':e['id'] in blocked})
 out['scores']={**out['scores'],'charges':charges,'stage':{s:max(0,100-sum(c['charged_points'] for c in charges if c['owner']==s)) for s in ['text2md','planner','renderer']}}
 out['evidence_audit']={'version':'notation-v1','checks':checks,'note':'Accepts whitespace, leading-slash omission, element labels and explicitly listed locations; every quote must still match cited input. This checks citation existence, not causal truth.'}
 return out
