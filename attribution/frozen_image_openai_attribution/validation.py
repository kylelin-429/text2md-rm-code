import collections,json,re
from jsonschema import Draft202012Validator
SCHEMAS={}

def pointer_get(obj,p):
 if p=='':return obj
 assert p.startswith('/')
 for part in p[1:].split('/'):
  key=part.replace('~1','/').replace('~0','~')
  obj=obj[int(key)] if isinstance(obj,list) else obj[key]
 return obj

def validate(x,step,out,upstream):
 Draft202012Validator(SCHEMAS[step]).validate(out);warnings=[]
 if step=='01_image':
  ids=[i['id'] for i in out['issues']]
  assert len(ids)==len(set(ids)) and all(re.fullmatch(r'I\d+',i) for i in ids)
  assert any(v is not None for v in out['visual'].values())
  for i in out['issues']:
   if i['bbox']:assert i['bbox'][0]<i['bbox'][2] and i['bbox'][1]<i['bbox'][3]
   if i['query_quote'] and i['query_quote'] not in x['query']:warnings.append({'id':i['id'],'reason':'query_quote_not_exact','blocks_charge':False})
  return warnings
 source={i['id'] for i in upstream['issues']};used=[];ids=[];roots=[]
 for event in out['events']:
  eid=event['id'];ids.append(eid);roots.append(event['root_cause_key'])
  assert event['source_issue_ids'] and set(event['source_issue_ids'])<=source
  used.extend(event['source_issue_ids'])
  owner=event['owner']
  if owner in ['text2md','planner','renderer']:assert event['owner_candidates']==[owner]
  if owner=='shared':assert len(set(event['owner_candidates']))>=2
  for ev in event['evidence']:
   valid=True;src=ev['source'];q=ev['quote'];p=ev['pointer']
   if src=='query':valid=bool(q) and q in x['query']
   elif src=='markdown':
    match=re.fullmatch(r'L(\d+)(?:-L?(\d+))?',p)
    if not match:valid=False
    else:
     a,b=int(match[1]),int(match[2] or match[1]);lines=x['markdown'].splitlines()
     valid=1<=a<=b<=len(lines) and bool(q) and q in '\n'.join(lines[a-1:b])
   elif src=='json':
    try:
     value=pointer_get(x['json'],p)
     texts=[value] if isinstance(value,str) else [json.dumps(value,ensure_ascii=False),json.dumps(value,ensure_ascii=False,separators=(',',':'))]
     valid=bool(q) and any(q in t or re.sub(r'\s+','',q) in re.sub(r'\s+','',t) for t in texts)
    except (KeyError,IndexError,ValueError,TypeError,AssertionError):valid=False
   else:valid=q=='' and bool(ev['observation_zh'])
   if not valid:warnings.append({'id':eid,'reason':'unverified_evidence','source':src,'pointer':p,'blocks_charge':True})
  sources={e['source'] for e in event['evidence']}
  needed={'image'}|({'query'} if owner=='text2md' else {'markdown','json'} if owner=='planner' else {'json'} if owner=='renderer' else set())
  if not needed<=sources:warnings.append({'id':eid,'reason':'missing_required_source_evidence','blocks_charge':True})
 for r in out['rejected_issues']:used.append(r['issue_id'])
 assert collections.Counter(used)==collections.Counter(source),'Every input I must have exactly one disposition'
 assert len(ids)==len(set(ids)) and all(re.fullmatch(r'U\d+',i) for i in ids)
 assert len(roots)==len(set(roots)),'Repeated root cause'
 return warnings
