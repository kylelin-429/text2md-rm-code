"""Remove non-verbatim optional query citations, retaining the earliest judgments.

Only exhausted image-pair stages are eligible. No points, observations, reasons,
dimensions or MD evidence are changed. Keep raw responses and every repair.
"""
import concurrent.futures,copy,json,time
from pathlib import Path
import runner as m
ex=m.Runner(['/home/coder/benchmark-audits'],Path.home()/'.config/md-teacher-1202/api.env')
ex.credentials();recovered=[]
for pair in ex.pairs:
 d=ex.directory('image_pair',pair)
 if (d/'valid.json').exists() or not (d/'attempt-03/invalid.json').exists():continue
 body,schema,meta,inventory=ex.payload('image_pair',pair)
 for attempt in sorted(d.glob('attempt-*')):
  if not (attempt/'response.json').exists():continue
  raw=m.read(attempt/'response.json')
  if raw.get('status')!='completed':continue
  text=''.join(c['text'] for o in raw.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text')
  value=json.loads(text);m.validate_schema(value,schema);edits=[]
  for slot in ['A','B']:
   for group in ['strengths','issues']:
    for i,x in enumerate(value[slot][group]):
     if x['query_quote'] and x['query_quote'] not in pair['query']:
      edits.append({'path':[slot,group,i,'query_quote'],'original':x['query_quote'],'replacement':''});x['query_quote']=''
  if not edits:continue
  try:m.validate_value(value,schema,'image_pair',pair)
  except AssertionError:continue
  digest=m.sha(m.wire(body));assert m.read(attempt/'intent.json')['request_sha256']==digest
  repair={'policy':'Earliest completed response passing all checks after clearing only non-verbatim optional query_quote fields. No content or score edits. No human labels used.','source_attempt':attempt.name,'source_response_id':raw['id'],'changes':edits,'at':time.time()}
  m.save(d/'citation-repair.json',repair)
  m.save(d/'valid.json',{**meta,'evaluation':value,'response_id':raw['id'],'model':raw['model'],'usage':raw.get('usage',{}),'attempt':int(attempt.name.split('-')[1]),'request_sha256':digest,'at':time.time(),'postprocessing':'citation-repair.json'})
  recovered.append(pair);print(json.dumps({'event':'query_citation_recovered','pair_id':pair['pair_id'],'fields_cleared':len(edits)}),flush=True);break
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 jobs={pool.submit(ex.call,'md_attribution',p,s):(p['pair_id'],s) for p in recovered for s in ['a','b']}
 for f in concurrent.futures.as_completed(jobs):print(json.dumps({'event':f.result(),'pair_slot':jobs[f]}),flush=True)
print(json.dumps(ex.report()),flush=True)
