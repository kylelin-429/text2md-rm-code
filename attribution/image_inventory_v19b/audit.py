"""Verify every successful paid request against the frozen inputs and schemas."""
import importlib.util,json,hashlib,datetime
from pathlib import Path
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v19runner',R/'runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
runner=m.Runner([R.parent/'rm-trajectory-audit52-20261203/images'],'/no-credential-needed');runner.verify()
ids=set();count=0;quotes=0;repairs=[]
for pair in runner.pairs:
 for kind,slot in [('image_pair',None),('md_attribution','a'),('md_attribution','b')]:
  directory=runner.directory(kind,pair,slot);valid=m.read(directory/'valid.json')
  payload,schema,meta,inventory=runner.payload(kind,pair,slot)
  digest=m.sha(m.wire(payload));assert valid['request_sha256']==digest
  response=m.read(directory/f'attempt-{valid["attempt"]:02d}'/'response.json')
  intent=m.read(directory/f'attempt-{valid["attempt"]:02d}'/'intent.json')
  assert intent['request_sha256']==digest and response['id']==valid['response_id'] and response['status']=='completed'
  assert response['id'] not in ids;ids.add(response['id'])
  raw_value=json.loads(''.join(c['text'] for o in response.get('output',[]) for c in o.get('content',[]) if c.get('type')=='output_text'))
  if valid.get('postprocessing'):
   repair=m.read(directory/valid['postprocessing']);assert kind=='image_pair' and repair['source_response_id']==response['id']
   for edit in repair['changes']:
    side,group,i,key=edit['path'];assert key=='query_quote' and edit['replacement']==''
    assert raw_value[side][group][i][key]==edit['original'] and edit['original'] not in pair['query']
    raw_value[side][group][i][key]=''
   repairs.append({'pair_id':pair['pair_id'],**repair})
  assert raw_value==valid['evaluation'],'Undocumented modification of teacher output'
  m.validate_value(valid['evaluation'],schema,kind,pair,slot,inventory)
  if kind!='image_pair':
   source=m.read(runner.directory('image_pair',pair)/'valid.json')
   assert valid['inventory_response_id']==source['response_id']
   assert valid['inventory_sha256']==m.sha(m.wire(source['evaluation'][slot.upper()]))
   quotes+=sum(len(x['md_evidence']) for g in ['strengths','issues'] for x in valid['evaluation'][g])
  count+=1
summary=runner.report();assert count==156 and summary['complete']
invalid=[{'path':str(p.relative_to(R)),**m.read(p)} for p in sorted((R/'runs').glob('*/*/attempt-*/invalid.json'))]
out=dict(verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pairs=52,verified_valid_calls=count,unique_response_ids=len(ids),exact_md_quotes_verified=quotes,original_png_sha_verified=104,frozen_prompt_and_input_hashes_valid=True,request_hash_reconstructed_for_every_valid_call=True,render_json_supplied=False,human_labels_supplied=False,manual_review_supplied=False,v18_supplied=False,stage1_md_supplied=False,single_candidate_isolation=True,inventory_dependencies_verified=True,attribution_sign_and_magnitude_valid=True,raw_output_matches_saved_evaluation_except_documented_query_citation_removals=True,citation_repairs=repairs,invalid_attempts=invalid,usage=summary['usage'])
m.save(R/'final-audit.json',out);print(json.dumps(out,ensure_ascii=False,indent=2))
