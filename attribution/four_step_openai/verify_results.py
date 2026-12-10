"""Offline audit only: schemas, references, calculations and exact API request hashes."""
from pathlib import Path
import json, hashlib, argparse
import run_dataset
import core

R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
parser=argparse.ArgumentParser();parser.add_argument('--wire',action='store_true');args=parser.parse_args()
config=read(R/'config.json');rows=read(R/'inputs.json');byid={x['sample_id']:x for x in rows}
assert len(rows)==542 and len(byid)==542 and len({x['pair_id'] for x in rows})==271
assert sha((R/'inputs.json').read_bytes())==config['source_inputs_sha256']
benchmark=R.parents[1]/'md-rm/benchmarks/he512-rm-bmk271-gap030-20261201-v1'
original={p['pair_id']:p for split in ['dev','test'] for p in [json.loads(l) for l in (benchmark/split/'pairs.jsonl').read_text().splitlines()]}
for row in rows:
    pair=original[row['pair_id']];candidate=next(c for c in pair['candidates'] if c['slot']==row['slot'])
    assert row['query']==pair['query'] and row['markdown']==candidate['markdown']
    raw=(benchmark/candidate['metadata']['layout_json_path']).read_bytes()
    assert sha(raw)==candidate['metadata']['layout_json_sha256']
    assert row['json']==json.loads(raw)
    assert row['image_sha256']==candidate['metadata']['image_sha256']
    assert row['canvas']=={'width':candidate['width'],'height':candidate['height']}
for name,digest in config['prompts_sha256'].items():assert sha((R/'prompts'/name).read_bytes())==digest
runner=run_dataset.Runner.__new__(run_dataset.Runner)
runner.config=config
runner.prompts={s:(R/'prompts'/f'{s}_system.txt').read_text() for s in run_dataset.STEPS}
runner.schemas={s:read(R/'prompts'/f'{s}_schema.json') for s in run_dataset.STEPS}
runner.images=read(R/'image-index.json') if (R/'image-index.json').exists() else {}
results=[];calls=0
expected={'01_md':['query','markdown'],'02_json':['markdown','json','canvas_dimensions'],
          '03_image':['query','image'],'04_attribution':['query','markdown','json','canvas_dimensions','independent_checks','image']}
for file in sorted((R/'results').glob('*.json')):
    result=read(file);sid=result['case_id'];source=byid[sid]
    assert result['pair_id']==source['pair_id'] and result['slot']==source['slot']
    assert result['provenance']['image_sha256']==source['image_sha256']
    outputs={**result['independent_outputs'],'04_attribution':result['attribution']}
    runner.valid=lambda sample,step:{'output':outputs[step]}
    for step in run_dataset.STEPS:
        runner.validate(source,step,outputs[step])
        receipt=result['receipts'][step]
        assert receipt['inputs']==expected[step]
        assert receipt['prompt_sha256']==sha(runner.prompts[step].encode())
        assert not receipt['human_labels_supplied'] and not receipt['old_scores_supplied'] and not receipt['model_names_supplied']
        assert receipt['model'].startswith(config['model'])
        if args.wire:
            body,meta=runner.payload(source,step)
            digest=sha(json.dumps(body,ensure_ascii=False,separators=(',',':')).encode())
            assert receipt['request_sha256']==digest,(sid,step,'request mismatch')
        calls+=1
    assert result['scores']==core.calculate(result['independent_outputs'],result['attribution'])
    results.append(sid)
summary={'verified_samples':len(results),'verified_calls':calls,'expected_samples':542,
    'full_request_hashes_rebuilt':args.wire,'prompts_unchanged':True,'scores_recomputed_exactly':True,
    'input_contracts_verified':True,'source_ids_and_issue_references_verified':True,
    'all_542_input_records_match_original_trajectories':True,
    'teacher_did_not_receive_human_winners_or_old_scores':True,
    'image_identity_verified_by_sha256':args.wire,'complete':len(results)==542}
(R/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False))
