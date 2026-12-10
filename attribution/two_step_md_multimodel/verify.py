"""Audit actual request hashes, lineage, saved model outputs and evaluation labels."""
import collections, hashlib, json, math, pathlib, random, time
import run as experiment

R=pathlib.Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
cfg=read(R/'config.json'); sampling=read(R/'sampling.json')
rows=read(R/'inputs.json');meta=read(R/'metadata.json')
source=read(R.parent/'md-rm-hydrogen-2step-20261208/metadata.json')
source_rows={x['sample_id']:x for x in read(R.parent/'md-rm-hydrogen-2step-20261208/inputs.json')}
expected=random.Random(sampling['seed']).sample(sorted(x['pair_id'] for x in source),20)
assert expected==[x['pair_id'] for x in meta]
assert len(rows)==40 and len({r['sample_id'] for r in rows})==40
for x in rows:
    original=source_rows[x['sample_id']]
    for k in ['query','markdown','image_sha256','pair_id']:assert x[k]==original[k]
    baseline=R/'baseline'/(x['sample_id']+'.json')
    if baseline.exists():assert read(baseline)['provenance']['image_sha256']==x['image_sha256']
assert collections.Counter(x['split'] for x in meta)=={'dev':6,'test':14}
labels={x['pair_id']:x for x in read(R/'eval-labels.private.json')}
report={'at':time.time(),'sampling_reproduced':True,'source_inputs_match':True,'pairs':20,'trajectories':40,'models':{}}
for key in cfg['models']:
    runner=experiment.Experiment(key)
    checked=0; calls=0;actual=collections.Counter();warnings=collections.Counter()
    for x in rows:
        f=R/'results'/key/(x['sample_id']+'.json')
        saved=read(f) if f.exists() else None
        if saved:assert saved['pair_id']==x['pair_id'] and saved['slot']==x['slot']
        for step in experiment.core.STEPS:
            valid=runner.valid(x['sample_id'],step)
            if valid is None:continue
            payload=runner.payload(x,step)
            digest=sha(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode())
            assert digest==valid['request_sha256']
            a=runner.out/x['sample_id']/step/f"attempt-{valid['attempt']:02d}"
            intent=read(a/'intent.json')
            assert intent['request_sha256']==digest
            assert intent['prompt_sha256']==sha(runner.prompts[step].encode())
            assert not intent['human_labels_supplied'] and not intent['peer_scores_supplied'] and not intent['json_supplied']
            if step=='02_md':assert intent['upstream_request_sha256']==runner.valid(x['sample_id'],'01_image')['request_sha256']
            raw,usage,model=runner.parse(read(a/'response.json'))
            # Only invalid optional display geometry may differ from raw output.
            for warning in valid['warnings']:
                if 'raw_bbox' in warning:
                    issue=next(i for i in raw['issues'] if i['id']==warning['id'])
                    assert issue['bbox']==warning['raw_bbox'];issue['bbox']=None
            assert raw==valid['output']
            if saved:assert valid['output']==saved['image' if step=='01_image' else 'md']
            assert model==valid['actual_model'];actual[model]+=1
            warnings.update(w['reason'] for w in valid['warnings'])
            calls+=1
        if saved is None:continue
        v=[z for z in saved['image']['visual'].values() if z is not None]
        expected_g=(saved['image']['alignment']+sum(v)/len(v))/2
        assert math.isclose(expected_g,saved['scores']['global'],abs_tol=1e-10)
        checked+=1
    predictions=[]
    for p in meta:
        fs=[R/'runs'/key/p['candidates'][s]['sample_id']/'01_image/valid.json' for s in ['a','b']]
        if not all(f.exists() for f in fs):continue
        images=[read(f)['output'] for f in fs]
        a,b=[(im['alignment']+sum(z for z in im['visual'].values() if z is not None)/sum(z is not None for z in im['visual'].values()))/2 for im in images]
        winner='tie' if abs(a-b)<1e-8 else 'a' if a>b else 'b'
        predictions.append(winner==labels[p['pair_id']]['original_benchmark_winner'])
    report['models'][key]={'verified_trajectories':checked,'verified_calls':calls,'actual_models':dict(actual),'warnings':dict(warnings),'hpa_correct':sum(predictions),'hpa_n':len(predictions)}
report['complete']=all(m['verified_trajectories']==40 for m in report['models'].values())
experiment.save(R/'integrity.json',report)
print(json.dumps(report,ensure_ascii=False))
