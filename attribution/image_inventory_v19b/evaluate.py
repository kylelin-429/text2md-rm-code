"""Offline evaluation only: join immutable human labels after teacher inference."""
import argparse, collections, datetime, hashlib, json, math
from pathlib import Path

R = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text())

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def winner(scores):
    d = scores['a'] - scores['b']
    return 'a' if d > 0 else 'b' if d < 0 else 'tie'

def metrics(rows, method):
    eligible = [r for r in rows if method in r]
    n = len(eligible)
    correct = sum(r[method]['winner'] == r['human_winner'] for r in eligible)
    ties = sum(r[method]['winner'] == 'tie' for r in eligible)
    return dict(n=n, correct=correct, wrong=n-correct-ties, ties=ties,
                strict_accuracy=correct/n if n else None,
                half_credit_accuracy=(correct+ties/2)/n if n else None,
                decisive_coverage=(n-ties)/n if n else None)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--allow-partial', action='store_true'); a = ap.parse_args()
    progress = read(R/'progress.json')
    if not a.allow_partial:
        assert progress['complete'] and progress['complete_pairs'] == 52
    inputs = read(R/'input-pairs.json'); pred = {p['pair_id']:p for p in read(R/'predictions.json')}
    labels = read(R/'eval-labels.private.json'); humans = {p['pair_id']:p for p in labels['pairs']}
    baseline = read(R.parent/'md-rm-blind-20261202/v18-complete-20261203/all271-summary.json')['fresh_blind_agreement']
    assert baseline['snapshot'] == labels['snapshot']
    old = {p['pair_id']:p for p in baseline['rows']}
    assert set(old) == set(humans) == {p['pair_id'] for p in inputs}
    rows=[]; statuses=collections.Counter(); changes=collections.Counter(); counts=collections.Counter()
    for p in inputs:
        pid=p['pair_id']; h=humans[pid]; b=old[pid]; z=pred[pid]
        row={**h, 'v18':{'scores':b['mean_scores'],'winner':b['v18_winner_slot']}}
        if 'image_scores' in z:
            row['image_only']={'scores':z['image_scores'],'winner':winner(z['image_scores'])}
        if z['complete']:
            scores={s:z['attribution'][s]['score'] for s in ['a','b']}
            row['md_attribution']={'scores':scores,'winner':winner(scores)}
            for method in ['image_only','md_attribution','v18']:
                row[method]['result']='tie' if row[method]['winner']=='tie' else 'correct' if row[method]['winner']==h['human_winner'] else 'wrong'
            transition=row['image_only']['result']+' -> '+row['md_attribution']['result'];changes[transition]+=1
            row['transition']=transition
            stage1=read(R/'runs'/pid/'image_pair/valid.json')['evaluation']
            for s in ['a','b']:
                attr=read(R/'runs'/pid/('md_'+s)/'valid.json')['evaluation']
                for group in ['strengths','issues']:
                    assert len(attr[group])==len(stage1[s.upper()][group])
                    for item,original in zip(attr[group],stage1[s.upper()][group]):
                        assert item['id']==original['id'] and item['original_points']==original['points']
                        statuses[(group,item['status'])]+=1
                        counts[group+'_original_magnitude']+=abs(item['original_points'])
                        counts[group+'_retained_magnitude']+=abs(item['md_points'])
        rows.append(row)
    complete=[r for r in rows if 'md_attribution' in r]
    methods=['image_only','md_attribution','v18']
    comparable={m:metrics(complete,m) for m in methods}
    summary={
        'computed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'complete':len(complete)==52, 'expected_pairs':52,'completed_pairs':len(complete),
        'label_snapshot':labels['snapshot'],'strict_accuracy_definition':'correct / all pairs; model ties count as incorrect',
        'evaluation_note':'52 previously inspected unanimous-human image-preference pairs; diagnostic subset, not a fresh held-out evaluation. Existing dev/test split retained for reference only.',
        'protocol_difference':'V19b uses one paired image inventory and two isolated single-MD attributions, without order swap. V18 uses its existing AB/BA-averaged results.',
        'metrics_same_completed_pairs':comparable,
        'by_split':{s:{m:metrics([r for r in complete if r['split']==s],m) for m in methods} for s in ['dev','test']},
        'image_to_attribution_transitions':dict(changes),
        'items':{g:{status:statuses[(g,status)] for status in ['full','partial','unsupported','uncertain']} for g in ['strengths','issues']},
        'point_magnitudes':dict(counts), 'usage':progress['usage'],
        'raw_model_responses':progress['usage'].get('responses'),
    }
    dump(R/'evaluation.json',summary);dump(R/'evaluation-pairs.json',rows)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
