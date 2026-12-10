"""Join native scores to source identities and report complete-split RM metrics."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from evaluation_metrics import metrics


def collect(db_path, score_dir, split, output, expected_rows=None):
    predictions={};repeated=0
    for path in sorted(Path(score_dir).glob('rank-*.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row['id'] in predictions:
                old=predictions[row['id']]
                if abs(old['prediction']-row['prediction'])>1e-5:
                    raise RuntimeError('Repeated padding candidate changed its prediction')
                repeated+=1
            else:predictions[row['id']]=row
    rows=[]
    with sqlite3.connect(f'file:{Path(db_path).resolve()}?mode=ro',uri=True) as db:
        source_count=db.execute('SELECT count(*) FROM rows WHERE split=?',(split,)).fetchone()[0]
        expected=source_count if expected_rows is None else expected_rows
        if len(predictions)!=expected:
            raise RuntimeError(f'Evaluation coverage: {len(predictions)} != {expected}')
        for payload, in db.execute('SELECT payload FROM rows WHERE split=? ORDER BY id',(split,)):
            raw=json.loads(payload)
            result=predictions.pop(raw['id'],None)
            if result is None:continue
            if abs(result['label_expectation']-raw['score'])>1e-4:
                raise RuntimeError('Candidate ID and target were misaligned')
            if not np.isfinite(result['prediction']) or not 0<=result['prediction']<=100:
                raise RuntimeError('Invalid predicted score')
            rows.append({k:raw[k] for k in ('id','query_key','group_key','md_key','judge','score')}|result)
    if predictions:raise RuntimeError('Unknown evaluation identities')
    report=metrics(rows)
    # Keep the v1 pair construction/tie rules, but omit obsolete Huber objectives.
    report={k:v for k,v in report.items() if not k.startswith('huber_')}
    report.update(split=split,backend='native Megatron',source_rows=source_count,
                  complete_split=expected==source_count,padding_repetitions=repeated,
                  soft_ce=float(np.mean([r['soft_ce'] for r in rows])),
                  band_mass=float(np.mean([r['band_mass'] for r in rows])),
                  hpa=report['pair_accuracy'],plcc=report['pearson'])
    report['score_strata']={}
    for low,high in [(0,30),(30,50),(50,70),(70,90),(90,101)]:
        subset=[r for r in rows if low<=r['score']<high]
        report['score_strata'][f'{low}-{high}']={'n':len(subset),
            'mae':float(np.mean([abs(r['prediction']-r['score']) for r in subset])) if subset else None}
    Path(output).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',required=True)
    p.add_argument('--scores',required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--expected-rows',type=int)
    args=p.parse_args()
    collect(args.db,args.scores,args.split,args.output,args.expected_rows)


if __name__=='__main__':main()
