"""Select checkpoints by full v11 validation HPA, with exact identity coverage."""
import functools
import json
import os
from pathlib import Path
import sqlite3

import torch
import torch.distributed as dist
from swift.megatron.trainers.base import BaseMegatronTrainer

from evaluation_metrics import metrics

original_evaluate = BaseMegatronTrainer.evaluate
original_compute = BaseMegatronTrainer.compute_eval_metrics
expected = None


@functools.wraps(original_evaluate)
def evaluate(self, iterator):
    previous = os.environ.get('MDRM_SCORE_OUTPUT')
    output = Path(self.args.output_dir)/'v11-validation'/f'step-{self.state.iteration}'/'scores'
    if dist.get_rank() == 0:
        output.mkdir(parents=True, exist_ok=True)
        # Resume may revisit the same step. Never append old predictions.
        for path in output.glob('rank-*.jsonl'): path.unlink()
    dist.barrier()
    os.environ['MDRM_SCORE_OUTPUT'] = str(output)
    try:
        return original_evaluate(self, iterator)
    finally:
        if previous is None: os.environ.pop('MDRM_SCORE_OUTPUT', None)
        else: os.environ['MDRM_SCORE_OUTPUT'] = previous


@functools.wraps(original_compute)
def compute(self, values):
    global expected
    original_compute(self, values)
    dist.barrier()
    report = [None]
    if dist.get_rank() == 0:
        try:
            if expected is None:
                expected = {}
                with sqlite3.connect('file:' + os.environ['MDRM_SOURCE_DB'] + '?mode=ro', uri=True) as db:
                    for payload, in db.execute("SELECT payload FROM rows WHERE split='val'"):
                        row = json.loads(payload)
                        if row['judge'] == 'image_only_judge_v11':
                            expected[row['id']] = {k: row[k] for k in ('id', 'query_key', 'group_key', 'md_key', 'score', 'judge')}
            found = {}
            output = Path(os.environ['MDRM_SCORE_OUTPUT'])
            for path in sorted(output.glob('rank-*.jsonl')):
                for line in path.read_text().splitlines():
                    row = json.loads(line); ident = row['id']
                    if ident not in expected or abs(row['label_expectation'] - expected[ident]['score']) > 1e-4:
                        raise RuntimeError('Validation prediction/label identity mismatch')
                    if ident in found and abs(found[ident]['prediction'] - row['prediction']) > 1e-4:
                        raise RuntimeError('Repeated validation identity changed prediction')
                    found[ident] = row
            if set(found) != set(expected):
                raise RuntimeError(f'Incomplete v11 validation: {len(found)}/{len(expected)}')
            report[0] = metrics([expected[i] | found[i] for i in expected])
            report[0]['hpa'] = report[0]['pair_accuracy']; report[0]['plcc'] = report[0]['pearson']
            report[0]['complete_split'] = True
            (output.parent/'metrics.json').write_text(json.dumps(report[0], indent=2))
        except Exception as exc:
            report[0] = {'error': str(exc)}
    dist.broadcast_object_list(report, src=0)
    if 'error' in report[0]: raise RuntimeError(report[0]['error'])
    for key in ('hpa', 'plcc', 'mae', 'pair_accuracy_macro', 'pair_accuracy_gap5', 'pair_count'):
        values['v11_' + key] = torch.tensor(report[0][key], device=torch.cuda.current_device())


if os.environ.get('MDRM_VALIDATE_V11') == '1':
    BaseMegatronTrainer.evaluate = evaluate
    BaseMegatronTrainer.compute_eval_metrics = compute
