"""Compare saved Mcore eval scores to HF export on unambiguously matched inputs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from length_cache import length_only
from score import Scorer, inference_row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--parity-dir', required=True)
    p.add_argument('--val-data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--attn-impl', default='sdpa')
    args = p.parse_args()
    reference = [json.loads(line) for path in sorted(Path(args.parity_dir).glob('rank-*.jsonl'))
                 for line in path.read_text().splitlines()]
    if not reference:
        raise RuntimeError('No Mcore eval scores were captured')
    needed = {r['prefix_sha256'] for r in reference}
    scorer = Scorer(args.model, attn_impl=args.attn_impl)
    matches = defaultdict(dict)
    with open(args.val_data) as source, length_only(scorer.template):
        for line in source:
            row = json.loads(line)
            tokens = scorer.template.encode(inference_row(row))['input_ids']
            key = hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()
            if key in needed:
                # Token hashes alone cannot distinguish rerenders of the same MD.
                # Compare only hashes mapping to one image, and report exclusions.
                matches[key][json.dumps(row['images'], sort_keys=True)] = row
    missing = needed - set(matches)
    assert not missing, f'{len(missing)} Mcore input prefixes do not match the HF template'
    unique = {k: next(iter(v.values())) for k, v in matches.items() if len(v) == 1}
    assert len(unique) >= 8, 'Too few unambiguous image candidates for the export check'
    keys = sorted(unique)
    hf = {}
    for offset in range(0, len(keys), args.batch_size):
        batch = keys[offset:offset + args.batch_size]
        hf.update(zip(batch, scorer.score([unique[k] for k in batch])))
    comparisons = []
    for r in reference:
        key = r['prefix_sha256']
        if key not in hf:
            continue
        result = hf[key]
        comparisons.append({'prefix_sha256': key, 'mcore': r['prediction'], 'hf': result['prediction'],
            'score_error': abs(r['prediction'] - result['prediction']),
            'max_probability_error': float(np.abs(np.array(r['band_probabilities']) - result['band_probabilities']).max()),
            'band_mass_error': abs(r['band_mass'] - result['band_mass'])})
    report = {'model': args.model, 'attn_impl': args.attn_impl, 'batch_size': args.batch_size,
        'captured_rows': len(reference), 'compared_rows': len(comparisons),
        'unique_inputs_compared': len(unique), 'ambiguous_input_hashes': len(needed) - len(unique),
        'missing_prefixes': 0, 'max_score_error': max(x['score_error'] for x in comparisons),
        'mean_score_error': float(np.mean([x['score_error'] for x in comparisons])),
        'max_probability_error': max(x['max_probability_error'] for x in comparisons),
        'tolerances': {'max_score_error': .5, 'max_probability_error': .03},
        'comparisons': comparisons}
    report['passed'] = report['max_score_error'] <= .5 and report['max_probability_error'] <= .03
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'comparisons'}))
    assert report['passed'], 'Mcore/HF scoring discrepancy exceeds the preset tolerance'


if __name__ == '__main__':
    main()
