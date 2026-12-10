"""Check whole-dataset counts, soft-label histograms and token lengths."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from datasets import load_from_disk
import numpy as np

from band_targets import encode_soft, two_hot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True)
    p.add_argument('--source-db', required=True)
    p.add_argument('--mini-val', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    train = load_from_disk(str(Path(args.cache) / 'train'))
    val = load_from_disk(str(Path(args.cache) / 'val'))
    expected = Counter()
    with sqlite3.connect(f'file:{Path(args.source_db).resolve()}?mode=ro', uri=True) as db:
        for score, count in db.execute("SELECT score, COUNT(*) FROM rows WHERE split='train' GROUP BY score"):
            expected[encode_soft(two_hot(score))] += count
    assert len(train) == sum(expected.values()) == 1644682
    assert Counter(train['channel']) == expected, 'Cached training labels differ from source scalars'
    with open(args.mini_val) as source:
        expected_val = Counter(json.loads(line)['channel'] for line in source)
    assert len(val) == sum(expected_val.values()) == 2236
    assert Counter(val['channel']) == expected_val
    report = {'train_rows': len(train), 'mini_val_rows': len(val), 'label_histograms_match': True,
              'missing_rows': 0, 'strict_pixel_cap': 1048576, 'splits': {}}
    for name, ds in [('train', train), ('mini_val', val)]:
        lengths = np.asarray(ds['lengths'])
        if lengths.ndim == 2 and lengths.shape[1] == 1:
            lengths = lengths[:, 0]
        assert lengths.ndim == 1 and int(lengths.min()) > 0 and int(lengths.max()) <= 25600
        report['splits'][name] = {'rows': len(ds), 'tokens': int(lengths.sum()),
            'min_tokens': int(lengths.min()), 'max_tokens': int(lengths.max()),
            'mean_tokens': float(lengths.mean()), 'p99_tokens': float(np.quantile(lengths, .99))}
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
