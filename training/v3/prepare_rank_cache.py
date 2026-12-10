"""Re-use audited v2 token lengths, retaining every v11 training row exactly once."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sqlite3

from datasets import Dataset, load_from_disk

from band_targets import decode_soft, expectation, with_identity
from group_packing import make_plan
from prepare_data import swift_row
from ranking import rank_channel, rank_metadata

JUDGE = 'image_only_judge_v11'


def signature(row):
    images = [x['path'] if isinstance(x, dict) else x for x in row['images']]
    return hashlib.sha256(json.dumps([row['messages'], images, decode_soft(row['channel'])],
                         ensure_ascii=False, separators=(',', ':')).encode()).digest()


def rows_for_split(db_path, split, lookup_path, training):
    with open(lookup_path, 'rb') as f: lengths = pickle.load(f)
    with sqlite3.connect('file:' + db_path + '?mode=ro', uri=True) as db:
        for payload, in db.execute('SELECT payload FROM rows WHERE split=? ORDER BY id', (split,)):
            row = json.loads(payload)
            if row['judge'] != JUDGE: continue
            sample = swift_row(row)
            key = signature(sample)
            if key not in lengths:
                raise RuntimeError('Source cache did not contain exact v11 input/label: ' + row['id'])
            sample['lengths'] = lengths[key]
            sample['channel'] = rank_channel(sample['channel'], row) if training else with_identity(sample['channel'], row['id'])
            sample['images'] = [{'bytes': None, 'path': x} for x in sample['images']]
            sample['dataset'] = 'mdrm-v3-v11-' + split
            yield sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-root', required=True); p.add_argument('--out', required=True)
    args = p.parse_args(); src = Path(args.source_root); out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'READY.json').exists():
        raise FileExistsError('Prepared cache already exists; do not overwrite')
    work = src/'mnt/ephemeral/kylelin-md-rm-v2-20261124'
    db_path = str(src/'home/coder/md-rm/dataset/data.sqlite')
    report = {'judge': JUDGE, 'source': str(src), 'splits': {}}
    for split, cache in [('train', work/'cached-1mp-full/train'), ('val', work/'cached-1mp-eval/train')]:
        original = load_from_disk(str(cache))
        lookup_path = out/(split + '-length-lookup.pkl')
        if not lookup_path.exists():
            lookup = {}
            for index, row in enumerate(original):
                key = signature(row)
                if key in lookup and lookup[key] != row['lengths']:
                    raise RuntimeError('Identical source samples have different cached lengths')
                lookup[key] = row['lengths']
                if index and index % 200000 == 0: print(json.dumps({'indexing': split, 'rows': index}), flush=True)
            with lookup_path.open('wb') as f: pickle.dump(lookup, f, protocol=5)
            del lookup
        data = Dataset.from_generator(rows_for_split,
            gen_kwargs={'db_path': db_path, 'split': split, 'lookup_path': str(lookup_path), 'training': split == 'train'},
            features=original.features, cache_dir=str(out/'build-cache'))
        data.save_to_disk(str(out/split), max_shard_size='500MB')
        with sqlite3.connect('file:' + db_path + '?mode=ro', uri=True) as db:
            expected = db.execute("SELECT COUNT(*) FROM rows WHERE split=? AND json_extract(payload,'$.judge')=?", (split, JUDGE)).fetchone()[0]
        if len(data) != expected: raise RuntimeError('V11 coverage mismatch')
        report['splits'][split] = {'rows': len(data), 'exact_input_and_scalar_matches': len(data)}
        print(json.dumps(report['splits'][split] | {'split': split}), flush=True)
        if split == 'train':
            channels = list(data['channel']); metadata = [rank_metadata(c) for c in channels]
            if len({m['id'] for m in metadata}) != len(data): raise RuntimeError('Repeated v11 identities')
            lengths = [sum(x) for x in data['lengths']]
            plan = make_plan(metadata, lengths, [m['y'] for m in metadata])
            (out/'train-packs.json').write_text(json.dumps(plan, separators=(',', ':')))
            report['packing'] = plan['summary']
            # Real ranking stress: retain entire longest packed groups, not arbitrary individual rows.
            longest = sorted(range(len(plan['packed_idx'])), key=lambda i: plan['packed_length'][i], reverse=True)[:48]
            with_pairs = sorted((i for i, n in enumerate(plan['packed_pair_counts']) if n),
                                key=lambda i: plan['packed_length'][i], reverse=True)[:48]
            chosen = list(dict.fromkeys(longest + with_pairs))
            selection = [i for p in chosen for i in plan['packed_idx'][p]]
            pilot = data.select(selection); pilot.save_to_disk(str(out/'stress'), max_shard_size='500MB')
            pm = [rank_metadata(c) for c in pilot['channel']]
            stress_plan = make_plan(pm, [sum(x) for x in pilot['lengths']], [m['y'] for m in pm])
            (out/'stress-packs.json').write_text(json.dumps(stress_plan, separators=(',', ':')))
            report['stress'] = stress_plan['summary']
    with sqlite3.connect('file:' + db_path + '?mode=ro', uri=True) as db:
        overlap = db.execute("SELECT COUNT(*) FROM (SELECT query_key FROM rows GROUP BY query_key HAVING COUNT(DISTINCT split)>1)").fetchone()[0]
    if overlap: raise RuntimeError('Source query split leakage')
    report['query_split_overlap'] = overlap
    (out/'READY.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
