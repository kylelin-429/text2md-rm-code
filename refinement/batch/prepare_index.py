"""Build a source-preserving full permutation, then read any prefix by offsets."""
import argparse, collections, hashlib, json, math, os, pathlib, re, shutil, time
import numpy as np
try:
    import orjson
    loads = orjson.loads
except ImportError:
    loads = json.loads

ROOT = pathlib.Path('/home/coder/qpe_gemini10m_terra_batch_20261128')
SCRATCH = pathlib.Path('/mnt/ephemeral/qpe_gemini10m_terra_batch_20261128')
DTYPE = np.dtype([('shard', '<u2'), ('offset', '<u8'), ('length', '<u4')])

def save(path, value):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def build():
    p = json.loads((ROOT / 'protocol.json').read_text())
    files = sorted(pathlib.Path(p['source_local']).glob('*.jsonl'))
    assert len(files) == p['source_expected_shards'], len(files)
    original_manifest = json.loads((pathlib.Path(p['source_local'])/'_README.json').read_text())
    assert sorted(x.name for x in files) == sorted(original_manifest['files'])
    assert original_manifest['rows'] == p['source_expected_rows']
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ready = ROOT / 'index-ready.json'
    if ready.exists():
        m = json.loads(ready.read_text())
        for row in m['shards']:
            s = pathlib.Path(row['path']).stat()
            assert s.st_size == row['bytes'] and s.st_mtime_ns == row['mtime_ns']
        for key in ['index', 'permutation']:
            assert digest(m[key]['path']) == m[key]['sha256']
        print(json.dumps({'event': 'existing_index_verified', 'rows': m['rows']}), flush=True)
        return
    total = p['source_expected_rows']
    out = np.memmap(SCRATCH / 'row-index.tmp', dtype=DTYPE, mode='w+', shape=(total,))
    cursor, shards, errors = 0, [], []
    counts = collections.Counter()
    start = time.time()
    for si, path in enumerate(files):
        st = path.stat()
        h, pos, count = hashlib.sha256(), 0, 0
        with path.open('rb', buffering=8 << 20) as f:
            for line in f:
                assert cursor < total, 'More rows than expected'
                h.update(line)
                out[cursor] = (si, pos, len(line))
                try:
                    r = loads(line)
                    for key in ['id', p['query_field'], p['markdown_field']]:
                        assert isinstance(r.get(key), str) and r[key].strip(), key
                    ratio = r.get(p['aspect_ratio_field'])
                    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
                        assert math.isfinite(ratio) and ratio > 0, 'invalid_numeric_aspect_ratio'
                    else:
                        assert isinstance(ratio, str) and ratio.strip(), 'missing_aspect_ratio'
                    counts['numeric_aspect_ratio_rows'] += isinstance(ratio, (int, float))
                    assert r.get('status') == 'success', 'non-success row'
                    counts['source_warning_rows'] += bool(r.get('warnings'))
                    counts['query_bytes'] += len(r[p['query_field']].encode())
                    counts['markdown_bytes'] += len(r[p['markdown_field']].encode())
                except Exception as e:
                    errors.append({'row': cursor, 'shard': path.name, 'offset': pos, 'error': str(e)[:200]})
                cursor += 1
                count += 1
                pos += len(line)
        after = path.stat()
        assert (st.st_size, st.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        shards.append({'path': str(path), 'bytes': pos, 'mtime_ns': st.st_mtime_ns,
                       'rows': count, 'sha256': h.hexdigest()})
        save(ROOT / 'index-progress.json', {'rows': cursor, 'total': total, 'shards': si + 1,
             'errors': len(errors), 'elapsed_seconds': time.time()-start, 'at': time.time()})
        if si % 10 == 0:
            print(json.dumps({'event': 'index_progress', 'rows': cursor, 'shards': si+1}), flush=True)
    out.flush()
    del out
    assert cursor == total, (cursor, total)
    save(ROOT / 'source-schema-errors.json', errors)
    assert not errors, 'Source validation failed; preserve full universe, inspect errors before admission'
    os.replace(SCRATCH / 'row-index.tmp', SCRATCH / 'row-index.bin')
    rng = np.random.Generator(np.random.PCG64(p['shuffle_seed']))
    order = rng.permutation(total).astype('<u4')
    assert np.unique(order).size == total and int(order.min()) == 0 and int(order.max()) == total - 1
    np.save(SCRATCH / 'permutation.npy', order, allow_pickle=False)
    manifest = {'rows': total, 'shards': shards, 'counts': dict(counts),
        'seed': p['shuffle_seed'], 'rng': 'numpy.PCG64', 'numpy_version': np.__version__,
        'index_dtype': DTYPE.descr, 'finished_at': time.time(), 'elapsed_seconds': time.time()-start}
    for key, name in [('index', 'row-index.bin'), ('permutation', 'permutation.npy')]:
        path = SCRATCH / name
        durable = ROOT/'index'/name
        durable.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,durable)
        manifest[key] = {'path': str(durable), 'bytes': durable.stat().st_size, 'sha256': digest(durable)}
    save(ready, manifest)
    print(json.dumps({'event': 'index_ready', 'rows': total, 'elapsed_seconds': time.time()-start}), flush=True)

def select(start, count, output):
    manifest = json.loads((ROOT / 'index-ready.json').read_text())
    index = np.memmap(manifest['index']['path'], dtype=DTYPE, mode='r', shape=(manifest['rows'],))
    order = np.load(manifest['permutation']['path'], mmap_mode='r', allow_pickle=False)
    assert 0 <= start < manifest['rows'] and start+count <= manifest['rows']
    handles = {}
    output = pathlib.Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + '.tmp')
    try:
        with tmp.open('w') as dest:
            for rank in range(start, start+count):
                global_row = int(order[rank]); ref = index[global_row]; si = int(ref['shard'])
                if si not in handles:
                    meta = manifest['shards'][si]; source = pathlib.Path(meta['path']); st = source.stat()
                    assert (st.st_size, st.st_mtime_ns) == (meta['bytes'], meta['mtime_ns'])
                    handles[si] = source.open('rb')
                f = handles[si]; f.seek(int(ref['offset'])); raw = f.read(int(ref['length']))
                row = loads(raw)
                value = {'shuffle_rank': rank, 'source_row': global_row, 'source_id': row['id'],
                         'source_shard': manifest['shards'][si]['path'], 'source_offset': int(ref['offset']),
                         'source_sha256': hashlib.sha256(raw).hexdigest(), 'source': row}
                dest.write(json.dumps(value, ensure_ascii=False)+'\n')
        tmp.replace(output)
    finally:
        for f in handles.values(): f.close()
    print(json.dumps({'event': 'selected', 'start': start, 'count': count, 'output': str(output)}), flush=True)

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('mode', choices=['build','select'])
    a.add_argument('--start', type=int, default=0); a.add_argument('--count', type=int, default=32)
    a.add_argument('--output'); args = a.parse_args()
    if args.mode == 'build': build()
    else: select(args.start, args.count, args.output)
