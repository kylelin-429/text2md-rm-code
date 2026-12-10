"""Merge completed extraction shards and audit the immutable training snapshot."""
import argparse, collections, hashlib, json, pathlib, sqlite3, gzip
from prepare_data import query_key, split_for


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args()
    root=pathlib.Path(args.root);dest=root/'dataset';dest.mkdir(exist_ok=True)
    path=dest/'data.sqlite'
    if path.exists():raise RuntimeError('Refusing to overwrite existing dataset snapshot')
    shards=sorted([p for p in root.glob('data-shard-*') if p.is_dir() and p.name.rsplit('-',1)[-1].isdigit()],
                  key=lambda p:int(p.name.rsplit('-',1)[-1]))
    sources=[root/'data']+shards
    for source in sources:
        if not (source/'summary.json').exists():raise RuntimeError(f'Extraction not complete: {source}')
        if source.name.startswith('data-shard-'):
            status=json.loads((source/'summary.json').read_text())
            if not status.get('complete') or status.get('limit'):
                raise RuntimeError(f'Shard was stopped early: {source}')
    observed=set()
    for source in sources:
        with sqlite3.connect(f'file:{source / "data.sqlite"}?mode=ro',uri=True) as shard:
            observed.update(r[0] for r in shard.execute('SELECT uri FROM archives'))
    expected=set()
    for f in (root/'source-index').glob('*/records.jsonl.gz'):
        for line in gzip.open(f,'rt'):
            r=json.loads(line)
            if r.get('api_contract_uri') and any((im.get('judge') or {}).get('status')=='ok' for b in r.get('branches',[]) for im in b.get('images',[])):
                expected.add(r['api_contract_uri'])
    missing=expected-observed
    if missing:raise RuntimeError(f'{len(missing)} expected archives were not processed')
    db=sqlite3.connect(path);db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA cache_size=-524288');db.execute('PRAGMA temp_store=MEMORY')
    db.execute('CREATE TABLE rows (id TEXT PRIMARY KEY, query_key TEXT, split TEXT, group_key TEXT, score REAL, payload TEXT)')
    db.execute('CREATE TABLE archives (uri TEXT PRIMARY KEY,status TEXT,n INTEGER,error TEXT)')
    for source in sources:
        db.execute('ATTACH DATABASE ? AS shard',(str(source/'data.sqlite'),))
        db.execute('INSERT OR IGNORE INTO rows SELECT * FROM shard.rows')
        db.execute('''INSERT INTO archives SELECT * FROM shard.archives WHERE true
                      ON CONFLICT(uri) DO UPDATE SET status=excluded.status,n=excluded.n,error=excluded.error
                      WHERE archives.status='error' AND excluded.status!='error' ''')
        db.commit();db.execute('DETACH DATABASE shard')
    errors=list(db.execute("SELECT status,count(*) FROM archives WHERE status='error' GROUP BY status"))
    if errors:raise RuntimeError(f'Unresolved archive failures: {errors}. Retry extraction before freezing data.')
    db.execute('CREATE INDEX rows_split_group ON rows(split,group_key)');db.commit()
    overlap=list(db.execute('SELECT query_key FROM rows GROUP BY query_key HAVING COUNT(DISTINCT split)>1 LIMIT 1'))
    assert not overlap,'Query leakage'
    counters=collections.defaultdict(collections.Counter);manifest=hashlib.sha256();missing=0
    for rid,qkey,split,gkey,score,payload in db.execute('SELECT * FROM rows ORDER BY id'):
        r=json.loads(payload)
        assert query_key(r['query'])==qkey and split_for(qkey)==split
        assert score==r['score'] and 0<=score<=100
        missing+=not pathlib.Path(r['image']).is_file()
        counters['judge'][r['judge']]+=1;counters['score_decile'][str(min(9,int(score//10)))]+=1
        counters['run'][r['run']]+=1
        counters['language'][r.get('language','unknown')]+=1
        counters['category'][r.get('category','unknown')]+=1
        manifest.update((rid+'\n').encode())
    assert not missing,f'{missing} missing image files'
    summary={'sources':[str(s) for s in sources], 'manifest_sha256':manifest.hexdigest(),
             'expected_archives':len(expected),'processed_archives':len(observed),'missing_archives':0,
             'splits':list(db.execute('SELECT split,count(*),count(DISTINCT query_key),count(DISTINCT group_key) FROM rows GROUP BY split')),
             'archive_status':list(db.execute('SELECT status,count(*) FROM archives GROUP BY status')),
             **{k:dict(v) for k,v in counters.items()},'query_overlap':0,'missing_images':missing}
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close()
    (dest/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
