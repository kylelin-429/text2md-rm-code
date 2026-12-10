"""Resumable extraction of Gemini labels and judged images from RL sink archives."""
import argparse, concurrent.futures as cf, collections, gzip, hashlib, io, json
import math, os, pathlib, re, sqlite3, tarfile, time, unicodedata, threading, signal


def query_key(query):
    normalized = ' '.join(unicodedata.normalize('NFKC', query).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def split_for(key):
    n = int(hashlib.sha256(('mdrm-v1:' + key).encode()).hexdigest()[:16], 16) % 10000
    return 'test' if n < 500 else 'val' if n < 600 else 'train'


def blob_refs(obj):
    if isinstance(obj, dict):
        if '$blob' in obj and obj['$blob'].lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            yield obj['$blob']
        for value in obj.values():
            yield from blob_refs(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from blob_refs(value)


def extract(blob, record, image_root, max_pixels=1048576):
    from PIL import Image
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        def read(name):
            return json.load(tar.extractfile(name))
        traj, result = read('trajectory.json'), read('result.json')
        context = traj['context']; extra = result['result']['reward_extra_info']
        metadata=context.get('extra_info') or {}
        query = context.get('original_prompt'); md = context.get('policy_output')
        if not isinstance(query, str) or not query.strip() or not isinstance(md, str) or not md.strip():
            return [], 'missing_input'
        qkey = query_key(query); mdkey = hashlib.sha256(md.encode()).hexdigest()
        images = {}
        for member in tar.getmembers():
            if not (member.name.startswith('api/') and member.name.endswith('.json')):
                continue
            api = read(member.name)
            if api.get('provider') != 'gemini':
                continue
            refs = list(blob_refs(api.get('request', {})))
            ident = api.get('identity', {})
            if len(set(refs)) == 1:
                images[(ident.get('json_index'), ident.get('image_index'))] = refs[0]
        rows = []
        for j in extra.get('text2md_judge_results', []):
            ev = j.get('evaluation') or {}; score = ev.get('score')
            if j.get('status') != 'ok' or ev.get('assessment_status') != 'scorable':
                continue
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 100:
                continue
            ref = images.get((j.get('json_index'), j.get('image_index')))
            if not ref:
                continue
            judge = (j.get('judge') or {}).get('text2md_judge_selection_id') or extra.get('text2md_judge_selection_id', 'unknown')
            judge_hash = (j.get('judge') or {}).get('text2md_judge_manifest_sha256') or extra.get('text2md_judge_manifest_sha256', 'unknown')
            raw = tar.extractfile(ref).read(); image_hash = hashlib.sha256(raw).hexdigest()
            row_id = hashlib.sha256(f'{qkey}:{mdkey}:{image_hash}:{judge_hash}:{score}'.encode()).hexdigest()
            image_path = pathlib.Path(image_root) / image_hash[:3] / (image_hash + '.jpg')
            with Image.open(io.BytesIO(raw)) as im:
                width, height = im.size
                if not image_path.exists():
                    im = im.convert('RGB')
                    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
                    if scale < 1:
                        im = im.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    temp = image_path.with_name(row_id + '.tmp')
                    im.save(temp, format='JPEG', quality=95, subsampling=0)
                    os.replace(temp, image_path)
            source = record['api_contract_uri']
            match = re.search(r'/step_(\d+)/', source)
            step = match.group(1) if match else record.get('index_key', '')
            group = '|'.join([qkey, record['_run'], step, judge_hash])
            rows.append(dict(id=row_id, query=query, markdown=md, query_key=qkey, md_key=mdkey,
                             image=str(image_path), image_sha256=image_hash, width=width, height=height,
                             score=float(score), split=split_for(qkey), group_key=group,
                             run=record['_run'], step=step, judge=judge, judge_hash=judge_hash,
                             language=metadata.get('language') or metadata.get('detected_prompt_language') or 'unknown',
                             category=metadata.get('fine_label') or metadata.get('coarse_label') or 'unknown',
                             requested_aspect_ratio=extra.get('text2md_input_aspect_ratio',metadata.get('aspect_ratio')),
                             trajectory_id=traj.get('trajectory_id'), source=source,
                             json_index=j.get('json_index'), image_index=j.get('image_index'),
                             training_excluded=record.get('training_excluded', False)))
        return rows, 'ok' if rows else 'no_scorable_image'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--index', required=True); p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=64); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--profile', default='corp_core-cn-readwrite')
    p.add_argument('--shard-index', type=int, default=0);p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--skip-db',action='append',default=[]);args = p.parse_args()
    import boto3
    from botocore.config import Config
    root = pathlib.Path(args.out); root.mkdir(parents=True, exist_ok=True)
    (root/'summary.json').unlink(missing_ok=True)
    stopping=threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    db = sqlite3.connect(root/'data.sqlite'); db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS rows (id TEXT PRIMARY KEY, query_key TEXT, split TEXT, group_key TEXT, score REAL, payload TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS archives (uri TEXT PRIMARY KEY, status TEXT, n INTEGER, error TEXT)')
    done = {x[0] for x in db.execute("SELECT uri FROM archives WHERE status NOT IN ('error')")}
    for previous in args.skip_db:
        with sqlite3.connect(f'file:{previous}?mode=ro',uri=True) as prior:
            done.update(x[0] for x in prior.execute("SELECT uri FROM archives WHERE status!='error'"))
    s3 = boto3.Session(profile_name=args.profile).client('s3', config=Config(max_pool_connections=args.workers*2, connect_timeout=20, read_timeout=120, retries={'max_attempts':6}))
    def records():
        seen = set(); n = 0
        for f in sorted(pathlib.Path(args.index).glob('*/records.jsonl.gz')):
            for line in gzip.open(f, 'rt'):
                r = json.loads(line); uri = r.get('api_contract_uri')
                if not uri or uri in seen or uri in done:
                    continue
                if int(hashlib.sha256(uri.encode()).hexdigest()[:16],16)%args.shard_count!=args.shard_index:
                    continue
                seen.add(uri)
                if not any((im.get('judge') or {}).get('status') == 'ok' for b in r.get('branches', []) for im in b.get('images', [])):
                    continue
                r['_run'] = f.parent.name; yield r; n += 1
                if args.limit and n >= args.limit:
                    return
    def worker(r):
        uri=r['api_contract_uri']
        try:
            bucket, key = uri[5:].split('/', 1)
            response=s3.get_object(Bucket=bucket, Key=key)
            try: blob=response['Body'].read()
            finally: response['Body'].close()
            rows,status=extract(blob,r,root/'images')
            return uri,rows,status,'',len(blob)
        except Exception as e:
            return uri,[],'error',f'{type(e).__name__}: {e}'[:1500],0
    counts=collections.Counter(); start=time.time(); last=start; iterator=iter(records())
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={}
        def submit():
            if stopping.is_set():return False
            try:
                r=next(iterator); pending[pool.submit(worker,r)]=r; return True
            except StopIteration: return False
        for _ in range(args.workers*2):
            if not submit():break
        while pending:
            completed,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
            for future in completed:
                pending.pop(future)
                uri,rows,status,error,nbytes=future.result()
                for row in rows:
                    cur=db.execute('INSERT OR IGNORE INTO rows VALUES (?,?,?,?,?,?)',(row['id'],row['query_key'],row['split'],row['group_key'],row['score'],json.dumps(row,ensure_ascii=False)))
                    counts['inserted']+=cur.rowcount
                db.execute('INSERT OR REPLACE INTO archives VALUES (?,?,?,?)',(uri,status,len(rows),error))
                counts[status]+=1; counts['bytes']+=nbytes; counts['archives']+=1
                if status=='error' and counts['error']<=5:print(json.dumps({'error':error,'uri':uri}),flush=True)
                submit()
            if time.time()-last>10:
                db.commit(); last=time.time()
                report={**counts,'seconds':round(last-start),'archives_per_sec':counts['archives']/(last-start)}
                (root/'progress.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    db.commit()
    db.execute('CREATE INDEX IF NOT EXISTS rows_split_group ON rows(split,group_key)');db.commit()
    summary={'complete':not stopping.is_set(),'limit':args.limit,'counts':dict(counts),'splits':list(db.execute('SELECT split,COUNT(*),COUNT(DISTINCT query_key) FROM rows GROUP BY split')),'judges':list(db.execute("SELECT json_extract(payload,'$.judge'),COUNT(*) FROM rows GROUP BY 1")),'errors':list(db.execute("SELECT status,COUNT(*) FROM archives GROUP BY status"))}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
