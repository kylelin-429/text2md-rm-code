"""Score every validation/test row from the immutable source DB, with four workers."""
import argparse
import json
from pathlib import Path
import sqlite3

from score import Scorer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--db', required=True)
    p.add_argument('--split', choices=['val','test'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()
    if not 0 <= args.rank < args.world_size:
        raise ValueError('Invalid evaluation shard')
    scorer = Scorer(args.model, device=f'cuda:{args.rank}', attn_impl='flash_attn')
    batch = []
    count = 0
    with sqlite3.connect(f'file:{Path(args.db).resolve()}?mode=ro', uri=True) as db, open(args.output,'x') as dest:
        expected = db.execute('SELECT count(*) FROM rows WHERE split=?',(args.split,)).fetchone()[0]
        def flush():
            nonlocal count
            results = scorer.score(batch)
            if len(results) != len(batch):
                raise RuntimeError('Scorer dropped evaluation rows')
            for row, result in zip(batch, results):
                metadata = {k:row[k] for k in ('id','query_key','group_key','md_key','score','judge')}
                dest.write(json.dumps(metadata | result)+'\n')
            count += len(batch)
            dest.flush()
            batch.clear()
            if count % 512 == 0:
                print(json.dumps({'split':args.split,'rank':args.rank,'scored':count}),flush=True)
        for i,(payload,) in enumerate(db.execute('SELECT payload FROM rows WHERE split=? ORDER BY id',(args.split,))):
            if i % args.world_size != args.rank:
                continue
            batch.append(json.loads(payload))
            if len(batch) == args.batch_size:
                flush()
        if batch:
            flush()
        if count != len(range(args.rank,expected,args.world_size)):
            raise RuntimeError('Incomplete evaluation coverage')
    print(json.dumps({'split':args.split,'rank':args.rank,'complete':True,'rows':count}),flush=True)


if __name__=='__main__':main()
