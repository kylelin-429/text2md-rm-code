"""Attach out-of-model row identities for complete native RM evaluation."""
import argparse
import json
from pathlib import Path
import sqlite3

from band_targets import with_identity
from prepare_data import swift_row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(f'file:{Path(args.db).resolve()}?mode=ro',uri=True) as db:
        for split,expected in [('val',18993),('test',90823)]:
            count=0
            with (dest/f'{split}.jsonl').open('x') as out:
                for payload, in db.execute('SELECT payload FROM rows WHERE split=? ORDER BY id',(split,)):
                    raw=json.loads(payload)
                    row=swift_row(raw)
                    row['channel']=with_identity(row['channel'],raw['id'])
                    out.write(json.dumps(row)+'\n');count+=1
            if count!=expected:raise RuntimeError(f'{split} coverage: {count} != {expected}')
            print(json.dumps({'split':split,'rows':count}),flush=True)


if __name__=='__main__':main()
