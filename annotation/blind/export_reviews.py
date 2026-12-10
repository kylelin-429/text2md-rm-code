"""Operator-only export for later noise audit. Never serve this output publicly."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import json,sqlite3

ROOT=Path('/home/coder/image2md/blind/md-rm-blind-1202')
data=json.loads((ROOT/'private-data.json').read_text())
db=sqlite3.connect(ROOT/'votes.sqlite3');db.row_factory=sqlite3.Row
rows=db.execute('''SELECT a.*,r.public_id,r.nickname FROM answers a
 JOIN raters r USING(token_hash) WHERE r.is_test=0''').fetchall()
export=[]
for c in data['cases']:
 votes=[dict(reviewer=r['public_id'],nickname=r['nickname'],choice=r['choice'],winner_slot=r['winner_slot'],confidence=r['confidence'],familiar=bool(r['familiar']),note=r['note'],revision=r['revision'],updated=r['updated']) for r in rows if r['case_id']==c['id']]
 counts=Counter(v['winner_slot'] if v['choice'] in ['left','right'] else v['choice'] for v in votes)
 valid=sum(counts[x] for x in ['a','b','tie'])
 consensus=next((x for x in ['a','b','tie'] if valid>=3 and counts[x]>valid/2),None)
 export.append(dict(case_id=c['id'],source_pair_id=c['source_pair_id'],split=c['split'],old_label=c['old_label'],new_votes=votes,counts=dict(counts),valid_votes=valid,
   new_majority_min3=consensus,agrees_with_old=(consensus==c['old_label']['winner_slot']) if consensus in ['a','b'] else None))
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out=ROOT/'exports'/stamp;out.mkdir(parents=True)
with sqlite3.connect(out/'votes-snapshot.sqlite3') as backup:db.backup(backup)
db.close()
report=dict(exported_at=stamp,qa_excluded=True,rule='At least 3 distinct browser-reviewer identities and a strict majority; otherwise undecided. Nicknames do not verify unique people. No automatic replacement of original labels.',cases=export)
(out/'reviews-private.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(export=str(out),cases_with_votes=sum(bool(x['new_votes']) for x in export),formal_latest_votes=len(rows),cases_with_majority=sum(x['new_majority_min3'] is not None for x in export))))
