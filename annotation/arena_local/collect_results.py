#!/usr/bin/env python3
"""Read-only snapshot of named Arena sessions and portable result exports."""
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'arena-512-local'
NOW = datetime.now(timezone.utc)
OUT = ROOT / 'work' / 'arena-results-20261209' / NOW.strftime('%Y%m%dT%H%M%SZ')
OUT.mkdir(parents=True)
(OUT / 'raw-sessions').mkdir()
(OUT / 'reviewers').mkdir()
D = json.loads((SOURCE / 'cases.json').read_text())
CASES = {c['id']: c for c in D['cases']}
BENCH = ROOT / 'work/enzo-benchmark-v1-inspect-20261209'
PAIRS = {p['qid']: p for p in map(json.loads, (BENCH / 'pairs.jsonl').read_text().splitlines())}
assert set(CASES) == {k for k, p in PAIRS.items() if p['in_human_eval']}

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def csv_dump(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

summary, all_rows, manifest = [], [], []
for f in sorted((SOURCE / '.sessions').glob('*.json')):
    raw = f.read_bytes()  # Server uses atomic replacement: each file is a complete revision.
    saved = json.loads(raw)
    state = saved['state']
    assert state['task'] == D['task'] and state['fingerprint'] == D['fingerprint']
    name = state['reviewer']
    (OUT / 'raw-sessions' / f.name).write_bytes(raw)
    manifest.append({'source': str(f), 'revision': saved['revision'], 'sha256': hashlib.sha256(raw).hexdigest()})
    rows = []
    for c in D['cases']:
        if c['id'] not in state['votes']:
            continue
        v = state['votes'][c['id']]
        choice = v.get('choice')
        assert choice in (None, 'left', 'right', 'tie')
        winner = c[choice]['system'] if choice in ('left', 'right') else 'tie' if choice == 'tie' else None
        rows.append(dict(reviewer=name, case_id=c['id'], pair_id=c['pair_id'], index=c['index'],
                         choice=choice, winner_system=winner, left_system=c['left']['system'],
                         right_system=c['right']['system'], left_image_id=c['left']['image_id'],
                         right_image_id=c['right']['image_id'], note=v.get('note', ''),
                         flag=bool(v.get('flag', False)), updated_at=v.get('updated_at')))
    counts = Counter(r['choice'] for r in rows)
    rated = sum(counts.get(x, 0) for x in ('left', 'right', 'tie'))
    summary.append(dict(reviewer=name, rated=rated, total=len(CASES), left=counts['left'],
                        right=counts['right'], tie=counts['tie'], notes_only=counts[None],
                        missing_choice=len(CASES)-rated, revision=saved['revision'],
                        updated_at=saved['updated_at'],
                        missing_case_ids=[c['id'] for c in D['cases'] if not state['votes'].get(c['id'], {}).get('choice')]))
    if rows:
        payload = dict(schema_version=1, task=D['task'], dataset_fingerprint=D['fingerprint'],
                       source_url=D['source_url'], session_name=name, storage_revision=saved['revision'],
                       unsaved_changes=False, exported_at=NOW.isoformat(), reviewer=name,
                       case_count=len(CASES), evaluated_count=rated, ratings=rows)
        slug = re.sub(r'[^\w-]', '_', name)
        dump(OUT / 'reviewers' / (slug + '.json'), payload)
        csv_dump(OUT / 'reviewers' / (slug + '.csv'), rows)
    all_rows.extend(rows)

dump(OUT / 'cases.json', D)
dump(OUT / 'summary.json', dict(snapshot_time=NOW.isoformat(), snapshot_time_bjt=NOW.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),
                             task=D['task'], cases=len(CASES), valid_ratings=sum(x['rated'] for x in summary),
                             reviewers=summary, highway_saved_sessions=0))
dump(OUT / 'manifest.json', manifest)
csv_dump(OUT / 'all-ratings.csv', all_rows)
(OUT / 'all-ratings.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in all_rows))
(OUT / 'benchmark-metadata.jsonl').write_text(''.join(json.dumps(PAIRS[k], ensure_ascii=False)+'\n' for k in CASES))
lines = ['# Arena 512 标注结果快照', '', f'快照：{NOW.astimezone(ZoneInfo("Asia/Shanghai")).isoformat()}',
         '', '| 标注者 | 有效选择 | 左 | 右 | 平 | 仅备注未选 | 尚未选择 |', '|---|---:|---:|---:|---:|---:|---:|']
for s in summary:
    lines.append(f"| {s['reviewer']} | {s['rated']}/512 | {s['left']} | {s['right']} | {s['tie']} | {s['notes_only']} | {s['missing_choice']} |")
lines += ['', '- 有效选择包括 left/right/tie；仅备注、未选择的记录不计完成。',
          '- raw-sessions 保留原始存档；reviewers 中的 JSON 可直接导入对应标注页面，CSV 便于分析。',
          '- all-ratings 保留全部标注记录（含未选择的备注），winner_system 已根据该 case 的左右映射转换为 m0/m1/tie。',
          '- cases.json 保存 query、中文 query、图片 ID 与本地路径；benchmark-metadata.jsonl 关联 Enzo S3 包的 MD/JSON/图片路径、模型信息及人评快照。',
          '- 所有 512 个 case ID 均与 Enzo 包中人评子集匹配。S3 人评快照截止 2026-12-09 11:17Z，并非实时人评。',
          '- 标注者名称按原样保留；名称本身不能证明实际使用的模型。未覆盖、合并或修改现有会话。',
          '- 本次只收集已写入服务端的记录；尚未保存的浏览器草稿不在此快照内。Highway 服务端当前没有非测试存档。',
          '- 图片未重复打包；可通过 cases.json 的本地路径或 benchmark 元数据中的 S3 路径读取。', '']
(OUT / 'README.md').write_text('\n'.join(lines))
archive = OUT.with_suffix('.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob('*')):
        if f.is_file():
            z.write(f, f.relative_to(OUT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(json.dumps({'output': str(OUT), 'archive': str(archive), 'bytes': archive.stat().st_size,
                  'valid_ratings': sum(s['rated'] for s in summary), 'reviewers': summary}, ensure_ascii=False, indent=2))
