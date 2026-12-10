"""Read-only verification on inference host; never loads credentials or calls APIs."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import core
import run_dataset

R = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())
sha = lambda b: hashlib.sha256(b).hexdigest()
args = argparse.Namespace(image_index=str(R / 'image-index.json'))
runner = run_dataset.Runner(args)
config = runner.config
assert sha((R / 'inputs.json').read_bytes()) == config['source_inputs_sha256']
for name, digest in config['prompts_sha256'].items():
    assert sha((R / 'prompts' / name).read_bytes()) == digest
for row in runner.rows:
    assert sha(Path(runner.images[row['image_sha256']]).read_bytes()) == row['image_sha256']
expected = {
    '01_md': ['query', 'markdown'],
    '02_json': ['markdown', 'json', 'canvas_dimensions'],
    '03_image': ['query', 'image'],
    '04_attribution': ['query', 'markdown', 'json', 'canvas_dimensions', 'independent_checks', 'image'],
}
calls = 0
reused = 0
results = sorted((R / 'results').glob('*.json'))
for file in results:
    result = read(file)
    sid = result['case_id']
    row = runner.by_id[sid]
    outputs = {**result['independent_outputs'], '04_attribution': result['attribution']}
    assert result['pair_id'] == row['pair_id'] and result['slot'] == row['slot']
    for step in run_dataset.STEPS:
        cached = runner.valid(sid, step)
        receipt = result['receipts'][step]
        assert cached['output'] == outputs[step]
        runner.validate(row, step, outputs[step])
        body, meta = runner.payload(row, step)
        digest = sha(json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode())
        assert digest == cached['request_sha256'] == receipt['request_sha256'], (sid, step)
        assert receipt['inputs'] == expected[step]
        for key in ['human_labels_supplied', 'old_scores_supplied', 'model_names_supplied']:
            assert receipt[key] is False
        assert receipt['prompt_sha256'] == meta['prompt_sha256']
        calls += 1
    assert result['scores'] == core.calculate(result['independent_outputs'], result['attribution'])
    if sid in config['reused_sample_ids']:
        old = read(R.parent / 'unified-rm-52pairs-20261207' / 'results' / file.name)
        for key in ['independent_outputs', 'attribution', 'scores', 'receipts']:
            assert result[key] == old[key], (sid, key)
        reused += 1
summary = {
    'verified_at': time.time(), 'verified_samples': len(results),
    'verified_calls': calls, 'expected_samples': 542,
    'full_request_hashes_rebuilt': True, 'original_images_sha256_verified': len(runner.rows),
    'prompts_unchanged': True, 'scores_recomputed_exactly': True,
    'input_contracts_verified': True, 'source_ids_and_issue_references_verified': True,
    'teacher_did_not_receive_human_winners_or_old_scores': True,
    'reused_outputs_scores_and_receipts_unchanged': reused,
    'image_identity_verified_by_sha256': True,
    'complete': len(results) == 542,
}
run_dataset.save(R / 'verification-wire.json', summary)
print(json.dumps(summary))
