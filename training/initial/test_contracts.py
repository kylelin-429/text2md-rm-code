import json
import torch
from modeling import reward_loss
from prepare_data import query_key, split_for
from metrics import metrics


def test_query_split_ignores_unicode_width_and_whitespace():
    a=query_key('Ａ poster\n with  text');b=query_key('A poster with text')
    assert a==b and split_for(a)==split_for(b)


def test_pair_gradients_and_group_boundary():
    r=torch.tensor([80.,60.,20.],requires_grad=True);s=torch.tensor([90.,50.,20.])
    total,absolute,difference,n=reward_loss(r,s,['a','a','b'],['m1','m2','m3'])
    assert n==1
    assert torch.allclose(difference,torch.tensor(87.5))
    difference.backward()
    assert torch.equal(r.grad,torch.tensor([-5.,5.,0.]))


def test_identical_md_not_a_relative_pair():
    r=torch.tensor([90.,70.],requires_grad=True)
    _,_,difference,n=reward_loss(r,torch.tensor([80.,80.]),['q','q'],['same','same'])
    assert n==0 and difference.item()==0


def test_relative_loss_uses_difference_not_order_only():
    r=torch.tensor([90.,80.],requires_grad=True)
    _,_,difference,n=reward_loss(r,torch.tensor([90.,60.]),['q','q'],['a','b'])
    assert n==1 and difference.item()>0


def test_metrics_ties_and_perfect_prediction():
    rows=[dict(id=str(i),query_key='q',group_key='g',md_key=str(i),judge='v11',score=v,prediction=v) for i,v in enumerate([50.,90.,90.])]
    m=metrics(rows)
    assert m['mae']==0 and m['pair_count']==2 and m['true_tie_pairs']==1
    assert m['pair_accuracy']==1 and m['top1_accuracy']==1
    assert m['huber_total']==0


def test_constant_baseline_has_finite_correlations():
    rows=[dict(id=str(i),query_key='q',group_key='g',md_key=str(i),score=float(i%100),
               prediction=87.39109803549398) for i in range(4530)]
    # Singleton groups avoid manufacturing millions of irrelevant pairs.
    for row in rows:row['group_key']=row['id']
    m=metrics(rows)
    assert m['pearson']==m['spearman']==0


def test_group_sampler_covers_all_rows_without_duplicate_md_pairs(tmp_path):
    import sqlite3
    from train import Groups
    path=tmp_path/'data.sqlite';db=sqlite3.connect(path)
    db.execute('CREATE TABLE rows (id TEXT,group_key TEXT,split TEXT,payload TEXT)')
    for i,md in enumerate(['a','a','b','c','c','d','d','d']):
        db.execute('INSERT INTO rows VALUES (?,?,?,?)',(str(i),'group','train',json.dumps({'md_key':md,'id':str(i)})))
    db.commit();db.close()
    ds=Groups(str(path),'train',group_size=4)
    rows=[ds[i] for i in range(len(ds))]
    assert sorted(r['id'] for group in rows for r in group)==[str(i) for i in range(8)]
    assert all(len({r['md_key'] for r in group})==len(group) for group in rows)


def test_atomic_checkpoint_backup(tmp_path):
    from train import backup_checkpoint
    run=tmp_path/'run';ckpt=run/'checkpoint-1';ckpt.mkdir(parents=True)
    (ckpt/'training.pt').write_bytes(b'checkpoint fixture')
    (run/'best.json').write_text(json.dumps({'checkpoint':str(ckpt)}))
    backup=tmp_path/'backup'
    backup_checkpoint(str(ckpt),str(backup),run)
    assert (backup/'checkpoint-1/training.pt').read_bytes()==b'checkpoint fixture'
    assert json.loads((backup/'best.json').read_text())['checkpoint']==str(backup/'checkpoint-1')
    assert not (backup/'checkpoint-1.copying').exists()


def test_backup_best_pointer_waits_for_the_new_best_copy(tmp_path):
    from train import backup_checkpoint
    run=tmp_path/'run';backup=tmp_path/'backup';run.mkdir()
    for step in [1,2,3]:
        folder=run/f'checkpoint-{step}';folder.mkdir();(folder/'training.pt').write_bytes(b'fixture')
    (run/'best.json').write_text(json.dumps({'checkpoint':str(run/'checkpoint-1')}))
    backup_checkpoint(run/'checkpoint-1',backup,run)
    (run/'best.json').write_text(json.dumps({'checkpoint':str(run/'checkpoint-3')}))
    backup_checkpoint(run/'checkpoint-2',backup,run)
    assert json.loads((backup/'best.json').read_text())['checkpoint']==str(backup/'checkpoint-1')
    backup_checkpoint(run/'checkpoint-3',backup,run)
    assert json.loads((backup/'best.json').read_text())['checkpoint']==str(backup/'checkpoint-3')


def test_token_budget_batches_keep_long_groups_separate_and_cover_rows(tmp_path):
    import sqlite3
    from train import Groups
    path=tmp_path/'data.sqlite';db=sqlite3.connect(path)
    db.execute('CREATE TABLE rows (id TEXT,group_key TEXT,split TEXT,payload TEXT)')
    cache=tmp_path/'lengths.sqlite';lengths=sqlite3.connect(cache)
    lengths.execute('CREATE TABLE lengths (id TEXT,tokens INTEGER)')
    for i in range(16):
        group='long' if i<2 else f'short{i//2}'
        payload={'id':str(i),'md_key':str(i),'markdown':'x'*13000 if i<2 else 'short','query':'q'}
        db.execute('INSERT INTO rows VALUES (?,?,?,?)',(str(i),group,'train',json.dumps(payload)))
        lengths.execute('INSERT INTO lengths VALUES (?,?)',(str(i),12000 if i<2 else 2000))
    db.commit();db.close();lengths.commit();lengths.close()
    ds=Groups(str(path),'train',group_size=8,groups_per_batch=4,lengths=str(cache),token_budget=24000)
    assert sorted(int(r['id']) for i in range(len(ds)) for r in ds[i])==list(range(16))
    long=[ds[i] for i in range(len(ds)) if any(int(r['id'])<2 for r in ds[i])]
    assert len(long)==1 and {r['id'] for r in long[0]}=={'0','1'}


def test_frozen_prefix_does_not_retain_checkpoint_input_gradients():
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from modeling import prepare_trainable_parameters
    config=Qwen3_5Config(
        text_config={'vocab_size':32,'hidden_size':64,'intermediate_size':128,
                     'num_hidden_layers':4,'num_attention_heads':4,'num_key_value_heads':2,
                     'head_dim':16,'linear_num_key_heads':2,'linear_num_value_heads':4,
                     'linear_key_head_dim':16,'linear_value_head_dim':16},
        vision_config={'hidden_size':32,'intermediate_size':64,'depth':2,
                       'num_heads':4,'out_hidden_size':64})
    model=torch.nn.Module()
    model.backbone=Qwen3_5Model(config)
    model.score_head=torch.nn.Linear(64,101)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.backbone.requires_grad_(False)
    embedding=model.backbone.get_input_embeddings()
    tokens=torch.tensor([[1,2]])
    assert embedding(tokens).requires_grad  # The upstream hook is present despite frozen weights.
    prepare_trainable_parameters(model,2)
    assert not embedding(tokens).requires_grad
    assert not any(p.requires_grad for p in model.backbone.language_model.layers[0].parameters())
    assert all(p.requires_grad for p in model.backbone.language_model.layers[-1].parameters())
    model.score_head(embedding(tokens)).sum().backward()
    assert model.score_head.weight.grad is not None and embedding.weight.grad is None


def test_finalizer_discovers_extra_shards_and_prefers_successful_retry(tmp_path,monkeypatch):
    import gzip,sqlite3,sys
    from finalize_data import main
    expected=set()
    for index in range(-1,8):
        folder=tmp_path/('data' if index==-1 else f'data-shard-{index}');folder.mkdir()
        (folder/'summary.json').write_text(json.dumps({'complete':index!=-1,'limit':0}))
        db=sqlite3.connect(folder/'data.sqlite')
        db.execute('CREATE TABLE rows (id TEXT PRIMARY KEY,query_key TEXT,split TEXT,group_key TEXT,score REAL,payload TEXT)')
        db.execute('CREATE TABLE archives (uri TEXT PRIMARY KEY,status TEXT,n INTEGER,error TEXT)')
        uri=f's3://fixture/archive-{2 if index==6 else index}';expected.add(uri)
        failed=index==2
        db.execute('INSERT INTO archives VALUES (?,?,?,?)',(uri,'error' if failed else 'ok',0 if failed else 1,'retry fixture' if failed else ''))
        if not failed:
            query=f'request {index}';key=query_key(query);split=split_for(key)
            image=folder/'image.jpg';image.write_bytes(b'presence fixture')
            row={'id':str(index),'query':query,'query_key':key,'score':85.,'image':str(image),
                 'judge':'fixture','run':'run','group_key':key,'split':split}
            db.execute('INSERT INTO rows VALUES (?,?,?,?,?,?)',(str(index),key,split,key,85.,json.dumps(row)))
        db.commit();db.close()
    source=tmp_path/'source-index/run';source.mkdir(parents=True)
    with gzip.open(source/'records.jsonl.gz','wt') as f:
        for uri in expected:f.write(json.dumps({'api_contract_uri':uri,'branches':[{'images':[{'judge':{'status':'ok'}}]}]})+'\n')
    monkeypatch.setattr(sys,'argv',['finalize_data.py','--root',str(tmp_path)])
    main()
    report=json.loads((tmp_path/'dataset/summary.json').read_text())
    assert len(report['sources'])==9 and report['expected_archives']==8
    assert report['archive_status']==[['ok',8]] and report['missing_archives']==0
    assert sum(row[1] for row in report['splits'])==8
