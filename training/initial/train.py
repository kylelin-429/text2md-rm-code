import argparse, collections, contextlib, datetime, hashlib, json, math, os, pathlib, random, sqlite3, time
import concurrent.futures, shutil
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from modeling import RewardModel, make_processor, encode, reward_loss,prepare_trainable_parameters
from metrics import metrics


class Groups(Dataset):
    def __init__(self, db, split, group_size=2, seed=42, max_groups=0, rank=0, world=1,
                 groups_per_batch=1,lengths=None,token_budget=0):
        self.db=db;self.conn=None
        conn=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
        grouped=collections.defaultdict(list);costs={}
        if lengths:
            with sqlite3.connect(f'file:{lengths}?mode=ro',uri=True) as cache:costs=dict(cache.execute('SELECT id,tokens FROM lengths'))
        for rid,gkey,md,nchars in conn.execute("SELECT id,group_key,json_extract(payload,'$.md_key'),length(json_extract(payload,'$.markdown'))+length(json_extract(payload,'$.query')) FROM rows WHERE split=? ORDER BY group_key,id",(split,)):
            grouped[gkey].append((rid,md,nchars or 0))
            if lengths and rid not in costs:raise ValueError(f'Missing token length for {rid}')
        conn.close();rng=random.Random(seed)
        keys=sorted(grouped);rng.shuffle(keys)
        if max_groups:keys=keys[:max_groups]
        chunks=[]
        for key in keys:
            buckets=collections.defaultdict(list)
            chunk_size=min(group_size,2) if max(x[2] for x in grouped[key])>12000 else group_size
            for rid,md,_ in grouped[key]:buckets[md].append(rid)
            for ids in buckets.values():rng.shuffle(ids)
            while buckets:
                choices=list(buckets);rng.shuffle(choices);chosen=choices[:chunk_size]
                chunks.append([buckets[md].pop() for md in chosen])
                for md in chosen:
                    if not buckets[md]:del buckets[md]
        rng.shuffle(chunks)
        if lengths:
            width=max(128,world*groups_per_batch*32)
            chunks=[chunk for start in range(0,len(chunks),width)
                    for chunk in sorted(chunks[start:start+width],key=lambda c:max(costs[r] for r in c),reverse=True)]
        packed=[];pending=[];pending_groups=0;longest=0
        for chunk in chunks:
            cost=max(costs[r] for r in chunk) if lengths else 0
            exceeds=token_budget and (len(pending)+len(chunk))*max(longest,cost)>token_budget
            if pending and (pending_groups>=groups_per_batch or exceeds):
                packed.append(pending);pending=[];pending_groups=0;longest=0
            pending.extend(chunk);pending_groups+=1;longest=max(longest,cost)
        if pending:packed.append(pending)
        chunks=packed
        self.real_chunks=len(chunks)
        if split=='train' and chunks:
            chunks += [chunks[i%len(chunks)] for i in range((-len(chunks))%world)]
        if lengths:
            # Shuffle whole distributed rounds: retain similar work across ranks without
            # making the beginning of the epoch a curriculum of the longest inputs.
            rounds=[chunks[i:i+world] for i in range(0,len(chunks),world)]
            rng.shuffle(rounds);chunks=[chunk for group in rounds for chunk in group]
        self.chunks=chunks[rank::world]

    def __len__(self):return len(self.chunks)

    def __getitem__(self,index):
        if self.conn is None:self.conn=sqlite3.connect(f'file:{self.db}?mode=ro',uri=True)
        return [json.loads(self.conn.execute('SELECT payload FROM rows WHERE id=?',(rid,)).fetchone()[0]) for rid in self.chunks[index]]


class Collate:
    def __init__(self,model,max_pixels):self.model=model;self.max_pixels=max_pixels;self.processor=None
    def __call__(self,groups):
        if self.processor is None:self.processor=make_processor(self.model,self.max_pixels)
        rows=[r for g in groups for r in g]
        return encode(self.processor,rows),rows


def loader(args,split,rank,world,seed=42,max_groups=0):
    ds=Groups(args.db,split,args.group_size,seed,max_groups,rank,world,
              groups_per_batch=args.groups_per_batch,lengths=getattr(args,'lengths',None),token_budget=getattr(args,'token_budget',0))
    return DataLoader(ds,batch_size=1,shuffle=False,num_workers=args.workers,
                      collate_fn=Collate(args.model,args.max_pixels),pin_memory=True,
                      persistent_workers=args.workers>0,
                      multiprocessing_context='spawn' if args.workers else None),ds


def evaluate(model,args,split,rank,world,outdir,step,max_groups=0):
    model.eval();results=[]
    dl,_=loader(args,split,rank,world,max_groups=max_groups)
    with torch.no_grad():
        for inputs,rows in dl:
            inputs={k:v.cuda(non_blocking=True) for k,v in inputs.items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):pred,_=model(**inputs)
            for row,value in zip(rows,pred.tolist()):
                results.append({k:row[k] for k in ['id','query_key','group_key','md_key','judge','score']}|{'prediction':value})
    if world>1:
        all_results=[None]*world if rank==0 else None
        dist.gather_object(results,all_results,dst=0)
        if rank==0:results=[row for part in all_results for row in part]
    report=None
    if rank==0:
        report=metrics(results)
        report['by_judge']={judge:metrics([r for r in results if r['judge']==judge]) for judge in sorted({r['judge'] for r in results})}
        (outdir/f'{split}-step{step}-metrics.json').write_text(json.dumps(report,indent=2))
        with open(outdir/f'{split}-step{step}-predictions.jsonl','w') as f:
            for row in results:f.write(json.dumps(row)+'\n')
    model.train();return report


def save(model,optimizer,scheduler,args,outdir,step,epoch,next_batch):
    target=outdir/f'checkpoint-{step}';target.mkdir(exist_ok=True)
    tmp=target/'training.pt.tmp'
    sharded=args.zero_optimizer and dist.is_initialized() and dist.get_world_size()>1
    torch.save({'model':model.state_dict(),'optimizer':None if sharded else optimizer.state_dict(),
                'optimizer_world_size':dist.get_world_size() if sharded else 1,
                'optimizer_param_groups':[{k:v for k,v in g.items() if k!='params'} for g in optimizer.param_groups],
                'scheduler':scheduler.state_dict(),
                'step':step,'epoch':epoch,'next_batch':next_batch,'args':vars(args),'torch_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state()},tmp)
    tmp.replace(target/'training.pt')
    (target/'config.json').write_text(json.dumps(vars(args),indent=2))
    return str(target)


def save_optimizer_shard(optimizer,outdir,step,rank):
    target=outdir/f'checkpoint-{step}';target.mkdir(exist_ok=True)
    tmp=target/f'optimizer-rank{rank}.pt.tmp'
    torch.save(optimizer.optim.state_dict(),tmp)
    tmp.replace(target/f'optimizer-rank{rank}.pt')
    dist.barrier()


def setup_wandb(args):
    import wandb
    import netrc
    try:
        from urllib.parse import urlparse
        auth=netrc.netrc().authenticators(urlparse(wandb.Settings().base_url).hostname)
        if auth:os.environ.setdefault('WANDB_API_KEY',auth[2])
    except FileNotFoundError:pass
    if args.wandb=='online' and not os.environ.get('WANDB_API_KEY'):
        import boto3
        session=boto3.Session(profile_name=args.wandb_profile)
        obj=session.client('secretsmanager',region_name='us-east-1').get_secret_value(SecretId='/core-cn/model_trainer/team-wandb-password')
        secret=json.loads(obj['SecretString']);os.environ['WANDB_API_KEY']=secret['WANDB_API_KEY']
    return wandb.init(project=args.project,entity=args.entity,name=args.name,config=vars(args),dir=args.out,
                      id=args.run_id,resume='allow',mode=args.wandb)


def backup_checkpoint(source,backup_dir,run_dir):
    source=pathlib.Path(source);backup=pathlib.Path(backup_dir);backup.mkdir(parents=True,exist_ok=True)
    pending=backup/(source.name+'.copying');target=backup/source.name
    if pending.exists():shutil.rmtree(pending)
    shutil.copytree(source,pending)
    if target.exists():shutil.rmtree(target)
    pending.rename(target)
    for name in ['run-config.json','wandb.json','best.json']:
        src=run_dir/name
        if src.exists():
            obj=json.loads(src.read_text())
            if name=='best.json':
                persistent_best=backup/pathlib.Path(obj['checkpoint']).name
                # Training can advance the best pointer while an older copy runs.
                # Keep the last usable pointer until its replacement is durable.
                if not persistent_best.is_dir():continue
                obj['checkpoint']=str(persistent_best)
            tmp=backup/(name+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(backup/name)
    for src in run_dir.glob('*-metrics.json'):shutil.copy2(src,backup/src.name)
    best_path=backup/'best.json'
    keep={pathlib.Path(json.loads(best_path.read_text())['checkpoint']).name} if best_path.exists() else set()
    available=sorted([p for p in backup.glob('checkpoint-*') if p.name.split('-')[-1].isdigit()],key=lambda p:int(p.name.split('-')[-1]))
    keep.update(p.name for p in available[-2:])
    for old in available:
        if old.name not in keep:shutil.rmtree(old)
    return str(target)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',required=True);p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--group-size',type=int,default=2)
    p.add_argument('--groups-per-batch',type=int,default=1);p.add_argument('--accum',type=int,default=8)
    p.add_argument('--lengths');p.add_argument('--token-budget',type=int,default=0)
    p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--head-lr',type=float,default=1e-4)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--max-pixels',type=int,default=1048576)
    p.add_argument('--max-steps',type=int,default=0);p.add_argument('--max-groups',type=int,default=0)
    p.add_argument('--eval-every',type=int,default=0);p.add_argument('--val-groups',type=int,default=256)
    p.add_argument('--wandb',choices=['online','offline','disabled'],default='online')
    p.add_argument('--wandb-profile',default='prod');p.add_argument('--entity',default='canva-core-cn')
    p.add_argument('--project',default='text2md-gemini-reward');p.add_argument('--name',default='qwen35-4b-image-huber-v1')
    p.add_argument('--run-id',default=None);p.add_argument('--resume',default=None)
    p.add_argument('--backup-dir',default=None)
    p.add_argument('--zero-optimizer',action='store_true')
    p.add_argument('--attn-implementation',default='sdpa');p.add_argument('--fast-causal',action='store_true')
    p.add_argument('--checkpoint-layers',type=int,default=32)
    p.add_argument('--bf16-residual',action='store_true')
    p.add_argument('--train-last-layers',type=int,default=0)
    p.add_argument('--eval-only',choices=['val','test']);args=p.parse_args()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local);torch.set_num_threads(4)
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    outdir=pathlib.Path(args.out);outdir.mkdir(parents=True,exist_ok=True)
    # FP32 master parameters/moments prevent tiny full-finetuning updates being rounded away;
    # matrix multiplications still use bf16 autocast on H200.
    model=RewardModel(args.model,attn_implementation=args.attn_implementation,fast_causal=args.fast_causal,
                      bf16_residual=args.bf16_residual)
    model=prepare_trainable_parameters(model,args.train_last_layers).cuda()
    for i,layer in enumerate(model.backbone.language_model.layers):layer.gradient_checkpointing=i<args.checkpoint_layers
    if args.train_last_layers:
        for layer in model.backbone.language_model.layers[:-args.train_last_layers]:layer.gradient_checkpointing=False
    step=0;resume_epoch=0;resume_batch=0
    if args.resume:
        state=torch.load(pathlib.Path(args.resume)/'training.pt',map_location='cpu',weights_only=False,mmap=True)
        model.load_state_dict(state['model']);step=state['step']
        resume_epoch=state['epoch'];resume_batch=state.get('next_batch',0)
    if args.eval_only:
        report=evaluate(model,args,args.eval_only,rank,world,outdir,step,args.val_groups if args.eval_only=='val' else 0)
        if rank==0:print(json.dumps(report),flush=True)
        if world>1:dist.destroy_process_group()
        return
    parameter_groups=[{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':args.lr},
                      {'params':list(model.score_head.parameters()),'lr':args.head_lr}]
    if args.zero_optimizer and world>1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        optimizer=ZeroRedundancyOptimizer(parameter_groups,optimizer_class=torch.optim.AdamW,lr=args.lr,weight_decay=.01,foreach=True)
    else:optimizer=torch.optim.AdamW(parameter_groups,weight_decay=.01,foreach=True)
    dl,ds=loader(args,'train',rank,world,max_groups=args.max_groups)
    total=math.ceil(len(dl)/args.accum)*args.epochs
    if args.max_steps:total=min(total,args.max_steps)
    warm=max(1,int(total*.02))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1,(s+1)/warm)*(.1+.9*.5*(1+math.cos(math.pi*max(0,s-warm)/max(1,total-warm)))))
    if args.resume:
        if state['optimizer'] is None:
            assert args.zero_optimizer and world==state['optimizer_world_size'],'Sharded resume requires original world size'
            local_state=torch.load(pathlib.Path(args.resume)/f'optimizer-rank{rank}.pt',map_location='cpu',weights_only=False,mmap=True)
            optimizer.optim.load_state_dict(local_state);del local_state
            for group,saved in zip(optimizer.param_groups,state['optimizer_param_groups']):group.update(saved)
        else:optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);del state
    wrapped=DDP(model,device_ids=[local],find_unused_parameters=False,broadcast_buffers=False,
                gradient_as_bucket_view=True,bucket_cap_mb=256) if world>1 else model
    run=setup_wandb(args) if rank==0 and args.wandb!='disabled' else None
    if rank==0:
        if run:(outdir/'wandb.json').write_text(json.dumps({'url':run.url,'id':run.id}));print('WANDB_URL',run.url,flush=True)
        source_root=pathlib.Path(__file__).parent
        provenance={'code_sha256':{name:hashlib.sha256((source_root/name).read_bytes()).hexdigest()
                                   for name in ['train.py','modeling.py','metrics.py']}}
        manifest=pathlib.Path(args.db).parent/'summary.json'
        if manifest.exists():provenance['data_manifest_sha256']=json.loads(manifest.read_text()).get('manifest_sha256')
        (outdir/'run-config.json').write_text(json.dumps(vars(args)|{'world_size':world,'total_steps':total,'local_batches':len(dl)}|provenance,indent=2))
        if run:run.config.update(provenance,allow_val_change=True)
    every=args.eval_every or max(1,total//20);optimizer.zero_grad(set_to_none=True);start=time.time();best=float('inf')
    pending=[];seen=0;previous_log=time.time();backup_future=None
    backup_pool=concurrent.futures.ThreadPoolExecutor(max_workers=1) if rank==0 and args.backup_dir else None
    if args.resume and (outdir/'best.json').exists():best=json.loads((outdir/'best.json').read_text())['selection_objective']
    for epoch in range(args.epochs):
        if epoch<resume_epoch:continue
        if epoch>0:dl,ds=loader(args,'train',rank,world,seed=42+epoch,max_groups=args.max_groups)
        model.train()
        for batch_idx,(inputs,rows) in enumerate(dl):
            if epoch==resume_epoch and batch_idx<resume_batch:continue
            if step>=total:break
            inputs={k:v.cuda(non_blocking=True) for k,v in inputs.items()}
            targets=torch.tensor([r['score'] for r in rows],device='cuda',dtype=torch.float32)
            update=(batch_idx+1)%args.accum==0 or batch_idx+1==len(dl)
            window=min(args.accum,len(dl)-(batch_idx//args.accum)*args.accum)
            sync=contextlib.nullcontext() if update or world==1 else wrapped.no_sync()
            with sync:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred,_=wrapped(**inputs)
                    loss,absolute,difference,pairs=reward_loss(pred,targets,[r['group_key'] for r in rows],[r['md_key'] for r in rows])
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                (loss/window).backward()
            seen+=len(rows);pending.append(torch.stack([loss.detach(),absolute.detach(),difference.detach(),(pred-targets).abs().mean().detach(),torch.tensor(float(pairs),device='cuda')]))
            if not update:continue
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);step+=1
            values=torch.stack(pending).mean(0);pending=[]
            if world>1:dist.all_reduce(values);values/=world
            if rank==0:
                log=dict(zip(['train/loss','train/absolute_huber','train/difference_huber','train/mae','train/pairs_per_microbatch'],values.tolist()))
                log.update({'step':step,'train/grad_norm':float(grad),'train/lr':scheduler.get_last_lr()[0],
                            'train/samples_per_second':seen*world/(time.time()-start),
                            'train/step_seconds':time.time()-previous_log,
                            'train/max_memory_gb':torch.cuda.max_memory_allocated()/1e9,
                            'train/epoch':epoch+(batch_idx+1)/len(dl)})
                previous_log=time.time()
                print(json.dumps(log),flush=True)
                if run:run.log(log,step=step)
            if step%every==0 or step==total:
                report=evaluate(model,args,'val',rank,world,outdir,step,args.val_groups)
                if args.zero_optimizer and world>1:save_optimizer_shard(optimizer,outdir,step,rank)
                if rank==0:
                    checkpoint=save(model,optimizer,scheduler,args,outdir,step,epoch,batch_idx+1)
                    objective=report.get('huber_total',float('inf'))
                    if objective<best:
                        best=objective;(outdir/'best.json').write_text(json.dumps({'checkpoint':checkpoint,'step':step,'selection_objective':objective,'metrics':report},indent=2))
                    if backup_pool:
                        if backup_future:backup_future.result()
                        backup_future=backup_pool.submit(backup_checkpoint,checkpoint,args.backup_dir,outdir)
                    import shutil
                    keep={pathlib.Path(json.loads((outdir/'best.json').read_text())['checkpoint']).name}
                    checkpoints=sorted(outdir.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
                    keep.update(x.name for x in checkpoints[-2:])
                    for old in checkpoints:
                        if old.name not in keep:shutil.rmtree(old)
                    if run:run.log({f'val/{k}':v for k,v in report.items() if isinstance(v,(int,float))},step=step)
                if world>1:dist.barrier()
                previous_log=time.time()
        if step>=total:break
    if rank==0:
        if run:run.finish()
        if backup_pool:
            backup_future.result();backup_pool.shutdown()
            if (outdir/'wandb').exists():shutil.copytree(outdir/'wandb',pathlib.Path(args.backup_dir)/'wandb',dirs_exist_ok=True)
        complete={'steps':step,'epochs_requested':args.epochs,'best_selection':best}
        (outdir/'TRAIN_COMPLETE.json').write_text(json.dumps(complete))
        if args.backup_dir:(pathlib.Path(args.backup_dir)/'TRAIN_COMPLETE.json').write_text(json.dumps(complete))
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
