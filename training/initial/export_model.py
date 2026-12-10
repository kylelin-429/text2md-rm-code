import argparse,gc,json,pathlib,shutil,sqlite3
import torch
from safetensors.torch import save_file
from transformers import AutoConfig
from modeling import RewardModel,make_processor,encode,prepare_trainable_parameters


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--base',required=True)
    p.add_argument('--out',required=True);p.add_argument('--verify-db',required=True)
    p.add_argument('--verify-attention');p.add_argument('--verify-fast-causal',action='store_true',default=None)
    args=p.parse_args()
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    state=torch.load(pathlib.Path(args.checkpoint)/'training.pt',map_location='cpu',weights_only=False,mmap=True)
    # Preserve stored parameter precision exactly; optional quantization is a separate change.
    save_file({k:v.contiguous() for k,v in state['model'].items()},str(out/'model.safetensors'))
    AutoConfig.from_pretrained(args.base).save_pretrained(out)
    max_pixels=state['args'].get('max_pixels',1048576)
    processor=make_processor(args.base,max_pixels=max_pixels);processor.save_pretrained(out)
    for name in ['modeling.py','score.py']:shutil.copy2(pathlib.Path(__file__).parent/name,out/name)
    runtime=pathlib.Path(__file__).parent/'runtime.json'
    if runtime.exists():shutil.copy2(runtime,out/'runtime.json')
    config={'format':'md-image-reward-v1','support':list(range(101)),'prediction':'probability-weighted mean',
            'bf16_residual':state['args'].get('bf16_residual',False),
            'attn_implementation':state['args'].get('attn_implementation','sdpa'),
            'fast_causal':state['args'].get('fast_causal',False),
            'trained_language_layers':state['args'].get('train_last_layers',0) or 'all',
            'input':['query','markdown','image','width','height','optional requested_aspect_ratio'],
            'loss':{'absolute_huber':1,'difference_huber':1,'delta':5},
            'source_checkpoint':str(args.checkpoint),'step':state['step'],'max_pixels':max_pixels,
            'distribution_is_calibrated_uncertainty':False}
    (out/'reward_config.json').write_text(json.dumps(config,indent=2))
    with sqlite3.connect(f'file:{args.verify_db}?mode=ro',uri=True) as db:
        rows=[json.loads(r[0]) for r in db.execute("SELECT payload FROM rows WHERE split='val' ORDER BY id LIMIT 16")]
    if not rows:raise RuntimeError('No validation examples for export parity')
    torch.set_num_threads(4)
    def predict(model):
        values=[];model.cuda().eval()
        for i in range(0,len(rows),2):
            inputs={k:v.cuda() for k,v in encode(processor,rows[i:i+2]).items()}
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):scores,_=model(**inputs)
            values.extend(scores.tolist())
        return torch.tensor(values)
    attention=args.verify_attention or state['args'].get('attn_implementation','sdpa')
    fast_causal=args.verify_fast_causal if args.verify_fast_causal is not None else state['args'].get('fast_causal',False)
    baseline=RewardModel(args.base,checkpointing=False,attn_implementation=attention,fast_causal=fast_causal,
                         bf16_residual=state['args'].get('bf16_residual',False))
    baseline=prepare_trainable_parameters(baseline,state['args'].get('train_last_layers',0))
    baseline.load_state_dict(state['model']);before=predict(baseline)
    del baseline,state;gc.collect();torch.cuda.empty_cache()
    exported=RewardModel.from_export(out);processor=make_processor(out);after=predict(exported)
    delta=(before-after).abs()
    report={'n':len(rows),'baseline_attention':attention,'baseline_fast_causal':fast_causal,
            'export_attention':config['attn_implementation'],'export_fast_causal':config['fast_causal'],
            'max_abs_delta':delta.max().item(),'mean_abs_delta':delta.mean().item(),
            'passed':bool(delta.max()<=.05),'threshold':.05}
    (out/'parity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not report['passed']:raise RuntimeError('Export parity failed')
    (out/'README.md').write_text('# MD image reward model\n\nInputs: query, markdown, generated image, original canvas width/height. Output: expected quality score on 0–100.\n\nRun `python score.py --model . --input items.jsonl --output scores.jsonl`. This is a custom reward model; use the included loader rather than a generative AutoModel loader. Score probabilities are not calibrated confidence.\n\nThe default loader preserves the training attention/convolution backends for numerical parity; see runtime.json for the tested environment. For other hardware, `--attention sdpa --no-fast-causal` selects a portable backend, whose scores may differ slightly.\n')


if __name__=='__main__':main()
