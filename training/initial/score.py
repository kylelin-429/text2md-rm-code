"""Usage: python score.py --model RELEASE_DIR --input items.jsonl --output scores.jsonl"""
import argparse,json,pathlib
import torch
from modeling import RewardModel,make_processor,encode


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--input',required=True)
    p.add_argument('--output',required=True);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--attention');p.add_argument('--fast-causal',action=argparse.BooleanOptionalAction,default=None)
    args=p.parse_args()
    torch.set_num_threads(4)
    model=RewardModel.from_export(args.model,attn_implementation=args.attention,fast_causal=args.fast_causal).cuda().eval()
    processor=make_processor(args.model)
    from PIL import Image
    with open(args.input) as src,open(args.output,'w') as out:
        batch=[]
        def flush():
            inputs={k:v.cuda() for k,v in encode(processor,batch).items()}
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):scores,probs=model(**inputs)
            for row,score,prob in zip(batch,scores.tolist(),probs.tolist()):
                out.write(json.dumps({'id':row.get('id'),'score':score,'score_probs':prob})+'\n')
            out.flush();batch.clear()
        for line in src:
            row=json.loads(line)
            if 'width' not in row or 'height' not in row:
                with Image.open(row['image']) as im:row['width'],row['height']=im.size
            batch.append(row)
            if len(batch)>=args.batch_size:flush()
        if batch:flush()


if __name__=='__main__':main()
