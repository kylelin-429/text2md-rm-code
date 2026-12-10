"""Keep the released LM head; initialize one unused vocabulary row as the new zero band."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoProcessor, AddedToken

from band_targets import BAND_TOKENS, CENTERS, ZERO_TOKEN, ZERO_BIAS_INIT


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--out',required=True)
    args=p.parse_args(); source=Path(args.source); out=Path(args.out)
    if (out/'initialization.json').exists():
        raise RuntimeError('Initialization already exists; do not overwrite it')
    out.mkdir(parents=True,exist_ok=True)
    config=AutoConfig.from_pretrained(source)
    processor=AutoProcessor.from_pretrained(source)
    tok=processor.tokenizer
    old_ids=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
    if any(len(x)!=1 for x in old_ids): raise RuntimeError('Old bands are not one token')
    old_ids=[x[0] for x in old_ids]
    added=tok.add_tokens([AddedToken(ZERO_TOKEN,special=True,normalized=False)],special_tokens=True)
    if added!=1: raise RuntimeError('Zero token unexpectedly already exists')
    zero_id=tok.convert_tokens_to_ids(ZERO_TOKEN)
    if tok.encode(ZERO_TOKEN,add_special_tokens=False)!=[zero_id]: raise RuntimeError('Zero band is not one token')
    if zero_id>=config.text_config.vocab_size:
        raise RuntimeError('No unused allocated row; explicit embedding resize would be required')
    band_ids=old_ids+[zero_id]
    record={'source':str(source),'centers':CENTERS,'tokens':BAND_TOKENS,'token_ids':band_ids,
            'zero_bias':ZERO_BIAS_INIT,'zero_index':10,'zero_token_id':zero_id,
            'bias_scope':'only the added zero-band bias is trainable; existing token biases stay zero',
            'vocab_size':config.text_config.vocab_size,'max_pixels':1048576,'modified_tensors':{}}
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.json','.jinja','.txt'] and path.name not in ['args.json','README.md']:
            shutil.copy2(path,out/path.name)
    for path in sorted(source.glob('*.safetensors')):
        with safe_open(path,framework='pt',device='cpu') as f:
            keys=list(f.keys()); metadata=f.metadata()
        changed=[k for k in keys if k.endswith('embed_tokens.weight') or k=='lm_head.weight']
        target=out/path.name
        if target.exists(): raise RuntimeError(f'Refusing to overwrite {target}')
        if not changed:
            os.link(path,target)
            continue
        tensors=load_file(path)
        for key in changed:
            weight=tensors[key]
            before=digest(weight[old_ids])
            modified=weight.clone()
            with torch.no_grad(): modified[zero_id].copy_(weight[old_ids[0]])
            assert torch.equal(modified[old_ids],weight[old_ids])
            assert torch.equal(modified[zero_id],weight[old_ids[0]])
            tensors[key]=modified
            record['modified_tensors'][key]={'old_band_rows_sha256':before,
                                            'after_old_band_rows_sha256':digest(modified[old_ids]),
                                            'zero_equals_old_30':True,'shape':list(weight.shape)}
        save_file(tensors,target,metadata=metadata)
        del tensors
    if not record['modified_tensors']: raise RuntimeError('Did not find the scoring/embedding matrix')
    processor.image_processor.size['longest_edge']=1048576
    processor.save_pretrained(out)
    config.save_pretrained(out)
    (out/'score_band_config.json').write_text(json.dumps(record,indent=2))
    (out/'initialization.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)


if __name__=='__main__': main()
