"""Replay actual native eval tensors in HF, bypassing tokenization and image I/O."""
import argparse
import json

import torch

from score import Scorer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--capture', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    scorer = Scorer(args.model, args.device, 'flash_attn')
    capture = torch.load(args.capture, weights_only=True)
    device = scorer.model.device
    cu = capture['cu_seq_lens_q'].to(device)
    text_positions = torch.cat([torch.arange(int(b-a), device=device) for a,b in zip(cu[:-1],cu[1:])])
    seq_idx = torch.repeat_interleave(torch.arange(len(cu)-1, device=device), cu[1:]-cu[:-1]).int()[None]

    def hook(module, positional, kwargs):
        kwargs.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu,
                      max_length_q=int(capture['max_length_q']),
                      max_length_k=int(capture['max_length_k']), seq_idx=seq_idx)
        return positional, kwargs

    handle = scorer.model.model.language_model.register_forward_pre_hook(hook, with_kwargs=True)
    inputs = {k:capture[k].to(device) for k in
              ('input_ids','pixel_values','image_grid_thw','mm_token_type_ids','position_ids')}
    inputs['position_ids'] = torch.cat([text_positions[None,None], inputs['position_ids']], dim=0)
    with torch.inference_mode():
        hidden = scorer.model.model(**inputs, use_cache=False).last_hidden_state[0,capture['score_positions']]
        head = scorer.model.get_output_embeddings()
        logits = head(hidden).float()[:,scorer.ids]
        native_logits = capture['band_logits'].to(device).float()
        native_hidden = capture['score_hidden'].to(device)
        reprojected = head(native_hidden).float()[:,scorer.ids]
        report = {
            'head_reprojection_max_old10':float((reprojected[:,:10]-native_logits[:,:10]).abs().max()),
            'head_reprojection_max_zero':float((reprojected[:,-1]-native_logits[:,-1]).abs().max()),
            'hidden_relative_l2':float(torch.linalg.vector_norm(hidden.float()-native_hidden.float())/torch.linalg.vector_norm(native_hidden.float())),
            'hidden_max_error':float((hidden.float()-native_hidden.float()).abs().max()),
            'mcore_score':(native_logits.softmax(-1)*scorer.centers).sum(-1).tolist(),
            'hf_score':(logits.softmax(-1)*scorer.centers).sum(-1).tolist(),
            'max_probability_error':float((logits.softmax(-1)-native_logits.softmax(-1)).abs().max()),
        }
    handle.remove()
    with open(args.output,'w') as out:json.dump(report,out,indent=2)
    print(json.dumps(report))


if __name__=='__main__':main()
