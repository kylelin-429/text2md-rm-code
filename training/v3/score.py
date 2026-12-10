"""Score a query/Markdown/image candidate with the exported eleven-band V2 RM."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import torch

from band_targets import BAND_TOKENS, CENTERS
from prepare_data import swift_row


def inference_row(row):
    if 'messages' not in row:
        # The placeholder target only builds the shared prompt; it is removed below.
        row = swift_row(row | {'score': 30.0})
    row = copy.deepcopy(row)
    if row['messages'][-1]['role'] == 'assistant':
        row['messages'].pop()
    row.pop('channel', None)
    return row


class Scorer:
    def __init__(self, model_path, device='cuda:0', attn_impl='sdpa'):
        os.environ['IMAGE_MAX_TOKEN_NUM'] = '1024'
        from swift.model import get_model_processor
        from swift.template import get_template

        path = Path(model_path)
        self.config = json.loads((path / 'score_band_config.json').read_text())
        self.model, processor = get_model_processor(
            str(path), model_type='qwen3_5', use_hf=True,
            torch_dtype=torch.bfloat16, device_map=device, attn_impl=attn_impl)
        self.model.eval()
        if os.environ.get('MDRM_HF_MCORE_GDN'):
            from hf_mcore_compat import apply_gdn_rounding
            apply_gdn_rounding(self.model, os.environ['MDRM_HF_MCORE_GDN'])
        ids = [processor.tokenizer.encode(t, add_special_tokens=False) for t in BAND_TOKENS]
        if ids != [[i] for i in self.config['token_ids']]:
            raise RuntimeError('Exported tokenizer changed score-band IDs')
        if list(self.config['centers']) != list(CENTERS):
            raise RuntimeError('Exported score-band centers changed')
        head = self.model.get_output_embeddings()
        if head.bias is not None:
            raise RuntimeError('Expected bias-free HF export; refusing to apply the zero bias twice')
        bias = torch.zeros(head.weight.shape[0], device=head.weight.device, dtype=head.weight.dtype)
        bias[self.config['zero_token_id']] = self.config['zero_bias']
        head.register_parameter('bias', torch.nn.Parameter(bias, requires_grad=False))
        self.ids = torch.tensor(self.config['token_ids'], device=head.weight.device)
        self.centers = torch.tensor(CENTERS, device=head.weight.device)
        self.template = get_template(
            processor, template_type='qwen3_5', max_length=25600,
            max_pixels=1048576, enable_thinking=False,
            loss_scale='default+ignore_empty_think', padding_side='left')
        self.template.model = self.model
        self.template.set_mode('transformers')

    @torch.inference_mode()
    def score(self, rows):
        from swift.utils import to_device

        encoded = [self.template.encode(inference_row(row)) for row in rows]
        inputs = to_device(self.template.data_collator(encoded), self.model.device)
        _, inputs = self.template.pre_forward_hook(self.model, None, inputs)
        # Compute only the next-token projection; there is no autoregressive generation.
        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        band_logits = logits[:, self.ids]
        probabilities = band_logits.softmax(-1)
        expected = (probabilities * self.centers).sum(-1)
        mass = (band_logits.logsumexp(-1) - logits.logsumexp(-1)).exp()
        return [{'prediction': float(s), 'band_probabilities': p.tolist(), 'band_mass': float(m)}
                for s, p, m in zip(expected, probabilities, mass)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    scorer = Scorer(args.model, args.device)
    with open(args.input) as source, open(args.output, 'x') as dest:
        rows = []
        def flush():
            for row, result in zip(rows, scorer.score(rows)):
                metadata = {k: row[k] for k in ('id', 'query_key', 'group_key', 'md_key', 'score', 'judge') if k in row}
                dest.write(json.dumps(metadata | result) + '\n')
            dest.flush()
            rows.clear()
        for line in source:
            rows.append(json.loads(line))
            if len(rows) == args.batch_size:
                flush()
        if rows:
            flush()


if __name__ == '__main__':
    main()
