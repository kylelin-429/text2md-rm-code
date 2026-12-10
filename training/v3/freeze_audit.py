"""Fail startup if the visual encoder is trainable or merger/LLM are frozen."""
import functools
import json
from pathlib import Path

import torch
from swift.megatron.trainers.base import BaseMegatronTrainer

original_prepare = BaseMegatronTrainer._prepare_peft_model
original_step = BaseMegatronTrainer.train_step
state = {}


def category(name):
    if name.startswith('visual.') or '.visual.' in name:
        return 'merger' if 'merger' in name else 'vit'
    return 'llm_and_scores'


@functools.wraps(original_prepare)
def prepare(self, models):
    result = original_prepare(self, models)
    counts = {k: {'total': 0, 'trainable': 0} for k in ('vit', 'merger', 'llm_and_scores')}
    parameters = [(name, p) for model in models for name, p in model.named_parameters()]
    for name, p in parameters:
        c = category(name); counts[c]['total'] += p.numel()
        counts[c]['trainable'] += p.numel() if p.requires_grad else 0
        if (c == 'vit') == p.requires_grad:
            raise RuntimeError('Incorrect freeze contract: ' + name)
    assert counts['vit']['total'] > 0 and counts['vit']['trainable'] == 0
    assert counts['merger']['trainable'] > 0 and counts['llm_and_scores']['trainable'] > 0
    state['counts'] = counts
    state['frozen'] = [p for n, p in parameters if category(n) == 'vit']
    state['gradient_seen'] = {'merger': False, 'llm_and_scores': False}
    state['handles'] = []
    for c in state['gradient_seen']:
        name, parameter = next((n, p) for n, p in parameters if category(n) == c and p.requires_grad and p.ndim >= 2)
        def record(gradient, c=c):
            state['gradient_seen'][c] |= bool(torch.isfinite(gradient).all() and gradient.abs().max() > 0)
            return gradient
        state['handles'].append(parameter.register_hook(record))
    if torch.distributed.get_rank() == 0:
        Path(self.args.output_dir, 'trainable-parameters.json').write_text(json.dumps(counts, indent=2))
        print('[freeze-audit] ' + json.dumps(counts), flush=True)
    return result


@functools.wraps(original_step)
def step(self, *args, **kwargs):
    result = original_step(self, *args, **kwargs)
    if not state.get('verified'):
        if any(p.requires_grad or p.grad is not None for p in state['frozen']):
            raise RuntimeError('Frozen ViT unexpectedly has gradients')
        if not all(state['gradient_seen'].values()):
            raise RuntimeError('Expected nonzero finite merger and LLM gradients')
        for handle in state['handles']: handle.remove()
        state['verified'] = True
        if torch.distributed.get_rank() == 0:
            Path(self.args.output_dir, 'freeze-gradient-audit.json').write_text(json.dumps({
                'passed': True, 'vit_has_gradients': False,
                'gradient_seen': state['gradient_seen'], 'counts': state['counts']}, indent=2))
    return result


BaseMegatronTrainer._prepare_peft_model = prepare
BaseMegatronTrainer.train_step = step
