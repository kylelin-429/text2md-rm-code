"""Optional diagnostic alignment of HF GDN's BF16 rounding with native Mcore.

Mcore performs standalone L2 normalization and rounds gated RMSNorm before
the gate multiply. HF's fused versions use different rounding boundaries.
This module changes arithmetic only; parameter names/values stay untouched.
"""
import types

import torch
import torch.nn.functional as F


def apply_gdn_rounding(model, mode='all'):
    from fla.modules.l2norm import l2norm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5MLP, Qwen3_5RMSNorm

    if mode not in ('all', 'norm', 'decay', 'full'):
        raise ValueError(mode)

    def make_chunk(module):
        def chunk(q, k, v, **kwargs):
            if mode in ('all', 'decay', 'full'):
                # Mcore evaluates exp(A_log) in parameter dtype before promotion.
                ratio = module.A_log.exp().float() / module.A_log.float().exp()
                kwargs['g'] = kwargs['g'] * ratio
            if mode in ('all', 'norm', 'full'):
                if kwargs.pop('use_qk_l2norm_in_kernel') is not True:
                    raise RuntimeError('Unexpected HF GDN normalization contract')
                q = l2norm(q.contiguous())
                k = l2norm(k.contiguous())
                kwargs['use_qk_l2norm_in_kernel'] = False
            return chunk_gated_delta_rule(q, k, v, **kwargs)
        return chunk

    def norm_forward(self, x, gate):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        normalized = (normalized * self.weight.float()).to(x.dtype)
        return (normalized * F.silu(gate.float())).to(x.dtype)

    def mlp_forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        return self.down_proj((F.silu(gate.float()) * up.float()).to(x.dtype))

    count = 0
    for module in model.modules():
        if isinstance(module, Qwen3_5GatedDeltaNet):
            module.chunk_gated_delta_rule = make_chunk(module)
            if mode in ('all', 'norm', 'full'):
                module.norm.forward = types.MethodType(norm_forward, module.norm)
            count += 1
        if mode == 'full' and isinstance(module, Qwen3_5MLP):
            module.forward = types.MethodType(mlp_forward, module)
        if mode == 'full' and isinstance(module, Qwen3_5RMSNorm):
            from transformer_engine.pytorch import RMSNorm
            native = RMSNorm(module.weight.numel(), eps=module.eps, zero_centered_gamma=True,
                             device=module.weight.device, params_dtype=module.weight.dtype)
            native.weight = module.weight
            module.forward = native.forward
    if count != 24:
        raise RuntimeError(f'Expected 24 Qwen3.5-4B GDN layers, found {count}')
    return count
