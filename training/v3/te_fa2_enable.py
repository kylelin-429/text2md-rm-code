"""Enable the pinned FA2 postrelease in TE 2.16, including late-bound functions.

Adapted from reference/te_fa2_enable.py. Updating capability flags alone is
insufficient after TE's first import: the rejected-version branch leaves its
backend function globals as None. Bind the real installed FA2 functions too.
"""
import importlib.metadata

import flash_attn
import flash_attn.flash_attn_interface as interface
import flash_attn_2_cuda
from packaging.version import Version
from transformer_engine.pytorch.attention.dot_product_attention import backends, context_parallel, utils


if flash_attn.__version__ != '2.8.3.post1' or importlib.metadata.version('transformer-engine') != '2.16.0':
    raise RuntimeError('This compatibility adapter is verified only for TE 2.16.0 / FA2 2.8.3.post1')

fa = utils.FlashAttentionUtils
fa.max_version = Version('2.8.3.post1')
fa.version = Version('2.8.3')
fa.set_flash_attention_version()
functions = {
    'flash_attn_cuda_bwd': flash_attn_2_cuda.varlen_bwd,
    'flash_attn_func': interface.flash_attn_func,
    'flash_attn_varlen_func': interface.flash_attn_varlen_func,
    '_flash_attn_fwd': interface._flash_attn_forward,
    '_flash_attn_bwd': interface._flash_attn_backward,
    '_flash_attn_varlen_fwd': interface._flash_attn_varlen_forward,
    '_flash_attn_varlen_bwd': interface._flash_attn_varlen_backward,
}
for module in (backends, context_parallel):
    for name, function in functions.items():
        if hasattr(module, name):
            setattr(module, name, function)
assert fa.is_installed and callable(backends.flash_attn_varlen_func)
print('[mdrm] TE 2.16 enabled pinned FA2 2.8.3.post1; backend functions bound', flush=True)
