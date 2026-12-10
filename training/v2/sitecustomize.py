"""Expose only the selected FlashAttention backend in this isolated runtime.

FA2 2.8.3.post1 also ships an experimental flash_attn.cute package whose API
does not match installed CUTLASS 4.8.1. Mcore probes it even for FA2 training,
and catches ImportError but not its AttributeError. Mark this unused backend
unavailable before Mcore imports; do not alter the FA2 implementation.
"""
import importlib.abc
import os
import sys


if os.environ.get('MDRM_FA2_ONLY') == '1':
    class FA2Only(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'flash_attn.cute' or fullname.startswith('flash_attn.cute.'):
                raise ModuleNotFoundError('Experimental FA4 is disabled in the pinned FA2 runtime', name=fullname)
            return None
    sys.meta_path.insert(0, FA2Only())
