"""Audit packing as a permutation and pad final TRAIN packs to avoid dropped rows."""
import functools
import json
import os
from pathlib import Path

import numpy as np
import torch.distributed as dist
from datasets import load_from_disk
from ranking import rank_metadata


def apply():
    from swift.megatron.pipelines.train.sft import MegatronSft
    original=MegatronSft._prepare_dataset

    @functools.wraps(original)
    def prepare(self):
        datasets=original(self)
        plan_path = os.environ.get('MDRM_GROUP_PACKS')
        if plan_path and os.environ.get('MDRM_EVAL_ONLY') != '1':
            plan = json.loads(Path(plan_path).read_text())
            training = datasets[0]
            if len(training.dataset) != plan['summary']['rows']:
                raise RuntimeError('Group plan does not match training cache')
            # Swift may shuffle cached rows while loading. Bind the plan to
            # identities, not whichever row order happens to reach this hook.
            source = load_from_disk(os.environ['MDRM_TRAIN_CACHE'])
            actual = list(training.dataset['channel'])
            by_id = {rank_metadata(channel)['id']: i for i, channel in enumerate(actual)}
            if len(by_id) != len(source):
                raise RuntimeError('Repeated or missing training identities after cache loading')
            remap = []
            for channel in source['channel']:
                index = by_id[rank_metadata(channel)['id']]
                if channel != actual[index]:
                    raise RuntimeError('Training label/group channel changed during loading')
                remap.append(index)
            training.packed_idx = [[remap[i] for i in pack] for pack in plan['packed_idx']]
            training.packed_length = plan['packed_length']
        report={}
        for split,dataset in zip(['train','mini_val'],datasets):
            if dataset is None: continue
            if not hasattr(dataset,'packed_idx'): raise RuntimeError('V2 requires actual sequence packing')
            n=len(dataset.dataset)
            indices=np.fromiter((i for pack in dataset.packed_idx for i in pack),dtype=np.int64)
            if len(indices)!=n or not np.array_equal(np.sort(indices),np.arange(n)):
                raise RuntimeError(f'{split}: packing lost or repeated original samples')
            if max(dataset.packed_length)>self.args.max_length:
                raise RuntimeError(f'{split}: pack exceeds maximum length')
            expected=os.environ.get('MDRM_EXPECTED_TRAIN_ROWS') if split=='train' else None
            if expected is not None and n!=int(expected):
                raise RuntimeError(f'Tokenization dropped rows: {n} != {expected}')
            before=len(dataset);added=0;extra_rows=0
            if split=='train' or os.environ.get('MDRM_EVAL_ONLY')=='1' or os.environ.get('MDRM_PAD_EVAL')=='1':
                added=(-before)%self.args.global_batch_size
                for i in range(added):
                    pack=list(dataset.packed_idx[i%before])
                    dataset.packed_idx.append(pack)
                    dataset.packed_length.append(dataset.packed_length[i%before])
                    extra_rows+=len(pack)
            report[split]={'unique_rows':n,'packs_before_padding':before,'packs':len(dataset),
                           'padding_packs':added,'padding_row_repetitions':extra_rows,
                           'missing_rows':0,'duplicate_rows_before_padding':0,
                           'maximum_pack_tokens':max(dataset.packed_length)}
        if not dist.is_initialized() or dist.get_rank()==0:
            Path(self.args.output_dir,'packing-audit.json').write_text(json.dumps(report,indent=2))
        return datasets

    MegatronSft._prepare_dataset=prepare


apply()
