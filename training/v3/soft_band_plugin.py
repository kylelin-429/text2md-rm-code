"""Megatron-SWIFT 4.4.2: exact 11-band soft CE at one position per candidate.

Adapted from the released GenRM soft_band_loss.py. Keep full-vocabulary CE,
including its penalty for probability outside the score bands. TP=CP=PP=1;
DDP can use all four GPUs. Score-position-only output projection is algebraically
equivalent to dense projection followed by masking, and avoids S x V logits.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch

from band_targets import BAND_TOKENS, CENTERS, ZERO_BIAS_INIT, decode_soft, decode_identity
from ranking import rank_metadata, ranking_terms

_PENDING = collections.deque()
_METRICS = collections.deque()
_APPLIED = False
METRICS = ('soft_ce','soft_kl','soft_band_mass','soft_abs_err','soft_top1', 'rank_loss', 'rank_pairs_per_candidate')


@dataclass
class Pending:
    pointer: int
    shape: tuple
    batch: torch.Tensor
    position: torch.Tensor
    target: torch.Tensor
    sparse: bool = False
    prefix_hashes: list | None = None
    diagnostic: dict | None = None
    identities: list | None = None
    ranking: list | None = None


def soft_terms(logits, target, band_ids, centers):
    logp = logits.float().log_softmax(-1)[:,band_ids]
    ce = -(target * logp).sum(-1)
    with torch.no_grad():
        band_logp = logp - torch.logsumexp(logp,dim=-1,keepdim=True)
        probabilities = band_logp.exp()
        kl = (target * (target.clamp_min(1e-30).log()-band_logp)).sum(-1)
        error = ((probabilities-target)*centers).sum(-1).abs()
        mass = logp.exp().sum(-1)
        top1 = (probabilities.argmax(-1)==target.argmax(-1)).float()
    return ce, dict(soft_ce=ce.detach(),soft_kl=kl,soft_band_mass=mass,soft_abs_err=error,soft_top1=top1)


def mark_positions(labels, channels, band_ids, boundaries=None):
    """Mask non-band output tokens; require one aligned band per soft sample."""
    if boundaries is None:
        if len(channels)!=labels.shape[0]: raise RuntimeError('Unpacked channel/batch mismatch')
        spans=[(b,0,labels.shape[1]) for b in range(labels.shape[0])]
    else:
        if labels.shape[0]!=1 or len(boundaries)-1<len(channels):
            raise RuntimeError('Packed channel/boundary mismatch')
        spans=[(0,boundaries[i],boundaries[i+1]) for i in range(len(channels))]
    batches=[]; positions=[]; targets=[]
    for (b,lo,hi),channel in zip(spans,channels):
        q=decode_soft(channel)
        segment=labels[b,lo:hi]
        supervised=segment!=-100
        band=supervised & torch.isin(segment,band_ids)
        found=band.nonzero().flatten()
        if found.numel()!=1:
            raise RuntimeError(f'Expected one score position per sample, found {found.numel()}')
        expected_id=band_ids[max(range(len(q)),key=q.__getitem__)]
        if segment[found[0]]!=expected_id:
            raise RuntimeError('Soft target and supervised band disagree; possible packing misalignment')
        segment[supervised & ~band]=-100
        batches.append(b); positions.append(lo+int(found.item())); targets.append(q)
    if int((labels!=-100).sum())!=len(channels):
        raise RuntimeError('Unaccounted supervised token or dropped soft target')
    device=labels.device
    return Pending(labels.data_ptr(),tuple(labels.shape),
                   torch.tensor(batches,dtype=torch.long,device=device),
                   torch.tensor(positions,dtype=torch.long,device=device),
                   torch.tensor(targets,dtype=torch.float32,device=device))


def apply():
    global _APPLIED
    if _APPLIED or os.environ.get('MDRM_NO_AUTO_APPLY')=='1': return
    from megatron.core import mpu
    from megatron.core.models.common.language_module.language_module import LanguageModule
    from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
    from swift.megatron.trainers.base import BaseMegatronTrainer
    from swift.megatron.trainers.trainer import MegatronTrainer
    from swift.utils import get_logger

    logger=get_logger(); state={}
    sparse=os.environ.get('MDRM_SPARSE_LOGITS','1')=='1'
    original_prepare=BaseMegatronTrainer._prepare_peft_model
    original_batch=MegatronTrainer.get_batch
    original_loss=MegatronTrainer.loss_func
    original_save=BaseMegatronTrainer.save_checkpoint
    if tuple(inspect.signature(LanguageModule.compute_language_model_loss).parameters)[:3] != ('self','labels','logits'):
        raise RuntimeError('Unsupported Megatron language loss API')

    @functools.wraps(original_prepare)
    def prepare(self,models):
        if any(getattr(self.args,name)!=1 for name in
               ['tensor_model_parallel_size','context_parallel_size','pipeline_model_parallel_size']):
            raise RuntimeError('V2 plugin is validated for TP=CP=PP=1 only')
        result=original_prepare(self,models)
        tok=self.template.tokenizer
        ids=[tok.encode(s,add_special_tokens=False) for s in BAND_TOKENS]
        if any(len(i)!=1 for i in ids): raise RuntimeError('Score bands must each be one token')
        state['ids']=torch.tensor([i[0] for i in ids],dtype=torch.long)
        state['centers']=torch.tensor(CENTERS,dtype=torch.float32)
        source=Path(os.environ['MDRM_BAND_CONFIG'])
        state['config']=json.loads(source.read_text())
        state['rank_enabled'] = os.environ.get('MDRM_RANK_ENABLED', '1') == '1'
        state['rank_lambda'] = float(os.environ.get('MDRM_RANK_LAMBDA', '.2'))
        state['rank_temperature'] = float(os.environ.get('MDRM_RANK_TEMPERATURE', '5'))
        state['rank_min_gap'] = float(os.environ.get('MDRM_RANK_MIN_GAP', '5'))
        if state['rank_enabled']:
            plan = json.loads(Path(os.environ['MDRM_GROUP_PACKS']).read_text())
            state['rank_counts'] = plan['group_pair_counts']
            state['rank_scale'] = plan['rank_scale']
        if state['ids'].tolist()!=state['config']['token_ids']: raise RuntimeError('Tokenizer band IDs changed')
        state['layers']=[]
        for model in models:
            lm=model.language_model if hasattr(model,'language_model') else model
            if getattr(lm,'mtp',None) is not None: raise RuntimeError('MTP is outside the score-only contract')
            layer=lm.output_layer
            if layer.bias is not None or layer.skip_bias_add:
                raise RuntimeError('Expected released bias-free output projection with inline bias support')
            weight=lm.shared_embedding_or_output_weight()
            if self.args.mcore_model is None:
                rows=weight.detach()[state['ids'][:10].to(weight.device)].cpu().contiguous()
                actual=hashlib.sha256(rows.view(torch.uint8).numpy().tobytes()).hexdigest()
                expected=next(iter(state['config']['modified_tensors'].values()))['old_band_rows_sha256']
                if actual!=expected:
                    raise RuntimeError('Megatron did not preserve the released ten score-projection rows')
                if not torch.equal(weight[state['ids'][-1]],weight[state['ids'][0]]):
                    raise RuntimeError('Megatron changed the zero-band initialization')
                if torch.distributed.get_rank()==0:
                    Path(self.args.output_dir,'score-head-initialization.json').write_text(json.dumps({
                        'old_rows_sha256':actual,'zero_equals_30':True,
                        'band_ids':state['ids'].tolist(),'bias_target':state['config']['zero_bias']},indent=2))
            bias=torch.nn.Parameter(torch.zeros(weight.shape[0],dtype=weight.dtype,device=weight.device))
            with torch.no_grad(): bias[state['ids'][-1]]=state['config'].get('zero_bias',ZERO_BIAS_INIT)
            set_tensor_model_parallel_attributes(bias,True,0,1)
            bias.allreduce=True
            layer.register_parameter('bias',bias)
            zero_id=int(state['ids'][-1])
            def mask_bias_gradient(gradient,zero_id=zero_id):
                masked=torch.zeros_like(gradient); masked[zero_id]=gradient[zero_id]
                return masked
            bias.register_hook(mask_bias_gradient)
            original_forward=layer.forward
            def output_forward(hidden,*args,_original=original_forward,**kwargs):
                if _PENDING and _PENDING[0].diagnostic is not None:
                    pending=_PENDING[0]
                    pending.diagnostic['score_hidden']=hidden[pending.position,pending.batch].detach().cpu()
                if sparse:
                    if len(_PENDING)!=1: raise RuntimeError('Sparse projection requires one pending microbatch')
                    pending=_PENDING[0]
                    hidden=hidden[pending.position,pending.batch].unsqueeze(1)
                    pending.sparse=True
                return _original(hidden,*args,**kwargs)
            layer.forward=output_forward
            state['layers'].append(layer)
        logger.info(f'MD RM v2: eleven bands, full-vocabulary soft CE, sparse logits={sparse}, '
                    f'trainable zero bias initialized from {state["config"]["zero_bias"]}')
        return result

    @functools.wraps(original_batch)
    def get_batch(self,data_iterator,vp_stage=None):
        data=original_batch(self,data_iterator,vp_stage)
        if _PENDING: raise RuntimeError('Previous soft microbatch was not consumed')
        labels=data.get('labels'); channels=data.get('channel')
        if labels is None or not channels: raise RuntimeError('Every V2 sample requires labels and q11 channel')
        packed=data.get('packed_seq_params')
        boundaries=packed.cu_seqlens_q.tolist() if packed is not None else None
        pending=mark_positions(labels,channels,state['ids'].to(labels.device),boundaries)
        if state['rank_enabled'] and torch.is_grad_enabled():
            pending.ranking = [rank_metadata(c) for c in channels]
        if os.environ.get('MDRM_SCORE_OUTPUT') and not torch.is_grad_enabled():
            pending.identities=[decode_identity(c) for c in channels]
            if any(i is None for i in pending.identities):
                raise RuntimeError('Native scoring requires an explicit identity per candidate')
        if os.environ.get('MDRM_PARITY_DIR') and not torch.is_grad_enabled():
            tokens=data['input_ids'].detach().cpu()
            pending.prefix_hashes=[]
            for i,(b,p) in enumerate(zip(pending.batch.tolist(),pending.position.tolist())):
                lo=boundaries[i] if boundaries is not None else 0
                prefix=tokens[b,lo:p+1].tolist()
                pending.prefix_hashes.append(hashlib.sha256(json.dumps(prefix,separators=(',',':')).encode()).hexdigest())
            if os.environ.get('MDRM_PARITY_INPUTS')=='1' and not state.get('diagnostic_saved'):
                pending.diagnostic={k:v.detach().cpu() for k,v in data.items() if torch.is_tensor(v)}
                pending.diagnostic['boundaries']=boundaries
                pending.diagnostic['score_positions']=pending.position.detach().cpu()
                state['diagnostic_saved']=True
        _PENDING.append(pending)
        return data

    def language_loss(self,labels,logits):
        if not _PENDING: raise RuntimeError('No aligned soft target for the model loss')
        pending=_PENDING.popleft()
        if labels.data_ptr()!=pending.pointer or tuple(labels.shape)!=pending.shape:
            raise RuntimeError('Labels changed between batch preparation and loss')
        if pending.sparse:
            if logits.shape[:2]!=(len(pending.position),1): raise RuntimeError('Wrong sparse logits shape')
            selected=logits[:,0]
        else:
            selected=logits[pending.position,pending.batch]
        ce,terms=soft_terms(selected,pending.target,state['ids'].to(logits.device),state['centers'].to(logits.device))
        total = ce
        terms['rank_loss'] = torch.zeros_like(ce.detach())
        terms['rank_pairs_per_candidate'] = torch.zeros_like(ce.detach())
        if pending.ranking is not None:
            band_prob = selected.float()[:, state['ids'].to(logits.device)].softmax(-1)
            predictions = (band_prob * state['centers'].to(logits.device)).sum(-1)
            targets = (pending.target * state['centers'].to(logits.device)).sum(-1)
            rank, info = ranking_terms(predictions, targets, pending.ranking, state['rank_counts'],
                state['rank_scale'], state['rank_temperature'], state['rank_min_gap'])
            total = ce + state['rank_lambda'] * rank
            terms['rank_loss'] = rank.detach()
            terms['rank_pairs_per_candidate'] = torch.full_like(ce.detach(), info['pairs'] / len(ce))
        if pending.identities is not None:
            band_prob=selected.float()[:,state['ids'].to(logits.device)].softmax(-1)
            predictions=(band_prob*state['centers'].to(logits.device)).sum(-1)
            targets=(pending.target*state['centers'].to(logits.device)).sum(-1)
            dest=Path(os.environ['MDRM_SCORE_OUTPUT']); dest.mkdir(parents=True,exist_ok=True)
            with (dest/f'rank-{torch.distributed.get_rank()}.jsonl').open('a') as handle:
                for i,identity in enumerate(pending.identities):
                    handle.write(json.dumps({'id':identity,'prediction':float(predictions[i]),
                        'band_probabilities':band_prob[i].tolist(),'band_mass':float(terms['soft_band_mass'][i]),
                        'soft_ce':float(ce[i]),'label_expectation':float(targets[i])})+'\n')
        if pending.prefix_hashes is not None:
            band_prob=selected.float()[:,state['ids'].to(logits.device)].softmax(-1)
            predictions=(band_prob*state['centers'].to(logits.device)).sum(-1)
            dest=Path(os.environ['MDRM_PARITY_DIR']); dest.mkdir(parents=True,exist_ok=True)
            if pending.diagnostic is not None:
                pending.diagnostic['band_logits']=selected[:,state['ids'].to(logits.device)].detach().cpu()
                pending.diagnostic['prefix_hashes']=pending.prefix_hashes
                torch.save(pending.diagnostic,dest/f'inputs-rank-{torch.distributed.get_rank()}.pt')
            with (dest/f'rank-{torch.distributed.get_rank()}.jsonl').open('a') as handle:
                for i,prefix_hash in enumerate(pending.prefix_hashes):
                    handle.write(json.dumps({'prefix_sha256':prefix_hash,'prediction':float(predictions[i]),
                        'band_probabilities':band_prob[i].tolist(),'band_mass':float(terms['soft_band_mass'][i]),
                        'target':pending.target[i].tolist()})+'\n')
        result=ce.new_zeros(labels.shape)
        result[pending.batch,pending.position]=total
        _METRICS.append(terms)
        return result

    @functools.wraps(original_loss)
    def loss_func(self,output_tensor,*,labels,loss_scale=None,channels=None,packed_seq_params=None):
        if _PENDING or not _METRICS: raise RuntimeError('Soft batch did not reach its loss function')
        loss,n,metrics=original_loss(self,output_tensor,labels=labels,loss_scale=loss_scale,
                                     channels=channels,packed_seq_params=packed_seq_params)
        terms=_METRICS.popleft()
        sums=torch.stack([torch.stack([terms[k].sum(),terms[k].new_tensor(terms[k].numel())]) for k in METRICS])
        torch.distributed.all_reduce(sums,group=mpu.get_data_parallel_group(with_context_parallel=True))
        metrics.update({k:sums[i] for i,k in enumerate(METRICS)})
        return loss,n,metrics

    @functools.wraps(original_save)
    def save_checkpoint(self):
        original_save(self)
        if torch.distributed.get_rank()==0:
            if len(state['layers'])!=1: raise RuntimeError('Unexpected number of scoring layers')
            bias=state['layers'][0].bias.detach().float().cpu()
            zero_id=int(state['ids'][-1]); value=float(bias[zero_id]); bias[zero_id]=0
            if torch.count_nonzero(bias): raise RuntimeError('An old token bias changed unexpectedly')
            config=state['config'] | {'zero_bias':value,'step':self.state.iteration,
                                     'sparse_logits':sparse,'loss':'full-vocabulary soft CE + group-normalized Bradley-Terry',
                                     'rank_lambda':state['rank_lambda'], 'rank_temperature':state['rank_temperature'],
                                     'rank_min_gap':state['rank_min_gap'], 'freeze_vit':True}
            dest=Path(self.args.output_dir)/f'checkpoint-{self.state.iteration}'/'score_band_config.json'
            dest.write_text(json.dumps(config,indent=2))

    BaseMegatronTrainer._prepare_peft_model=prepare
    MegatronTrainer.get_batch=get_batch
    LanguageModule.compute_language_model_loss=language_loss
    MegatronTrainer.loss_func=loss_func
    BaseMegatronTrainer.save_checkpoint=save_checkpoint
    _APPLIED=True


apply()
