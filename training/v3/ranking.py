"""Within-rollout Bradley–Terry loss on differentiable expected band scores.

Metadata is carried in the dataset channel only, never in the model prompt.
Groups use the existing query/run/step/judge-manifest key. Planned pair counts
normalize each original group across its potentially multiple packing chunks.
"""
from collections import defaultdict
import hashlib
import json

import torch
import torch.nn.functional as F

from band_targets import decode_identity, with_identity


def rank_channel(channel, row):
    meta = {'id': row['id'], 'g': hashlib.sha256(row['group_key'].encode()).hexdigest(),
            'md': row['md_key'], 'y': float(row['score'])}
    return with_identity(channel, 'rank3:' + json.dumps(meta, separators=(',', ':')))


def rank_metadata(channel):
    identity = decode_identity(channel)
    if not identity or not identity.startswith('rank3:'):
        raise ValueError('Training ranking loss requires rank3 metadata')
    meta = json.loads(identity[6:])
    if set(meta) != {'id', 'g', 'md', 'y'} or any(not isinstance(meta[k], str) or not meta[k] for k in ('id', 'g', 'md')):
        raise ValueError('Invalid rank3 metadata')
    if not isinstance(meta['y'], (int, float)) or not 0 <= meta['y'] <= 100:
        raise ValueError('Invalid raw scalar in rank3 metadata')
    return meta


def eligible_pairs(metadata, targets, min_gap=5.):
    groups = defaultdict(list)
    for i, meta in enumerate(metadata):
        groups[meta['g']].append(i)
    result = []
    for group, indices in groups.items():
        for at, i in enumerate(indices):
            for j in indices[:at]:
                delta = targets[i] - targets[j]
                if metadata[i]['md'] == metadata[j]['md'] or abs(delta) < min_gap or delta == 0:
                    continue
                result.append((group, i if delta > 0 else j, j if delta > 0 else i))
    return result


def ranking_terms(predictions, targets, metadata, group_pair_counts, scale,
                  temperature=5., min_gap=5.):
    """Return per-candidate contributions; their mean is the scaled rank loss.

For N training rows and G groups with planned eligible pairs, scale=N/G.
Each group's contribution over the epoch is its mean planned-pair loss, not
its number of pairs. Splitting a group into packs does not multiply its weight.
Both winners and losers retain gradients. CE still trains every candidate.
"""
    if temperature <= 0 or min_gap <= 0 or scale <= 0:
        raise ValueError('Positive ranking temperature, gap and scale required')
    raw_targets = [m['y'] for m in metadata]
    if not torch.allclose(targets.detach(), targets.new_tensor(raw_targets), atol=1e-4, rtol=0):
        raise ValueError('Ranking metadata and soft labels disagree')
    pairs = eligible_pairs(metadata, raw_targets, min_gap)
    contribution = predictions * 0.
    if not pairs:
        return contribution, {'pairs': 0, 'hits': 0.}
    winners = torch.tensor([w for _, w, _ in pairs], device=predictions.device)
    losers = torch.tensor([l for _, _, l in pairs], device=predictions.device)
    weights = predictions.new_tensor([scale / group_pair_counts[g] for g, _, _ in pairs])
    margins = predictions[winners] - predictions[losers]
    weighted = F.softplus(-margins / temperature) * weights
    contribution = contribution.index_add(0, winners, weighted * .5)
    contribution = contribution.index_add(0, losers, weighted * .5)
    hits = (margins.detach() > 0).float() + .5 * (margins.detach() == 0).float()
    return contribution, {'pairs': len(pairs), 'hits': float(hits.sum())}
