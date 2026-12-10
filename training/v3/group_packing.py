"""Build group-preserving packing units, then bin-pack units without splitting."""
from collections import Counter, defaultdict
import random

from ranking import eligible_pairs


def make_plan(metadata, lengths, scores, target=16384, maximum=25600, seed=42, min_gap=5.):
    import binpacking
    groups = defaultdict(list)
    for i, meta in enumerate(metadata):
        groups[meta['g']].append(i)
    rng = random.Random(seed)
    units = []
    for group in sorted(groups):
        indices = list(groups[group]); rng.shuffle(indices)
        # Distribute repeated renders of one MD across chunks where possible.
        by_md = defaultdict(list)
        for i in indices:
            by_md[metadata[i]['md']].append(i)
        ordered = []
        while by_md:
            for key in list(by_md):
                ordered.append(by_md[key].pop())
                if not by_md[key]: del by_md[key]
        chunk = []; size = 0
        for i in ordered:
            if lengths[i] > maximum:
                raise ValueError('Training sample exceeds maximum length')
            if chunk and size + lengths[i] > target:
                units.append((chunk, size)); chunk = []; size = 0
            chunk.append(i); size += lengths[i]
            if size >= target:
                units.append((chunk, size)); chunk = []; size = 0
        if chunk: units.append((chunk, size))
    # Bound binpacking runtime/memory, matching the original 1000-item batches.
    packs = []
    for start in range(0, len(units), 1000):
        batch = [(i, length) for i, (_, length) in enumerate(units[start:start+1000], start)]
        for packed in binpacking.to_constant_volume(batch, target, weight_pos=1):
            packs.append([row for unit, _ in packed for row in units[unit][0]])
    flattened = [i for pack in packs for i in pack]
    if sorted(flattened) != list(range(len(metadata))):
        raise RuntimeError('Group packing lost or repeated rows')
    counts = Counter(); participants = set(); packing_lengths = []; packed_pair_counts = []
    for pack in packs:
        packing_lengths.append(sum(lengths[i] for i in pack))
        pairs = eligible_pairs([metadata[i] for i in pack], [scores[i] for i in pack], min_gap)
        packed_pair_counts.append(len(pairs))
        for group, w, l in pairs:
            counts[group] += 1; participants.update((pack[w], pack[l]))
    if max(packing_lengths) > maximum or not counts:
        raise RuntimeError('Invalid pack lengths or no eligible training pairs')
    return {'packed_idx': packs, 'packed_length': packing_lengths, 'packed_pair_counts': packed_pair_counts,
            'group_pair_counts': dict(counts), 'rank_scale': len(metadata) / len(counts),
            'summary': {'rows': len(metadata), 'groups': len(groups), 'rank_groups': len(counts),
                        'pairs_gap5': sum(counts.values()), 'rank_participant_rows': len(participants),
                        'ce_only_rows': len(metadata) - len(participants), 'packs': len(packs),
                        'tokens': sum(lengths), 'max_pack_tokens': max(packing_lengths),
                        'packing_utilization': sum(lengths) / sum(max(target, x) for x in packing_lengths),
                        'min_gap': min_gap, 'seed': seed}}
