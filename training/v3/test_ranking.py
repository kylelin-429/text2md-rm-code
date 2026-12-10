import os
os.environ['MDRM_NO_AUTO_APPLY'] = '1'
import unittest
from collections import Counter
import torch

from band_targets import encode_soft, two_hot, decode_soft
from group_packing import make_plan
from ranking import eligible_pairs, ranking_terms, rank_channel, rank_metadata


def meta(group, md, score):
    return {'id': group + md, 'g': group, 'md': md, 'y': float(score)}


class RankingContract(unittest.TestCase):
    def test_wrong_order_updates_both_candidates_in_correct_direction(self):
        metadata = [meta('g', 'a', 80), meta('g', 'b', 60)]
        predictions = torch.tensor([40., 70.], requires_grad=True)
        loss, info = ranking_terms(predictions, torch.tensor([80., 60.]), metadata, {'g': 1}, 2)
        loss.mean().backward()
        self.assertLess(predictions.grad[0], 0)
        self.assertGreater(predictions.grad[1], 0)
        self.assertEqual(info['pairs'], 1)
        self.assertEqual(info['hits'], 0)

    def test_shift_invariance_and_small_correct_margin_has_lower_loss(self):
        metadata = [meta('g', 'a', 80), meta('g', 'b', 60)]
        def calc(pred):
            return ranking_terms(torch.tensor(pred), torch.tensor([80., 60.]), metadata, {'g': 1}, 2)[0].mean()
        torch.testing.assert_close(calc([70., 60.]), calc([80., 70.]))
        self.assertLess(calc([65., 60.]), calc([60., 65.]))

    def test_group_normalization_survives_splitting_into_packs(self):
        a = [meta('a', str(i), y) for i, y in enumerate([40, 60, 80])]
        b = [meta('b', str(i), y) for i, y in enumerate([40, 80])]
        all_meta = a + b
        pairs = eligible_pairs(all_meta, [m['y'] for m in all_meta])
        counts = dict(Counter(g for g, _, _ in pairs)); scale = 5 / 2
        pred = torch.tensor([60., 60., 60., 60., 60.], requires_grad=True)
        targets = torch.tensor([m['y'] for m in all_meta])
        whole = ranking_terms(pred, targets, all_meta, counts, scale)[0].mean()
        chunks = sum(ranking_terms(pred[s], targets[s], all_meta[s], counts, scale)[0].sum()
                     for s in (slice(0, 3), slice(3, 5))) / 5
        torch.testing.assert_close(whole, chunks)
        torch.testing.assert_close(whole, torch.tensor(2.).log())

    def test_no_cross_group_same_md_or_small_gap_pairs(self):
        metadata = [meta('a', 'x', 80), meta('a', 'x', 60), meta('b', 'y', 20), meta('a', 'z', 82)]
        pairs = eligible_pairs(metadata, [m['y'] for m in metadata])
        self.assertEqual(pairs, [('a', 3, 1)])

    def test_one_group_split_across_packs_keeps_one_group_weight(self):
        metadata = [meta('a', str(i), 40+i*10) for i in range(4)] + [
            meta('b', str(i), 40+i*10) for i in range(3)]
        pred = torch.tensor([40., 41., 60., 55., 50., 60., 80.], requires_grad=True)
        targets = torch.tensor([m['y'] for m in metadata])
        value = sum(ranking_terms(pred[s], targets[s], metadata[s], {'a': 2, 'b': 3}, 7/2)[0].sum()
                    for s in (slice(0, 2), slice(2, 4), slice(4, 7))) / 7
        f = torch.nn.functional.softplus
        expected = .5 * ((f(-(pred[1]-pred[0])/5)+f(-(pred[3]-pred[2])/5))/2 +
                         (f(-(pred[5]-pred[4])/5)+f(-(pred[6]-pred[4])/5)+f(-(pred[6]-pred[5])/5))/3)
        torch.testing.assert_close(value, expected)
        a = torch.autograd.grad(value, pred, retain_graph=True)[0]
        b = torch.autograd.grad(expected, pred)[0]
        torch.testing.assert_close(a, b)

    def test_metadata_does_not_change_soft_label(self):
        original = encode_soft(two_hot(75))
        tagged = rank_channel(original, {'id': 'row', 'group_key': 'q|run|step|judge', 'md_key': 'md', 'score': 75})
        self.assertEqual(decode_soft(original), decode_soft(tagged))
        self.assertEqual(rank_metadata(tagged)['id'], 'row')

    def test_packing_preserves_all_rows_and_group_pairs(self):
        metadata = [meta(str(i//4), str(i), 40 + i%4*10) for i in range(28)]
        lengths = [1000]*27 + [18000]
        plan = make_plan(metadata, lengths, [m['y'] for m in metadata])
        self.assertEqual(sorted(i for p in plan['packed_idx'] for i in p), list(range(28)))
        self.assertEqual(plan['summary']['rows'], 28)
        self.assertGreater(plan['summary']['pairs_gap5'], 0)
        self.assertEqual(max(plan['packed_length']), 18000)


if __name__ == '__main__': unittest.main()
