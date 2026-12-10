"""Test score-position alignment and optimization equivalence, not just shapes."""
import os
os.environ['MDRM_NO_AUTO_APPLY']='1'
import math
import unittest

import torch

from band_targets import CENTERS, ZERO_BIAS_INIT, two_hot, encode_soft
from soft_band_plugin import mark_positions, soft_terms


class SoftBandLossContract(unittest.TestCase):
    def setUp(self):
        self.ids=torch.tensor([2,3,4,5,6,7,8,9,10,11,20])
        self.centers=torch.tensor(CENTERS)

    def test_packed_labels_are_aligned_and_eos_is_masked(self):
        labels=torch.full((1,12),-100)
        labels[0,3]=2;labels[0,4]=30
        labels[0,9]=20;labels[0,10]=30
        channels=[encode_soft(two_hot(40)),encode_soft(two_hot(5))]
        p=mark_positions(labels,channels,self.ids,[0,6,12])
        self.assertEqual(p.position.tolist(),[3,9])
        self.assertEqual(int((labels!=-100).sum()),2)
        torch.testing.assert_close((p.target*self.centers).sum(-1),torch.tensor([40.,5.]))

    def test_missing_target_position_fails(self):
        labels=torch.full((1,12),-100);labels[0,3]=2
        with self.assertRaises(RuntimeError):
            mark_positions(labels,[encode_soft(two_hot(40)),encode_soft(two_hot(5))],self.ids,[0,6,12])

    def test_sparse_projection_matches_dense_loss_and_gradients(self):
        torch.manual_seed(42)
        tensors=[torch.randn(13,2,8),torch.randn(31,8),torch.randn(31)]
        positions=torch.tensor([3,9,11]);batches=torch.tensor([0,1,0])
        target=torch.tensor([two_hot(x) for x in [15.,97.,100.]])
        def calculate(sparse):
            h,w,b=[x.clone().requires_grad_() for x in tensors]
            if sparse:
                selected=h[positions,batches]@w.T+b
            else:
                selected=(h@w.T+b)[positions,batches]
            ce,_=soft_terms(selected,target,self.ids,self.centers)
            loss=ce.mean();loss.backward()
            return loss.detach(),[x.grad for x in [h,w,b]]
        dense,dense_grads=calculate(False);sparse,sparse_grads=calculate(True)
        torch.testing.assert_close(dense,sparse)
        for a,b in zip(dense_grads,sparse_grads):torch.testing.assert_close(a,b)

    def test_full_vocabulary_ce_penalizes_non_band_mass(self):
        q=torch.tensor([two_hot(30)])
        z=torch.zeros(1,31)
        before,_=soft_terms(z,q,self.ids,self.centers)
        z[0,30]=10
        after,_=soft_terms(z,q,self.ids,self.centers)
        self.assertGreater(after.item(),before.item())

    def test_zero_initialization_preserves_old_ratios(self):
        torch.manual_seed(9)
        h=torch.randn(4,8,dtype=torch.float64)
        old_w=torch.randn(10,8,dtype=torch.float64)
        new_w=torch.cat([old_w,old_w[:1]])
        bias=torch.zeros(11,dtype=torch.float64);bias[-1]=ZERO_BIAS_INIT
        old_p=(h@old_w.T).softmax(-1)
        p=(h@new_w.T+bias).softmax(-1)
        torch.testing.assert_close(p[:,:10]/p[:,:10].sum(-1,keepdim=True),old_p)
        torch.testing.assert_close(p[:,-1]/p[:,0],torch.full((4,),.01,dtype=torch.float64))


if __name__=='__main__':unittest.main()
