import unittest

import torch
from torch.nn import functional as F

from .relations import AnchorReviser,Memory,double_center,grid_positions,relative_read


class Relations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.v=torch.randn(3,5,9,6)
        self.x=torch.randint(1,6,(3,9))

    def test_permutation_and_fair_unary(self):
        sites=torch.randperm(9);symbols=torch.randperm(4)
        pos=grid_positions(9,self.x.device,torch.float32)
        for arm in ("unary","relation"):
            m=AnchorReviser(arm)
            y=m(self.v,self.x)
            renamed=torch.where(self.x>=2,symbols.argsort()[(self.x-2).clamp_min(0)]+2,self.x)
            v=torch.cat((self.v[...,:2],self.v[...,2:].index_select(-1,symbols)),-1)
            out=m(v[:,:,sites],renamed[:,sites],positions=pos[sites])
            torch.testing.assert_close(out["logits"],y["logits"][:,sites][:,:,symbols])
            torch.testing.assert_close(out["addresses"],y["addresses"][:,sites])
        relation=AnchorReviser()
        unary=AnchorReviser("unary")
        unary.load_state_dict(relation.state_dict())
        torch.testing.assert_close(relation(self.v,self.x,intervention="zero")["logits"],unary(self.v,self.x)["logits"])
        out=relation(self.v,self.x)
        objective=F.cross_entropy(out["logits"].transpose(1,2),torch.randint(0,4,(3,9)))
        objective.backward()
        for key in ("address.0.weight","local_factor.weight","anchor_factor.weight","rel_scale","equal_bias"):
            self.assertGreater(dict(relation.named_parameters())[key].grad.norm().item(),0,key)

    def test_planted_equality_swap_and_uniform_row_shape(self):
        diag=torch.tensor([[5.,-5.],[-5.,5.]])
        C=torch.stack((diag,-diag)).reshape(2,1,1,2,2)
        mem=Memory(torch.zeros(2,1,1,2),torch.zeros(2,1,1,2),C)
        p=torch.tensor([[[1.,0.]],[[1.,0.]]])
        _,read=relative_read(mem,p,C)
        self.assertEqual(read.flatten(0,2).argmax(-1).tolist(),[0,1])
        _,cross=relative_read(mem,p,C.flip(0))
        self.assertEqual(cross.flatten(0,2).argmax(-1).tolist(),[1,0])
        _,erased=relative_read(mem,p,None)
        self.assertEqual(erased.abs().sum().item(),0)
        shaped=double_center(torch.randn(2,5,1,4,4))
        self.assertLess(shaped.mean(-2).abs().max().item(),1e-6)
        self.assertLess(shaped.mean(-1).abs().max().item(),1e-6)
        uniform=torch.full((2,1,4),.25)
        mem=Memory(torch.randn(2,5,1,4),torch.randn(2,5,1,4),shaped)
        _,read=relative_read(mem,uniform,shaped)
        self.assertLess(read.abs().max().item(),1e-6)

    def test_donor_identity(self):
        m=AnchorReviser()
        comp=m(self.v,self.x)
        ctrl=m(self.v,self.x,intervention="donor",donor_index=torch.arange(3))
        self.assertTrue(torch.equal(comp["logits"],ctrl["logits"]))
        tilted=m(self.v,self.x,intervention="donor",donor_index=torch.tensor([1,2,0]))
        self.assertFalse(torch.equal(comp["logits"],tilted["logits"]))
        torch.testing.assert_close(comp["addresses"],tilted["addresses"])



class CalibratedControls(unittest.TestCase):
    def test_probability_units_and_temporal_competitor(self):
        from .relation_replication import log_stable,TemporalCorrector
        torch.manual_seed(7)
        raw=torch.randn(2,5,81,11)*10
        stable=torch.where(raw>=0,1+raw,1/(1-raw).clamp_min(1e-12))
        torch.testing.assert_close(log_stable(raw).softmax(-1),stable/stable.sum(-1,keepdim=True))
        model=TemporalCorrector()
        x=torch.randint(1,11,(2,81))
        digit=torch.randperm(9)
        v=log_stable(raw)
        expected=model(v,x)["logits"][:,:,digit]
        renamed=torch.where(x>=2,digit.argsort()[(x-2).clamp_min(0)]+2,x)
        transformed=torch.cat((v[...,:2],v[...,2:][:,:,:,digit]),-1)
        torch.testing.assert_close(model(transformed,renamed)["logits"],expected)


if __name__=="__main__":
    unittest.main()
