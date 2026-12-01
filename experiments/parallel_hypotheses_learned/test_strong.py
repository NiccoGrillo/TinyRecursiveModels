"""Check backbone adaptation, prefix invariance, exact selection and native work."""
import unittest

import torch
from torch.nn import functional as F

from experiments.decision_stability.model import load_model,smoke_config
from experiments.parallel_hypotheses_learned.model import ARMS,AdaptedLinear
from experiments.parallel_hypotheses_learned.strong import StrongReasoner


class StrongTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(97)
        self.x=torch.randint(1,11,(2,81))
        self.y=(self.x+2)%11

    def create(self,arm):
        torch.manual_seed(13)
        c=smoke_config()
        c.update(hidden_size=16,puzzle_emb_ndim=16,H_cycles=2,L_cycles=2,forward_dtype="bfloat16")
        return StrongReasoner(load_model(c),arm,slots=8,width=16)

    def test_private_gradients_and_immutable_native_warmup(self):
        m=self.create("communicate").train()
        old=m.warm_start(self.x)
        groups=m.parameter_groups(1e-4,1e-3)
        first,second=[{id(p) for p in g["params"]} for g in groups]
        self.assertFalse(first & second)
        self.assertEqual(first|second,{id(p) for p in m.parameters() if p.requires_grad})
        self.assertFalse(any(isinstance(layer,AdaptedLinear) for layer in m.modules()))
        self.assertFalse(m.frozen_native.training or m.native.training)
        self.assertNotEqual(next(m.frozen_adapter.inner.L_level.parameters()).data_ptr(),
                            next(m.adapter.inner.L_level.parameters()).data_ptr())
        before=next(m.adapter.inner.L_level.parameters()).detach().clone()
        out=m(self.x,warm_state=old)
        F.cross_entropy(out["logits"].transpose(1,2),self.y).backward()
        for name,p in m.named_parameters():
            if p.requires_grad:
                self.assertTrue(p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0,name)
            else:
                self.assertIsNone(p.grad,name)
        torch.optim.AdamW(groups).step()
        after=m.warm_start(self.x)
        self.assertTrue(torch.equal(old.z_H,after.z_H) and torch.equal(old.z_L,after.z_L))
        self.assertFalse(torch.equal(before,next(m.adapter.inner.L_level.parameters())))
        cached=m.eval()(self.x,warm_state=after)
        fresh=m.eval()(self.x)
        self.assertTrue(torch.equal(cached["logits"],fresh["logits"]))

    def test_routes_and_matched_macro_counts(self):
        for arm in ARMS:
            with self.subTest(arm=arm),torch.no_grad():
                m=self.create(arm).eval()
                warm=m.warm_start(self.x)
                route,gates=m.router(warm,m.adapter.inner.embed_tokens(self.x))
                self.assertTrue(torch.allclose(gates.sum(1),torch.ones_like(gates[:,0])))
                self.assertTrue(torch.allclose(route.sum(1),torch.zeros_like(route[:,0]),atol=1e-6))
                self.assertEqual(route[:,:,:m.adapter.inner.puzzle_emb_len].count_nonzero().item(),0)
                self.assertLessEqual(route.abs().max().item(),.25)
                calls=[]
                def count(module,args,outputs):
                    calls.append(len(outputs))
                hooks=[ad.inner.L_level.register_forward_hook(count) for ad in (m.adapter,m.frozen_adapter)]
                z=m(self.x)
                for hook in hooks:
                    hook.remove()
                self.assertEqual(sum(calls),10*len(self.x)*m.adapter.module_calls_per_macro)
                self.assertEqual(m.macro_work,10)
                self.assertGreater(z["route_realized_norm"].item(),0)
                self.assertGreater(z["route_active_fraction"].item(),0)
                self.assertTrue(torch.equal(z["logits"],z["branch_logits"][torch.arange(2),z["choice"]]))
                if arm=="communicate":
                    identity=m(self.x,"donor",donor_index=torch.arange(2))
                    self.assertTrue(torch.equal(z["logits"],identity["logits"]))
                    self.assertEqual(m(self.x,"zero")["write_norm"].item(),0)


if __name__=="__main__":
    unittest.main()
