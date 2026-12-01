"""Tests for the low-rank native model and its isolated inter-role path."""
import unittest

import torch
from torch.nn import functional as F

from experiments.decision_stability.model import load_model, smoke_config
from experiments.parallel_hypotheses_learned.model import ARMS, LearnedExchange, LearnedReasoner


class ExchangeTests(unittest.TestCase):
    def test_self_zero_and_peer_donor(self):
        torch.manual_seed(32)
        exchange=LearnedExchange(12,5,3)
        high=torch.randn(4,2,11,12)
        low=torch.randn_like(high)
        messages=exchange.summarize(high,low)
        self.assertEqual(messages.shape,(4,2,3,5))
        ix=torch.tensor([1,2,3,0])
        receive=exchange.write(high,low,messages,donor_index=ix)
        altered=messages.clone()
        altered[:,1]=messages[ix,1]
        aligned=exchange.write(high,low,altered)
        self.assertTrue(torch.equal(receive[:,0],aligned[:,0]))
        self_control=exchange.write(high,low,messages,mode="self")
        self.assertTrue(torch.equal(self_control[:,0],exchange.write(high,low,altered,mode="self")[:,0]))
        self.assertFalse(torch.equal(receive[:,0],exchange.write(high,low,messages)[:,0]))
        self.assertTrue(torch.equal(exchange.write(high,low,messages,mode="zero"),torch.zeros_like(low)))
        self.assertTrue(torch.equal(exchange.write(high,low,messages,donor_index=torch.arange(4)),
                                    exchange.write(high,low,messages)))
        with self.assertRaises(ValueError):
            exchange.write(high,low,messages,donor_index=torch.tensor([-1,0,1,2]))


class ReasonerTests(unittest.TestCase):
    def make(self,arm):
        torch.manual_seed(21)
        cfg=smoke_config()
        cfg.update(hidden_size=16,puzzle_emb_ndim=16,forward_dtype="bfloat16",H_cycles=2,L_cycles=2)
        return LearnedReasoner(load_model(cfg),arm,warm=2,width=8,rank=2,slots=3)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.x=torch.randint(1,11,(2,81))

    def test_exact_output_and_macro_work(self):
        for arm in ARMS:
            with self.subTest(arm=arm),torch.no_grad():
                model=self.make(arm).eval()
                calls=[]
                def count(module,args,out):
                    calls.append(len(args[0]) if args else len(out))
                handle=model.adapter.inner.L_level.register_forward_hook(count)
                out=model(self.x)
                handle.remove()
                actual=sum(calls)//(len(self.x)*model.adapter.module_calls_per_macro)
                self.assertEqual(actual,model.macro_work)
                n=1 if arm=="serial" else 2
                self.assertEqual(out["branch_logits"].shape,(2,n,81,11))
                selected=out["branch_logits"][torch.arange(2),out["choice"]]
                self.assertTrue(torch.equal(out["logits"],selected))
                cached=model.warm_start(self.x)
                reused=model(self.x,warm_state=cached)
                self.assertTrue(torch.equal(out["logits"],reused["logits"]))
                out=model(self.x,intervention="zero")
                self.assertEqual(out["write_norm"].item(),0.)

    def test_gradient_all_components_and_frozen_checkpoint(self):
        model=self.make("communicate").train()
        out=model(self.x)
        y=(self.x+2)%11
        loss=F.cross_entropy(out["logits"].transpose(1,2),y)
        loss.backward()
        self.assertTrue(torch.equal(out["logits"],out["branch_logits"][torch.arange(2),out["choice"]]))
        self.assertGreater(out["write_norm"].item(),0)
        self.assertFalse(model.native.training)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        for name,p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
                self.assertGreater(p.grad.norm().item(),0,name)
        for role in range(2):
            self.assertGreater(model.role.grad[role].norm().item(),0)
        state=model.trainable_state()
        restored=self.make("communicate")
        restored.load_trainable(state)
        self.assertTrue(torch.equal(model.eval()(self.x)["logits"],restored.eval()(self.x)["logits"]))

    def test_warm_prefix_native_parity(self):
        model=self.make("communicate")
        data=model._batch(self.x)
        cfg=smoke_config()
        cfg.update(hidden_size=16,puzzle_emb_ndim=16,forward_dtype="bfloat16",H_cycles=2,L_cycles=2)
        torch.manual_seed(21)
        reference=load_model(cfg)
        state=reference.initial(data)
        for _ in range(2):
            state,_=reference.step(state,data)
        warm=model.warm_start(self.x)
        self.assertTrue(torch.equal(state.z_H,warm.z_H))
        self.assertTrue(torch.equal(state.z_L,warm.z_L))


if __name__=="__main__":
    unittest.main()
