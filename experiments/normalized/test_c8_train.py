"""Loss and integration checks on random CPU tensors only. No optimizer.

To also run the upstream EBR probe, set PH_C8_EBR to the pinned EBR source
directory and run python -m pytest -q experiments/normalized/test_c8_train.py.
The upstream probe runs in its own process because the two repositories both
define a top-level models package.
"""
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


def _ce(logits, labels, valid_mask):
    flat = F.cross_entropy(logits.flatten(0,1), labels.flatten(), reduction="none")
    return flat.view_as(labels)*valid_mask


@pytest.mark.parametrize("paired,step,w",[(False,5000,0.),(True,1000,0.),(True,3000,.25),(True,5000,.5)])
def test_adjust_uses_carried_labels_scaled_endpoint_and_retains_native_terms(paired,step,w):
    from . import c8_train as c

    gen = torch.Generator().manual_seed(307)
    labels = torch.randint(0,6,(32,7),generator=gen).repeat(2,1)
    carry = SimpleNamespace(steps=torch.ones(64),halted=torch.zeros(64,dtype=torch.bool),
                            current_data=dict(inputs=labels,labels=labels),
                            inner_carry=SimpleNamespace(z=torch.zeros(64,7,3)))
    logits = torch.randn(64,7,6,generator=gen,dtype=torch.double,requires_grad=True)
    board = -logits.log_softmax(-1).gather(-1,labels[...,None]).squeeze(-1).mean(-1)
    interior = logits.square().mean((1,2)).sum()
    convergence = logits.mean((1,2)).sin().sum()
    aux = interior+.5*convergence
    loss = board.sum()+aux
    metrics = {"lm_loss": board.detach().sum(), "aux_loss": interior.detach(),
               "convergence_loss": convergence.detach(), "total_loss":loss.detach()}
    native = (carry,loss,metrics,{"logits":logits.detach()},carry.halted.all())
    output = c.adjust(native,logits,step,paired,_ce)
    assert output[0] is carry and output[3] is native[3] and output[4] is native[4]
    temp = 4/900
    pair = board.reshape(2,32)
    softmin = -temp*(torch.logsumexp(-pair/temp,0)-math.log(2.))
    expected = ((1-w)*pair.mean(0)+w*softmin).mean()+aux/64
    torch.testing.assert_close(output[1]/64,expected)
    torch.testing.assert_close(output[1],output[2]["total_loss"])
    torch.testing.assert_close(torch.autograd.grad(output[1]/64,logits,retain_graph=True)[0],
                               torch.autograd.grad(expected,logits)[0])
    assert output[2]["c8_weight_loss"].item()==pytest.approx(w*64)
    assert (output[2]["c8_grad_a_loss"]+output[2]["c8_grad_b_loss"]).item()==pytest.approx(64.)
    assert all(not value.requires_grad for value in output[2].values())


def test_forward_hook_is_removed_after_error():
    from . import c8_train as c

    def fail(model):
        def forward(**kwargs):
            assert len(model._forward_hooks)==1
            assert torch.equal(kwargs["batch"]["labels"][:32],kwargs["batch"]["labels"][32:])
            raise RuntimeError("interrupted segment")
        forward.model = model
        return forward

    head = fail(torch.nn.Identity())
    x = torch.arange(64)[:,None]
    with pytest.raises(RuntimeError,match="interrupted segment"):
        c.paired_forward(head,_ce,3,True,batch=dict(inputs=x,labels=x))
    assert not head.model._forward_hooks


def test_reject_unknown_arm():
    from . import c8_train as c

    with pytest.raises(ValueError,match="unregistered"):
        c.make_head(None,"tied", [0],_ce)


def _probe(source):
    """Native EBR classes with CPU attention and a synthetic 4x4 problem."""
    import yaml
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0,str(source))
    from models.energy import EnergyReasoner
    from models.losses import LossHead, stablemax_cross_entropy as ce
    from experiments.normalized import c8_train as c

    cfg = yaml.safe_load((source/"config/arch/ebr.yaml").read_text())
    loss_cfg = cfg.pop("loss")
    cfg.update(seq_len=16,vocab_size=6,board_height=4,board_width=4,hidden_size=16,num_heads=2,
               energy_cell_activation="softplus",explore_k=1,energy_compile=False,
               descent_wrapper_compile=False,training_noise_scale=.4,convergence_threshold=.75,
               halt_max_steps=6)
    for dtype,backend,rope in (("float32","math","broadcast"),("bfloat16","fused","fused")):
        cfg.update(forward_dtype=dtype,attn_backend=backend,attn_nograd_backend=backend,rope_impl=rope)
        for arm in c.ARMS:
            torch.random.default_generator.manual_seed(17)
            batch = dict(inputs=torch.randint(1,5,(64,16)),labels=torch.randint(1,6,(64,16)),
                         puzzle_identifiers=torch.arange(64))
            head = LossHead(EnergyReasoner(cfg),**loss_cfg)
            before = dict(head.named_parameters())
            initial = c.digest(head.state_dict())
            step = [5000]
            c.make_head(head,arm,step,ce)
            current = dict(head.named_parameters())
            assert all(current[name] is p for name,p in before.items())
            assert set(before) == set(c.c8_energy.native(head.state_dict(),"a"))
            assert c.digest(c.c8_energy.native(head.state_dict(),"a"))==initial
            assert len(current)==(19 if arm.startswith("split") else 15)
            carry = head.initial_carry(batch)
            for i in range(2):
                carry,loss,metrics,out,_ = head(carry=carry,batch=batch,return_keys=["logits"])
                assert c.c8_pairs.check(carry)
                assert not head.model._forward_hooks and not out["logits"].requires_grad
                assert not torch.equal(carry.inner_carry.z[:32],carry.inner_carry.z[32:])
                expected = metrics["lm_loss"]+.5*metrics["convergence_loss"]+metrics["aux_loss"]
                torch.testing.assert_close(loss,expected+metrics["c8_delta_loss"])
                assert (float(metrics["c8_delta_loss"])<0)==(arm.endswith("pair") and i==0)
                assert metrics["c8_grad_a_loss"].item()+metrics["c8_grad_b_loss"].item()==pytest.approx(64.)
                grads = torch.autograd.grad(loss/64,list(current.values()))
                assert all(g.isfinite().all() for g in grads)
                selected = [g for name,g in zip(current,grads)
                            if name.endswith(("o_proj.weight","down_proj.weight",".other"))]
                assert len(selected)==(8 if arm.startswith("split") else 4)
                assert all(g.norm()>0 for g in selected)
                # Prove the closure reads its mutable step and uses the carried
                # labels, including rows that ignore the next incoming batch.
                step[0] = 100
                batch = {**batch,"labels":batch["labels"].roll(1,0)}
            assert c.digest(c.c8_energy.native(head.state_dict(),"a"))==initial
            print(dtype,arm,"two segments verified",len(selected),"projection gradients")


@pytest.mark.skipif(not os.environ.get("PH_C8_EBR"), reason="requires staged EBR source")
def test_upstream_cpu_forward_and_backward():
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                    str(Path(os.environ["PH_C8_EBR"]).resolve())],
                   check=True, env={**os.environ,"OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""})


if __name__ == "__main__":
    _probe(Path(sys.argv[1]))
