"""Check native independent training semantics with synthetic CPU inputs. No optimizer."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

def test_identities():
    from . import c9_train as c
    assert [c.settings(k) for k in c.ARMS] == [
        (True,17,810017),(True,53,810053),(True,107,810107),(False,17,810017)]
    with pytest.raises(ValueError):
        c.settings("tied107")


def test_only_count_halted_rows():
    from . import c9_train as c
    counts=c.RoleCounts()
    halted = torch.zeros(64,dtype=torch.bool)
    halted[[1,2,34]] = True
    labels = torch.ones(64,3,dtype=torch.long)
    pred = labels.clone()
    pred[1,2] = 0
    carry = SimpleNamespace(halted=halted,current_data={"labels":labels})
    for i in range(2):
        counts(None,(),(carry,{"logits":torch.nn.functional.one_hot(pred,6).float()}))
    assert counts.take(2)==dict(step=2,window=2,halted=[4,2],solved=[2,2])
    with pytest.raises(ValueError):
        counts.take(3)


def _probe(source):
    """Native EBR classes with CPU attention and a synthetic 4x4 problem."""
    import yaml
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0,str(source))
    from models.energy import EnergyReasoner
    from models.losses import LossHead
    from experiments.normalized import c9_train as c

    cfg = yaml.safe_load((source/"config/arch/ebr.yaml").read_text())
    loss_cfg = cfg.pop("loss")
    cfg.update(seq_len=16,vocab_size=6,board_height=4,board_width=4,hidden_size=16,num_heads=2,
               energy_cell_activation="softplus",explore_k=1,energy_compile=False,
               descent_wrapper_compile=False,training_noise_scale=.4,convergence_threshold=.75,
               halt_max_steps=6)
    for dtype,backend,rope in (("float32","math","broadcast"),("bfloat16","fused","fused")):
        cfg.update(forward_dtype=dtype,attn_backend=backend,attn_nograd_backend=backend,rope_impl=rope)
        for arm in c.ARMS:
            split, seed, other = c.settings(arm)
            torch.random.default_generator.manual_seed(seed)
            batch = dict(inputs=torch.randint(1,5,(64,16)),labels=torch.randint(1,6,(64,16)),
                         puzzle_identifiers=torch.arange(64))
            head = LossHead(EnergyReasoner(cfg),**loss_cfg)
            before = dict(head.named_parameters())
            initial = c.digest(head.state_dict())
            rng=torch.random.get_rng_state()
            c.c8_energy.install(head,split,other)
            assert torch.equal(torch.random.get_rng_state(),rng)
            observer=c.RoleCounts()
            head.model.register_forward_hook(observer)
            current = dict(head.named_parameters())
            assert all(current[name] is p for name,p in before.items())
            assert set(before) == set(c.c8_energy.native(head.state_dict(),"a"))
            assert c.digest(c.c8_energy.native(head.state_dict(),"a"))==initial
            assert len(current)==(19 if arm.startswith("split") else 15)
            carry = head.initial_carry(batch)
            for i in range(2):
                carry,loss,metrics,out,_ = head(carry=carry,batch=batch,return_keys=["logits"])
                if i==0:
                    assert torch.equal(carry.current_data["labels"],batch["labels"])
                assert not torch.equal(carry.current_data["puzzle_identifiers"][:32],carry.current_data["puzzle_identifiers"][32:])
                assert not out["logits"].requires_grad
                assert not any(k.startswith("c8_") for k in metrics)
                block=observer.take(i+1)
                assert sum(block['halted'])==int(carry.halted.sum())
                assert sum(block['solved'])==int((carry.halted & (out['logits'].argmax(-1)==carry.current_data["labels"]).all(-1)).sum())
                assert not torch.equal(carry.inner_carry.z[:32],carry.inner_carry.z[32:])
                expected = metrics["lm_loss"]+.5*metrics["convergence_loss"]+metrics["aux_loss"]
                torch.testing.assert_close(loss,expected)
                grads = torch.autograd.grad(loss/64,list(current.values()))
                assert all(g.isfinite().all() for g in grads)
                selected = [g for name,g in zip(current,grads)
                            if name.endswith(("o_proj.weight","down_proj.weight",".other"))]
                assert len(selected)==(8 if arm.startswith("split") else 4)
                assert all(g.norm()>0 for g in selected)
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
