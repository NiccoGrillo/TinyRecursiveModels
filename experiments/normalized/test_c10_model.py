"""C10 structural, derivative and matched-trajectory tests. No optimizer or real mazes."""
import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def test_factorial_codes_include_spatial_information_and_match_parameters():
    from . import c10_model as c
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(302)
        a = torch.randint(1, 5, (1, 900)).expand(4, -1)
        b = a.flip(1)  # Identical symbol counts.
        ids = torch.arange(4)
        initial = None
        assert c.ARMS == ("static", "board", "codes", "slots")
        for arm in c.ARMS:
            torch.random.default_generator.manual_seed(87)
            gen = c.Generator(arm)
            assert sum(p.numel() for p in gen.parameters()) == 46976
            if initial is None:
                initial = gen.state_dict()
            assert initial.keys() == gen.state_dict().keys()
            assert all(torch.equal(prior, gen.state_dict()[k]) for k, prior in initial.items())
            with torch.autocast("cpu", dtype=torch.bfloat16):
                first = gen(a, ids)
                second = gen(b, ids)
            assert first.shape == (4, 4, 16) and first.dtype == torch.float32
            torch.testing.assert_close(first.square().mean(-1), torch.ones(4, 4))
            assert torch.equal(first.bfloat16(), second.bfloat16()) == (arm in ("static", "codes"))
            if arm in ("codes", "slots"):
                signs = first[:, 0].sign()
                assert torch.equal(signs @ signs.T, 16 * torch.eye(4))
                assert torch.equal(first.sign(), signs[:, None].expand(-1, 4, -1))
                assert (signs == 1).all(0).sum() == 4
            else:
                torch.testing.assert_close(first, first[:1].expand_as(first))
                assert first.min() > 0
            # The slot meaning is independent of its row order in a batch.
            torch.testing.assert_close(gen(a.flip(0), ids.flip(0)), first.flip(0))


def test_pack_precision_shape_padding_and_gate_gradients():
    from . import c10_model as c
    x = torch.randn(4, 8, 64).bfloat16()
    gates = torch.randn(4, 4, 4, requires_grad=True)
    packed = c.pack(x, gates)
    assert packed.shape == (4, 9, 64) and packed.dtype == x.dtype
    assert torch.equal(packed[:, :-1], x)
    assert torch.equal(packed[:, -1, :16], gates.flatten(1).bfloat16())
    assert not packed[:, -1, 16:].count_nonzero()
    assert torch.equal(torch.autograd.grad(packed.sum(), gates)[0], torch.ones_like(gates))
    for bad in (torch.zeros(3,4,4), torch.zeros(4,3,4), torch.zeros(4,4,17), gates.long()):
        with pytest.raises(ValueError):
            c.pack(x, bad)


def test_arms_and_dimension_guards():
    from . import c10_model as c
    for options in (dict(arm="invalid"), dict(arm="slots", rank=2), dict(arm="codes", hidden=32)):
        with pytest.raises(ValueError):
            c.Generator(**options)
    gen = c.Generator("slots")
    ids = torch.arange(4)
    tokens = torch.zeros(4, 900, dtype=torch.int32)
    for x, ix in ((tokens.float(),ids), (tokens,ids.float()), (tokens[:,:800],ids), (tokens,ids[:2])):
        with pytest.raises(ValueError):
            gen(x, ix)


def test_low_rank_nonzero_and_zero_code_effects():
    from . import c10_model as c
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(94)
        gen = c.Generator("slots")
        u = torch.randn(8, 110, gen.hidden).bfloat16()
        gates = gen(torch.randint(0, 6, (8, 900)), torch.arange(8) % 4)
        for i, transform in enumerate(gen.residuals):
            g = gates[:, i].bfloat16().clone()
            g[:4] = 0
            v = transform(u, g)
            assert torch.equal(v[:4], u[:4])
            delta = (v[4:] - u[4:]).float()
            assert .09 < delta.square().mean().sqrt() < .16
            assert (delta != 0).float().mean() > .9


def _probe(source):
    """Run the actual release classes on synthetic CPU inputs in both precisions."""
    import yaml
    from unittest.mock import patch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(source))
    from models.energy import EnergyReasoner
    from models.losses import LossHead
    from experiments.normalized import c10_model as c
    cfg = yaml.safe_load((source/"config/arch/ebr.yaml").read_text())
    loss_cfg = cfg.pop("loss")
    cfg.update(seq_len=16,vocab_size=6,board_height=4,board_width=4,hidden_size=16,num_heads=2,
               energy_cell_activation="softplus",explore_k=1,energy_compile=False,
               descent_wrapper_compile=False,training_noise_scale=.4,convergence_threshold=.75,
               halt_max_steps=6)
    for dtype, backend, rope in (("float32","math","broadcast"),("bfloat16","fused","fused")):
        cfg.update(forward_dtype=dtype,attn_backend=backend,attn_nograd_backend=backend,rope_impl=rope)
        torch.random.default_generator.manual_seed(714)
        native = LossHead(EnergyReasoner(cfg),**loss_cfg).eval()
        base = native.model.inner
        batch = dict(inputs=torch.randint(1,5,(8,16),dtype=torch.int32),
                     labels=torch.randint(1,6,(8,16)),puzzle_identifiers=torch.arange(8))
        x = base.input_embeddings(batch["inputs"]).detach()
        z = base.fresh_states(tuple(x.shape),x)
        for arm in c.ARMS:
            print("CPU integration", dtype, arm, flush=True)
            # Deployment has exactly the same fifteen native parameters plus
            # the generator. No closure-captured gate or duplicate submodule.
            aux = copy.deepcopy(base)
            before = dict(aux.named_parameters())
            gen = c.Generator(arm, hidden=16,shape=(4,4),rank=4)
            assert c.install(aux, gen) is aux
            assert torch.equal(aux.input_embeddings(batch["inputs"]), x)
            actual = dict(aux.named_parameters())
            assert len(before)==15 and all(actual[k] is p for k,p in before.items())
            added = {"level.energy.generator."+k for k in gen.state_dict()}
            assert set(before) | added == set(aux.state_dict()) == set(actual)
            assert sum(m is gen for _, m in aux.named_modules(remove_duplicate=False)) == 1
            try:
                c.install(aux,gen)
                raise AssertionError("installed twice")
            except ValueError:
                pass
            # Keep half the rows exactly native, through several repeated
            # mixed-role calls with identical latent starts and innovations.
            ids = torch.arange(8) % 4
            gates = gen(batch["inputs"],ids).detach()
            gates[:4] = 0
            packed = c.pack(x,gates)
            a, b = z, z
            for _ in range(3):
                noise = .4*torch.randn_like(a)
                a = base.level(a,x,base.cos_sin(),noise=noise)
                b = aux.level(b,packed,aux.cos_sin(),noise=noise)
                assert torch.equal(a[:4], b[:4]) and not torch.equal(a[4:], b[4:])
                assert torch.equal(base.level.energy(a,x,base.cos_sin())[:4],
                                   aux.level.energy(b,packed,aux.cos_sin())[:4])

            # The native verifier probes batches of two, even though its
            # caller packs full batches. Exercise its functional gradient
            # (without building any GPU or platform-specific binaries).
            with patch.object(torch, "compile", side_effect=lambda f,**kwargs:f):
                grad_fn=aux.level._build_compiled_energy_grad()
            aux.level._verify_compiled_energy_grad(grad_fn,z,packed.roll(4,0),aux.cos_sin())

            # Real native sampling, resets, convergence and seven graded
            # steps. All adapter gradients travel through dE/dz.
            train = copy.deepcopy(native).train()
            inner = train.model.inner
            c.install(inner, gen, training=True)
            seen = []
            gen.register_forward_pre_hook(lambda module,args: seen.append((args[0].clone(),args[1].clone())))
            carry = train.initial_carry(batch)
            for i in range(2):
                incoming = dict(batch,inputs=batch["inputs"].roll(i,0))
                if i:
                    carry.halted[:4] = False
                    carry.halted[4:] = True
                carry,loss,_,_,_ = train(carry=carry,batch=incoming,return_keys=[])
                assert len(seen)==i+1
                assert torch.equal(seen[-1][0],carry.current_data["inputs"])
                assert torch.equal(seen[-1][1],ids)
                grads = torch.autograd.grad(loss/8,tuple(gen.parameters()))
                for (name,_),g in zip(gen.named_parameters(),grads,strict=True):
                    assert g.isfinite().all() and g.norm()>0, (arm,dtype,name)
                assert all(p.grad is None for p in inner.parameters())


@pytest.mark.skipif(not os.environ.get("PH_C8_EBR"), reason="requires staged EBR source")
def test_upstream_cpu_forward_and_backward():
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                    str(Path(os.environ["PH_C8_EBR"]).resolve())],
                   check=True, env={**os.environ,"OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""})


if __name__ == "__main__":
    _probe(Path(sys.argv[1]))
