"""Small CPU rollouts on synthetic tokens. No training or benchmark puzzles."""
import torch
import pytest

from . import c10_roll as c


B = c.BATCH
DRAW = 86000001


class Model:
    def __init__(self, adapted=False):
        self.adapted = adapted

    def input_embeddings(self, tokens):
        assert not self.adapted
        return torch.nn.functional.one_hot(tokens.long(), 16).float()

    def decode(self, z):
        assert not self.adapted
        return z[..., :6]


class Codes:
    def __call__(self, x, ids):
        assert ids.dtype == torch.long and ids.shape == (4*B,)
        # Distinguish every code and every input in the packed tensors.
        gate = 1 + ids.float() + x[:, 0].float()/32.
        return gate[:, None, None].expand(-1,4,4)


class Ops:
    def __init__(self, still=False):
        self.noise = []
        self.gates = []
        self.still = still

    @staticmethod
    def fresh(model, x):
        assert not model.adapted
        return torch.randn_like(x)

    def step(self, model, z, x, eps):
        assert x.size(1) == z.size(1) + int(model.adapted)
        g = x[:, -1, 0] if model.adapted else z.new_zeros(len(z))
        self.noise.append(eps)
        self.gates.append(g.clone())
        if self.still:
            return z
        return .8*z + eps + .01*x[:, :z.shape[1]] + .1*g[:, None, None]

    @staticmethod
    def energy(model, z, x):
        assert not model.adapted and x.shape == z.shape
        return (z + x).sum((1,2))


def tokens():
    return (torch.arange(B*5, dtype=torch.int32) % 6).reshape(B, 5)


def reference():
    ops, base = Ops(), Model()
    state, bank = c.mix_roll.prefix(ops, base, tokens(), DRAW, 1)
    return ops, state, bank, torch.get_rng_state()


def simulate(policy="mixed", other=None, still=False):
    ops = Ops(still)
    bank, info = c.run(ops, Model(), Model(True), Codes(), tokens(), DRAW, policy, other)
    return ops, bank, info, torch.get_rng_state()


def gates(ops):
    # Independently decode 0,2 | 1,3, for both the 30 and 12 step packing.
    steps = ops.gates[:30] + [torch.cat(ops.gates[j:j+2]) for j in range(30,54,2)]
    return torch.stack(steps).reshape(42,4,B).transpose(1,2)[:, :, [0,2,1,3]]


def test_native_trace_reads_true_clocks_and_consumes_only_native_stream():
    nominal, _, original, rng = reference()
    ops, base = Ops(), Model()
    trace = c.native_trace(ops, base, tokens(), DRAW)
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(ops.noise) == 54 and all(torch.equal(x, y) for x,y in zip(nominal.noise, ops.noise))
    assert tuple(trace) == (7,21,42) and torch.equal(trace[42], original.y)
    assert all(v.shape == (B,4,5) and v.dtype == torch.uint8 for v in trace.values())
    # Independently integrate the first 21 steps in canonical eight-lane
    # packing, then keep the two rightmost pairs in decoded order.
    full = c.a.begin(ops, base, tokens(), DRAW, 8)
    c.a.reset(full.z.device, DRAW+1)
    z = full.z
    for t in range(1,22):
        z = ops.step(base,z,full.x,c.a.noise(full,z,2,None))
        if t in (7,21):
            decoded = base.decode(z).argmax(-1).byte().reshape(8,B,5)
            assert torch.equal(trace[t], decoded[[2,6,3,7]].transpose(0,1))
    with pytest.raises(ValueError,match="native trace"):
        c.native_trace(ops,base,tokens()[:-1],DRAW)


@pytest.mark.parametrize("policy", c.POLICIES)
def test_all_policies_use_identical_noise_and_native_terminal_energy(policy):
    nominal, _, original, rng = reference()
    ops, result, info, final_rng = simulate(policy)
    assert torch.equal(rng, final_rng)
    assert len(ops.noise) == 54 and sum(map(len,ops.noise)) == B*4*42
    assert all(torch.equal(x, y) for x,y in zip(nominal.noise, ops.noise))
    assert result.e.shape == (B,4) and result.y.shape == (B,4,5)
    assert bool(info) == (policy in ("guard", "random"))
    if policy == "off":
        assert torch.equal(result.e, original.e) and torch.equal(result.y, original.y)
        assert not gates(ops).any()


def test_code_identity_survives_tail_split_and_context_shuffle():
    x = tokens()
    ops, mixed, _, _ = simulate()
    expected = 1 + x[:, :1].float()/32 + torch.arange(4)[None]
    assert torch.equal(gates(ops), expected.expand(42,-1,-1))
    shuffled = x.roll(1,0)
    other, _, _, _ = simulate(other=shuffled)
    assert torch.equal(gates(other), expected.roll(1,0).expand(42,-1,-1))
    for k in range(4):
        again, homogeneous, _, _ = simulate("repeat"+str(k))
        assert torch.equal(gates(again), expected[:,k:k+1].expand(42,-1,4))
        assert torch.equal(mixed.y[:,k], homogeneous.y[:,k])
        assert torch.equal(mixed.e[:,k], homogeneous.e[:,k])


@pytest.mark.parametrize("policy", ["guard", "random"])
def test_active_masks_preserve_protected_trajectory_and_retain_noise(policy):
    _, _, original, _ = reference()
    ops, bank, info, _ = simulate(policy)
    assert set(info)=={"mask7","signal7","mask21","signal21"}
    active = torch.ones(B,4,dtype=torch.bool)
    if policy=="random":
        private = torch.Generator().manual_seed(DRAW+1000000000)
        priorities = torch.rand(2,B,4,generator=private)
    history = gates(ops)
    assert not history[:7].any()
    for i, (start, end) in enumerate(((7,21),(21,42))):
        mask, signal = info["mask"+str(start)], info["signal"+str(start)]
        assert mask.shape == signal.shape == (B,4) and mask.dtype == torch.bool
        assert torch.isfinite(signal).all() and (signal >= 0.).all()
        if policy == "random":
            assert torch.equal(signal, priorities[i])
        drop = signal.masked_fill(~active, torch.inf).argmin(-1)
        active[torch.arange(B),drop] = False
        assert torch.equal(mask, active)
        assert torch.equal(history[start:end] != 0, mask.expand(end-start,-1,-1))
    never = ~info["mask7"]
    assert torch.equal(bank.y[never],original.y[never])
    assert torch.equal(bank.e[never],original.e[never])


def test_movement_and_stable_decoded_ties():
    x = torch.ones(4*B, 3, 5,dtype=torch.bfloat16)
    z = x*torch.tensor([1.,3.,2.,4.]).repeat_interleave(B)[:,None,None]
    torch.testing.assert_close(c._movement(x,z),torch.arange(4,dtype=torch.float32).expand(B,4))
    _,_,info,_ = simulate("guard", still=True)
    assert not info["signal7"].any() and not info["signal21"].any()
    assert info["mask7"].tolist() == [[False,True,True,True]]*B
    assert info["mask21"].tolist() == [[False,False,True,True]]*B


def test_delayed_starts_after_seven_native_steps():
    always = gates(simulate()[0])
    delayed = gates(simulate("delayed")[0])
    assert not delayed[:7].any() and torch.equal(delayed[7:],always[7:])


def test_invalid_rollouts():
    for x, policy in ((tokens()[:-1],"guard"),(tokens().float(),"off"),(tokens(),"repeat4")):
        with pytest.raises(ValueError,match="invalid C10"):
            c.run(Ops(), Model(), Model(True), Codes(), x, DRAW, policy)
    with pytest.raises(ValueError,match="invalid C10"):
        simulate(other=tokens()[:,:1])


def _ebr_probe(source):
    """Use upstream EBR layers with synthetic 4×4 inputs and random weights."""
    import copy
    import sys
    import yaml
    from models.energy import EnergyReasoner

    class Native:
        def fresh(self, base, x):
            return base.fresh_states(tuple(x.shape), x)

        def step(self, base, z, x, eps):
            return base.level(z, x, base.cos_sin(), noise=eps)

        def energy(self, base, z, x):
            level = base.level
            return level.energy(level.normalize_descent_state(z), x, base.cos_sin()).float()

    cfg = yaml.safe_load((source/"config/arch/ebr.yaml").read_text())
    cfg.pop("loss")
    cfg.update(seq_len=16,vocab_size=6,board_height=4,board_width=4,hidden_size=16,num_heads=2,
               energy_cell_activation="softplus",explore_k=1,energy_compile=False,
               descent_wrapper_compile=False,training_noise_scale=.4,convergence_threshold=.75,
               halt_max_steps=6)
    ops = Native()
    torch.set_num_threads(1)
    for dtype,backend,rope in (("float32","math","broadcast"),("bfloat16","fused","fused")):
        cfg.update(forward_dtype=dtype,attn_backend=backend,attn_nograd_backend=backend,rope_impl=rope)
        torch.random.default_generator.manual_seed(1017)
        x = torch.randint(1,5,(B,16),dtype=torch.int32)
        base = EnergyReasoner(cfg).inner.eval().requires_grad_(False)
        gen = c.c10_model.Generator("slots",hidden=16,shape=(4,4),rank=4).eval()
        alt = c.c10_model.install(copy.deepcopy(base),gen,training=False).eval().requires_grad_(False)
        with torch.no_grad():
            _, native = c.mix_roll.prefix(ops,base,x,DRAW,1)
        trace = c.native_trace(ops,base,x,DRAW)
        assert torch.equal(trace[42],native.y)
        off, _ = c.run(ops,base,alt,gen,x,DRAW,"off")
        assert torch.equal(native.e,off.e) and torch.equal(native.y,off.y)
        guarded, info = c.run(ops,base,alt,gen,x,DRAW,"guard")
        never = ~info["mask7"]
        assert torch.equal(native.e[never],guarded.e[never])
        assert torch.equal(native.y[never],guarded.y[never])
        mixed, _ = c.run(ops,base,alt,gen,x,DRAW,"mixed")
        assert not torch.equal(native.e,mixed.e)
        for k in range(4):
            single, _ = c.run(ops,base,alt,gen,x,DRAW,"repeat"+str(k))
            assert torch.equal(mixed.e[:,k],single.e[:,k])
            assert torch.equal(mixed.y[:,k],single.y[:,k])
        print(dtype, "native, guard and all four role assignments verified", file=sys.stdout)


def test_native_cpu_parity():
    import os
    from pathlib import Path
    import subprocess
    import sys
    if not os.environ.get("PH_C8_EBR"):
        pytest.skip("requires staged EBR source")
    root = Path(__file__).resolve().parents[2]
    source = str(Path(os.environ["PH_C8_EBR"]).resolve())
    subprocess.run([sys.executable,"-B","-m","experiments.normalized.test_c10_roll",source],
                   check=True,cwd=root,env={**os.environ,"PYTHONPATH":source,
                                            "OMP_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""})


if __name__ == "__main__":
    from pathlib import Path
    import sys
    _ebr_probe(Path(sys.argv[1]))
