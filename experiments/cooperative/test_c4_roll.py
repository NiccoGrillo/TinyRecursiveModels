"""Synthetic-only tests of C4 noise replay, lane independence and writer gradients."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from . import c4_roll as c4, rollout as r
from .test_rollout import fixture


def setup_case(monkeypatch):
    base,_,x,p = fixture(monkeypatch)
    base.requires_grad_(False).eval()
    return base,x,p


def check_same(a,b):
    for k in ("z","grid","logp","intermediate","support","rms"):
        assert torch.equal(getattr(a,k),getattr(b,k)),k


def test_same_first_read_and_single_write_as_c3(monkeypatch):
    base,x,p = setup_case(monkeypatch)
    p.requires_grad_()
    field = torch.randn(2,4,16,16)
    seen = []
    def controller(*args):
        seen.append(args)
        return field if args[-1] == 0 else torch.zeros_like(field)
    expected = r.deploy(base,controller,x,p,101,"linked")
    old_noise,state = base.eps,torch.get_rng_state()
    base.eps,base.native = [],[]
    start = c4.prefix(base,x,p,101)
    assert start.draw == 101 and len(start.args) == 7 and len(base.native) == 6
    for a,b in zip(start.args,seen[0][:7],strict=True):
        assert torch.equal(a,b) and not a.requires_grad
    actual = c4.suffix(base,start,field)
    assert len(base.native) == 42 and torch.equal(state,torch.get_rng_state())
    assert all(torch.equal(a,b) for a,b in zip(old_noise,base.eps,strict=True))
    for k in ("grid","z","logp"):
        assert torch.equal(getattr(actual,k),getattr(expected,k))
    assert torch.equal(actual.intermediate,expected.intermediate[0])
    assert actual.grid.dtype == torch.uint8 and actual.grid.shape == (2,4,16)
    for t,(ctx,_) in enumerate(base.native,1):
        want = expected.x + r.packed(field) if 7 <= t <= 18 else expected.x
        assert torch.equal(ctx,want)


def test_zero_field_noise_rewind_and_explicit_seed(monkeypatch):
    base,x,p = setup_case(monkeypatch)
    off = r.deploy(base,None,x,None,130,"off")
    start = c4.prefix(base,x,p,130)
    zero = torch.zeros_like(start.args[2])
    first = c4.suffix(base,start,zero)
    assert torch.equal(off.z,first.z) and torch.equal(off.logp,first.logp)
    assert torch.equal(off.grid,first.grid) and torch.equal(off.intermediate[0],first.intermediate)
    assert not first.support.any() and not first.rms.any()
    torch.rand(100)
    check_same(first,c4.suffix(base,start,zero,noise=138))
    another = c4.suffix(base,start,zero,noise=0)
    assert not torch.equal(another.z,first.z)
    a = [eps.clone() for eps in base.eps[-36:]]
    c4.suffix(base,start,torch.randn_like(zero),noise=0)
    assert all(torch.equal(v,w) for v,w in zip(a,base.eps[-36:],strict=True))
    check_same(another,c4.suffix(base,start,zero,noise=0))


def test_independent_lanes_recompose_six_actions_per_worker(monkeypatch):
    base,x,p = setup_case(monkeypatch)
    start = c4.prefix(base,x,p,67)
    original = [v.clone() for v in start.args]
    fields = torch.randn(6,*start.args[2].shape)
    fields[0].zero_()
    fields[1,:,:,:8].zero_()
    all_out = [c4.suffix(base,start,f) for f in fields]
    chosen = torch.tensor([[0,1,2,3],[4,5,0,2]])
    row = torch.arange(len(x))[:,None]
    lane = torch.arange(4)
    actual = c4.suffix(base,start,fields[chosen,row,lane])
    for k in ("grid","logp","intermediate","support","rms","z"):
        def values(out):
            return r.unpack(out.z) if k == "z" else getattr(out,k)
        expected = torch.stack([values(out) for out in all_out])[chosen,row,lane]
        assert torch.equal(values(actual),expected),k
    assert all(torch.equal(a,b) for a,b in zip(original,start.args,strict=True))


def test_effective_support_and_rms_use_rounded_condition(monkeypatch):
    base,x,p = setup_case(monkeypatch)
    base.bfloat16()
    base.input_embeddings.weight.fill_(1)
    start = c4.prefix(base,x,p,36)
    field = torch.full((2,4,16,16),.0001)
    field[0,1,0] = .5
    field[1,3,:4] = -.25
    out = c4.suffix(base,start,field)
    assert out.support.tolist() == [[0,1,0,0],[0,0,0,4]]
    assert out.rms.tolist() == [[0,.125,0,0],[0,0,0,.125]]
    assert out.rms.dtype == torch.float32 and not out.rms.requires_grad


def test_field_only_gradients_and_native_value_parity(monkeypatch):
    base,x,p = setup_case(monkeypatch)
    base.level.train()
    start = c4.prefix(base,x,p,90)
    field = torch.randn_like(start.args[2],requires_grad=True)
    out = c4.suffix(base,start,field)
    assert out.intermediate.requires_grad and out.logp.requires_grad
    assert not out.z.requires_grad and not out.rms.requires_grad
    early, = torch.autograd.grad(out.intermediate[1,3,:,0].sum(),field,retain_graph=True)
    late, = torch.autograd.grad(out.logp[1,3,:,0].sum(),field)
    for grad in early,late:
        assert grad.isfinite().all() and grad[1,3].norm()>0
        assert not grad[0].any() and not grad[1,:3].any()
    assert all(not w.requires_grad and w.grad is None for w in base.parameters())
    # The toy graded step deliberately perturbs the numerical value. The
    # resulting states must still be identical to deployment in all 36 steps.
    states = base.native[-36:]
    with torch.no_grad():
        check_same(out,c4.suffix(base.eval(),start,field))
    assert all(torch.equal(a[1],b[1]) for a,b in zip(states,base.native[-36:],strict=True))


def test_frozen_scope_and_shapes(monkeypatch):
    base,x,p = setup_case(monkeypatch)
    with pytest.raises(ValueError,match="donor histories"):
        c4.prefix(base,x,p[:,:1],5)
    pre = c4.prefix(base,x,p,5)
    field = torch.zeros_like(pre.args[2],requires_grad=True)
    with pytest.raises(ValueError,match="training mode"):
        c4.suffix(base,pre,field)
    with pytest.raises(ValueError,match="float32 field"):
        c4.suffix(base,pre,field.half())
    base.level.requires_grad_(True)
    with pytest.raises(ValueError,match="frozen"):
        c4.prefix(base,x,p,5)
    with pytest.raises(ValueError,match="frozen"):
        c4.suffix(base,pre,field)


def test_flat_imports_and_real_ebr_frozen_derivative(tmp_path):
    here = Path(__file__).resolve().parent
    stage = Path(os.environ.get("MAZE_SOLVER_INPUTS",here.parents[2]/"ph-energy/normalized/inputs"))
    vendor = Path(os.environ.get("MAZE_SOLVER_VENDOR",stage.parent/"vendor"))
    if not (stage/"ebr/models/energy.py").is_file():
        pytest.skip("pinned EBR sources unavailable")
    paths = (stage/"ebr",vendor,here,here.parent/"paired_generation",here.parent/"conditional_paths")
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    subprocess.run([sys.executable,"-B","-c","""
import torch, c4_roll, rollout
from models.energy import EnergyReasoner
from models.losses import log_stablemax
from utils.config import compose_config
from utils.checkpoint import prime_attention_self_test
cfg,_ = compose_config('train/maze_hard_fast',[])
arch = dict(cfg.arch.__pydantic_extra__)
arch.update(seq_len=16,vocab_size=6,board_height=4,board_width=4,hidden_size=8,num_heads=1,num_layers=1,
            forward_dtype='float32',energy_compile=False,descent_wrapper_compile=False,
            attn_backend='math',attn_nograd_backend='math',rope_impl='broadcast')
def fresh(m,x):
    return m.fresh_states(tuple(x.shape),x)
def step(m,z,x,noise):
    return m.level(z,x,m.cos_sin(),noise=noise)
rollout._ops = lambda:(fresh,step,log_stablemax)
torch.manual_seed(211)
base = EnergyReasoner(arch).inner.requires_grad_(False).eval()
base.level.train()
tokens = torch.randint(1,5,(1,16))
donors = torch.randn(1,4,16,3,6).softmax(-1).half()
pre = c4_roll.prefix(base,tokens,donors,923)
field = torch.randn_like(pre.args[2],requires_grad=True)
try:
    c4_roll.suffix(base,pre,field)
except ValueError as exc:
    assert "prime EBR" in str(exc)
else:
    raise AssertionError("unprimed attention would change the noise stream")
prime_attention_self_test(base)
graded = c4_roll.suffix(base,pre,field)
grad, = torch.autograd.grad(graded.logp[...,1].mean(),field)
assert grad.isfinite().all() and grad.norm() > 0
with torch.no_grad():
    actual = c4_roll.suffix(base.eval(),pre,field)
    assert torch.equal(graded.z,actual.z) and torch.equal(graded.logp,actual.logp)
    assert torch.equal(graded.intermediate,actual.intermediate)
    off = rollout.deploy(base,None,tokens,None,923,'off')
    assert torch.equal(off.z,c4_roll.suffix(base,pre,torch.zeros_like(field)).z)
"""],env=env,cwd=tmp_path,check=True)
