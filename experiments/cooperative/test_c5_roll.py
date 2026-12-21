"""C5 solver isolation, common noise and exact native replay on synthetic tensors."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from . import c5_roll as c5, rollout
from .c5_model import EnergyHead, Writer


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_embeddings = nn.Embedding(6,12)
        self.decode = nn.Linear(12,6)
        self.level = nn.Module()
        self.level.energy = nn.Module()
        self.level.energy.energy_head = nn.Linear(12,1)
        self.calls = []
        self.requires_grad_(False).eval()

    def wrap(self):
        energy = self.level.energy
        energy.energy_head = EnergyHead(energy.energy_head,12)
        return energy.energy_head


def _step(base,z,x,eps):
    graded = torch.is_grad_enabled()
    head = base.level.energy.energy_head
    with torch.enable_grad():
        v = .98*z + eps
        if not v.requires_grad:
            v.requires_grad_()
        e = head((v+x).tanh())
        grad, = torch.autograd.grad(e.sum(),v,create_graph=graded)
        result = v-.1*grad
    # Introduce a deliberate forward discrepancy in the derivative implementation.
    # Such a discrepancy must not be propagated into the next step.
    base.calls.append((graded,getattr(head,"coeff",None) is not None,eps,result.detach()))
    return result+.051 if graded else result.detach()


@pytest.fixture
def case(monkeypatch):
    torch.manual_seed(77)
    monkeypatch.setattr(rollout,"_ops",lambda:(
        lambda m,x:torch.randn_like(x),_step,lambda z,i:z.log_softmax(i)))
    return Toy(),torch.randint(1,5,(2,9))


def same(a,b):
    for key in ("first","intermediate","z","logp","grid"):
        assert torch.equal(getattr(a,key),getattr(b,key)),key


def test_native_worker_without_wrapper_and_observation_schedule(case):
    base,x = case
    pre = c5.prefix(base,x,170)
    assert pre.draw == 170 and len(pre.args)==4 and len(base.calls)==6
    assert not any(t.requires_grad for t in pre.args)
    emb,lag,z,own = pre.args
    assert torch.equal(emb,base.input_embeddings(x))
    assert torch.equal(lag,base.calls[3][-1]) and torch.equal(z,base.calls[5][-1])
    assert emb.shape == lag.shape == z.shape == (2,9,12) and own.shape == (2,9,3,6)
    def logp(t):
        return base.decode(base.calls[t-1][-1]).double().log_softmax(-1).float()
    assert torch.equal(own,torch.stack([logp(t).exp() for t in (2,4,6)],-2))
    plain = c5.suffix(base,pre,None)
    assert len(base.calls)==42 and not hasattr(base.level.energy.energy_head,"coeff")
    assert torch.equal(plain.first,base.calls[6][-1])
    assert torch.equal(plain.intermediate,logp(30)) and torch.equal(plain.logp,logp(42))
    assert plain.grid.shape == (2,9) and plain.grid.dtype == torch.uint8
    assert torch.equal(plain.grid,base.decode(plain.z).argmax(-1))
    for start,stop,seed in ((0,6,177),(6,42,178)):
        gen = torch.Generator().manual_seed(seed)
        for _,_,eps,_ in base.calls[start:stop]:
            assert torch.equal(eps,.4*torch.randn(z.shape,generator=gen))
    with pytest.raises(ValueError,match="wrapped"):
        c5.suffix(base,pre,torch.zeros(2,9,8))
    head = base.wrap()
    wrapped = c5.prefix(base,x,170)
    same(plain,c5.suffix(base,wrapped,None))
    with torch.no_grad():
        same(plain,c5.suffix(base,wrapped,torch.zeros(2,9,8)))
    assert head.coeff is None


def test_projection_and_coefficients_receive_terminal_gradient(case):
    base,x = case
    head = base.wrap()
    base.level.train()
    pre = c5.prefix(base,x,140)
    writer = Writer(12,6,(3,3))
    donors = torch.randn(2,7,9,3,6).softmax(-1).half()
    coeff = writer(*pre.args,donors,"full")
    out = c5.suffix(base,pre,coeff)
    assert head.coeff is None and out.intermediate.requires_grad and out.logp.requires_grad
    assert not out.first.requires_grad and not out.z.requires_grad
    assert len(base.calls)==6+2*36
    for i,(real,local) in enumerate(zip(base.calls[6::2],base.calls[7::2],strict=True),7):
        assert not real[0] and local[0]
        assert real[1] == local[1] == (7<=i<=30)
        assert torch.equal(real[2],local[2])
    grads = torch.autograd.grad(out.logp[...,1].mean(),(coeff,head.projection.weight,writer.history.weight))
    assert all(g.isfinite().all() and g.norm()>0 for g in grads)
    assert not any(p.requires_grad for p in head.native.parameters())
    with torch.no_grad():
        expected = c5.suffix(base.eval(),pre,coeff)
    same(out,expected)
    for real,other in zip(base.calls[6:78:2],base.calls[78:],strict=True):
        assert torch.equal(real[-1],other[-1])


def test_noise_pairing_and_projection_only_gradient(case):
    base,x = case
    head = base.wrap()
    base.level.train()
    pre = c5.prefix(base,x,91)
    coeff = torch.randn(2,9,8)
    native = c5.suffix(base,pre,None,noise=0)
    noise = [v[2] for v in base.calls[-36:]]
    torch.rand(27)
    result = c5.suffix(base,pre,coeff,noise=0)
    assert all(torch.equal(a,b[2]) for a,b in zip(noise,base.calls[-72::2],strict=True))
    assert not torch.equal(result.first,native.first)
    grad, = torch.autograd.grad(result.intermediate[...,1].mean(),head.projection.weight)
    assert grad.isfinite().all() and grad.norm()>0
    with torch.no_grad():
        assert not torch.equal(result.z,c5.suffix(base,pre,coeff,noise=1).z)
        same(result,c5.suffix(base,pre,coeff,noise=0))
        same(native,c5.suffix(base,pre,None,noise=0))


def test_clear_active_coefficients_on_failure(case,monkeypatch):
    base,x = case
    head = base.wrap()
    pre = c5.prefix(base,x,17)
    base.level.train()
    coeff = nn.Parameter(torch.randn(2,9,8))
    def crash(*args):
        assert torch.equal(head.coeff,coeff)
        raise RuntimeError("interrupted descent")
    monkeypatch.setattr(rollout,"_advance",crash)
    with pytest.raises(RuntimeError,match="interrupted descent"):
        c5.suffix(base,pre,coeff)
    assert head.coeff is None and "coeff" not in dict(head.named_parameters())


def test_guard_stale_state_trainable_scope_and_replay_mode(case):
    base,x = case
    head = base.wrap()
    coeff = torch.randn(2,9,8)
    pre = c5.prefix(base,x,17)
    head.coeff = coeff
    with pytest.raises(ValueError,match="preexisting"):
        c5.prefix(base,x,17)
    with pytest.raises(ValueError,match="preexisting"):
        c5.suffix(base,pre,None)
    assert head.coeff is coeff
    head.coeff = None
    with pytest.raises(ValueError,match="training mode"):
        c5.suffix(base,pre,coeff)
    with pytest.raises(ValueError,match="coefficients"):
        c5.suffix(base,pre,coeff[:,:,:7])
    head.native.requires_grad_(True)
    with pytest.raises(ValueError,match="freeze"):
        c5.suffix(base,pre,None)


def test_flat_imports_and_pinned_ebr_with_random_inputs(tmp_path):
    here = Path(__file__).resolve().parent
    stage = Path(os.environ.get("MAZE_SOLVER_INPUTS",here.parents[2]/"ph-energy/normalized/inputs"))
    vendor = Path(os.environ.get("MAZE_SOLVER_VENDOR",stage.parent/"vendor"))
    if not (stage/"ebr/models/energy.py").is_file():
        pytest.skip("pinned EBR sources unavailable")
    paths = (stage/"ebr",vendor,here,here.parent/"paired_generation",here.parent/"conditional_paths")
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    subprocess.run([sys.executable,"-B","-c","""
import torch, c5_roll, c5_model, rollout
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
torch.manual_seed(512)
base = EnergyReasoner(arch).inner.requires_grad_(False).eval()
x = torch.randint(1,5,(2,16))
pre = c5_roll.prefix(base,x,17)
native = c5_roll.suffix(base,pre,None)
head = c5_model.EnergyHead(base.level.energy.energy_head,8)
base.level.energy.energy_head = head
head.gain = .005
base.level.train()
writer = c5_model.Writer(8,6,(4,4))
p = torch.randn(2,7,16,3,6).softmax(-1).half()
coeff = writer(*pre.args,p,'full')
try:
    c5_roll.suffix(base,pre,coeff)
except ValueError as exc:
    assert "prime EBR" in str(exc)
else:
    raise AssertionError("unprimed attention would change the noise stream")
prime_attention_self_test(base)
out = c5_roll.suffix(base,pre,coeff)
assert head.coeff is None
grads = torch.autograd.grad(out.logp[...,1].mean(),(coeff,head.projection.weight,writer.history.weight))
assert all(g.isfinite().all() and g.norm()>0 for g in grads)
with torch.no_grad():
    actual = c5_roll.suffix(base.eval(),pre,coeff)
    assert all(torch.equal(getattr(out,k),getattr(actual,k))
               for k in ('grid','logp','first','intermediate','z'))
    assert torch.equal(native.z,c5_roll.suffix(base,pre,None).z)
"""],env=env,cwd=tmp_path,check=True)
