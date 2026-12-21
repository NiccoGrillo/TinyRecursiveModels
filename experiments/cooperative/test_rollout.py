"""Small CPU-only derivative and rollout checks. No fitting or trained parameters."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from experiments.cooperative import rollout as r
from experiments.cooperative.controller import Controller
from experiments.recovery_generator.test_recovery import load as reference


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_embeddings = nn.Embedding(6,16).requires_grad_(False)
        self.decode = nn.Linear(16,6,bias=False).requires_grad_(False)
        self.level = nn.Linear(16,16,bias=False)
        with torch.no_grad():
            self.level.weight.copy_(.95*torch.eye(16))
        self.native = []
        self.eps = []


def fresh(base,x):
    return torch.randn_like(x)


def step(base,z,x,eps=None):
    if eps is None:
        eps = .4*torch.randn_like(z)
    result = base.level(z)+.05*x+.2*eps
    if torch.is_grad_enabled():
        # Deliberately perturb the second-order value. The state propagated
        # through all 42 steps must still match the native implementation.
        return result+.013
    base.native.append((x.detach(),result.detach()))
    base.eps.append(eps.clone())
    return result


def fixture(monkeypatch):
    torch.manual_seed(130)
    base = Toy()
    net = Controller(16,6,(4,4))
    x = torch.randint(0,6,(2,16))
    donors = torch.randn(2,4,16,3,6).softmax(-1).half()
    monkeypatch.setattr(r,"_ops",lambda:(fresh,step,lambda z,i:z.log_softmax(i)))
    return base,net,x,donors


def test_native_recovery_rng_and_off(monkeypatch):
    ref = reference(monkeypatch)
    ref.fresh,ref.step = fresh,step
    ref.embeddings = lambda m,x,k:m.input_embeddings(x).repeat(k,1,1)
    base,net,x,p = fixture(monkeypatch)
    draw = 1717
    first = ref.observe(base,x,draw)
    tail = ref.finish(base,first,None,tape=True)
    rng = torch.get_rng_state()
    baseline = base.eps
    base.native,base.eps = [],[]
    off = r.deploy(base,None,x,None,draw,"off")
    assert len(base.native)==42
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(torch.equal(a,b) for a,b in zip(baseline,base.eps,strict=True))
    assert torch.equal(off.z,tail.tape[-1]) and torch.equal(off.grid,tail.grid)
    assert torch.equal(off.x,first.x) and not any(v.any() for v in off.fields)
    assert all(not v.requires_grad for v in (*off.intermediate,off.logp,off.x,off.z))
    for t,logp in zip((18,30),off.intermediate,strict=True):
        assert torch.equal(logp,ref.logits(base,tail.tape[t-7]))
    seen = []
    def observe(module,args):
        seen.append(args)
        # A controller must never change subsequent solver draws.
        torch.rand(13)
    net.register_forward_pre_hook(observe)
    base.native,base.eps = [],[]
    out = r.deploy(base,net,x,p,draw,"linked")
    assert len(seen)==2 and len(base.native)==42
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(torch.equal(a,b) for a,b in zip(baseline,base.eps,strict=True))
    assert torch.equal(seen[0][3],first.own)
    for i,reads in enumerate(((2,4,6),(20,22,24))):
        inp,lag,z,own,donors,edges,roles,arm,round_id = seen[i]
        assert torch.equal(inp,first.x[:len(x)]) and torch.equal(donors,p)
        assert torch.equal(edges,first.edges) and torch.equal(roles,first.roles)
        assert round_id==i and arm=="linked"
        assert torch.equal(lag,r.unpack(base.native[reads[1]-1][1]))
        assert torch.equal(z,r.unpack(base.native[reads[2]-1][1]))
        expected = [ref.logits(base,base.native[t-1][1]).exp() for t in reads]
        assert torch.equal(own,torch.stack(expected,-2))
    for t,(effective,_) in enumerate(base.native,1):
        field = out.fields[0] if 7<=t<=18 else out.fields[1] if 25<=t<=30 else None
        assert torch.equal(effective,ref.condition(first.x,field))
    assert all(f.dtype==torch.float32 and f.shape==(2,4,16,16) and f.any() for f in out.fields)


@pytest.mark.parametrize("arm",("private","single","linked","marginal","swap"))
def test_two_rounds_joint_derivative_and_parity(monkeypatch,arm):
    base,net,x,p = fixture(monkeypatch)
    p.requires_grad_()
    out = r.roll(base,net,x,p,317,arm)
    assert len(base.native)==42
    assert out.logp.shape==(2,4,16,6) and out.grid.dtype==torch.uint8
    assert not out.x.requires_grad and not out.z.requires_grad
    a,b = out.fields
    through_first, = torch.autograd.grad(b.square().sum(),a,retain_graph=True)
    assert torch.isfinite(through_first).all() and through_first.norm()>0
    # Use only a last-step score. Neither intermediate loss may be necessary
    # to reach the first call, second call or EBR energy parameters.
    targets = (a,b,base.level.weight,net.round,net.write.weight,net.key.weight,p)
    grads = torch.autograd.grad(-out.logp[...,1].mean(),targets,allow_unused=True)
    assert grads[-1] is None
    for g in grads[:-1]:
        assert torch.isfinite(g).all() and g.norm()>0
    assert (grads[3].norm(dim=-1)>0).all()
    base.eval()
    native = r.deploy(base,net.eval(),x,p,317,arm)
    for expected,actual in zip((native.grid,native.logp,native.z,*native.fields,*native.intermediate),
                               (out.grid,out.logp,out.z,*out.fields,*out.intermediate),strict=True):
        assert torch.equal(expected,actual)


def test_trainable_scope(monkeypatch):
    base,net,x,p = fixture(monkeypatch)
    with pytest.raises(ValueError,match="unrecognized"):
        r.roll(base,net,x,p,113,"wrong")
    with pytest.raises(ValueError,match="trainable EBR"):
        r.roll(base.eval(),net,x,p,113,"linked")
    base.train().decode.requires_grad_(True)
    with pytest.raises(ValueError,match="freeze"):
        r.roll(base,net,x,p,113,"linked")


def test_synthetic_ebr_second_order(tmp_path):
    """Check the real EBR autograd path on tiny random CPU tensors."""
    here = Path(__file__).resolve().parent
    stage = Path(os.environ.get("MAZE_SOLVER_INPUTS",here.parents[2]/"ph-energy/normalized/inputs"))
    vendor = Path(os.environ.get("MAZE_SOLVER_VENDOR",stage.parent/"vendor"))
    if not (stage/"ebr/models/energy.py").is_file():
        pytest.skip("pinned EBR sources unavailable")
    paths = (stage/"ebr",vendor,here,here.parent/"paired_generation",here.parent/"conditional_paths")
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    subprocess.run([sys.executable,"-B","-c","""
import torch,rollout,controller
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
torch.manual_seed(171)
base=EnergyReasoner(arch).inner.requires_grad_(False)
base.level.requires_grad_(True).train()
net=controller.Controller(8,6,(4,4))
x=torch.randint(1,5,(1,16))
p=torch.randn(1,4,16,3,6).softmax(-1).half()
try:
    rollout.roll(base,net,x,p,787,'linked')
except ValueError as exc:
    assert 'prime EBR' in str(exc)
else:
    raise AssertionError('first graded microstep would reset RNG')
prime_attention_self_test(base)
out=rollout.roll(base,net,x,p,787,'linked')
grads=torch.autograd.grad(out.logp[...,1].mean(),(*out.fields,*base.level.parameters()))
assert all(g.isfinite().all() for g in grads)
assert all(g.norm()>0 for g in grads[:2])
assert sum(g.norm() for g in grads[2:])>0
result=rollout.deploy(base.eval(),net.eval(),x,p,787,'linked')
assert torch.equal(result.grid,out.grid) and torch.equal(result.logp,out.logp)
"""],env=env,cwd=tmp_path,check=True)
