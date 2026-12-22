"""C7 schedule, forward and derivative contracts. CPU fixtures, no fitting."""
from collections import Counter
import copy
import hashlib
import sys
from types import SimpleNamespace

import pytest
import torch

from . import roles_train as train


def test_plan_balanced_complete_repeatable():
    assert (train.STEPS, train.BATCH, len(train.folds.SEEDS)) == (2400, 12, 4)
    seen = [[] for _ in range(4)]
    seeds = set()
    before = torch.random.get_rng_state()
    for i, record, replay in zip(range(1, 2401), train.plan(), train.plan(), strict=True):
        t, k, ids, perm, draw = record
        assert t == i and k == (i-1) % 4 and draw == 621000000+20*i
        assert all(torch.equal(a, b) if torch.is_tensor(a) else a == b
                   for a, b in zip(record, replay, strict=True))
        assert ids.dtype == perm.dtype == torch.long
        assert ids.shape == perm.shape == (12,)
        assert len(set(ids.tolist())) == 12
        assert sorted(perm.tolist()) == list(range(12))
        used = {draw, draw+3, draw+4}
        assert seeds.isdisjoint(used)
        seeds.update(used)
        seen[k].extend(ids.tolist())
    assert torch.equal(before, torch.random.get_rng_state())
    for stream in seen:
        assert len(stream) == 7200
        for start in range(0, 7000, 250):
            assert sorted(stream[start:start+250]) == list(range(250))
        assert len(set(stream[7000:])) == 200
        assert Counter(Counter(stream).values()) == {28: 50, 29: 200}


def test_rate():
    rates = [train.rate(i) for i in range(1, 2401)]
    assert rates[0] == pytest.approx(.0003 / 150)
    assert rates[149] == pytest.approx(.0003)
    assert rates[1274] == pytest.approx(.0003 * .55)
    assert rates[-1] == pytest.approx(.00003)
    assert all(a < b for a, b in zip(rates[:149], rates[1:150]))
    assert all(a > b for a, b in zip(rates[149:], rates[150:]))


def test_digest_and_store(tmp_path):
    net = torch.nn.Module()
    net.register_buffer("counter", torch.tensor(5))
    net.p = torch.nn.Parameter(torch.tensor([2., 3.], dtype=torch.bfloat16))
    fingerprint = train.digest(net)
    changed = copy.deepcopy(net)
    assert train.digest(changed) == fingerprint
    with torch.no_grad():
        changed.p[0] += 1
        assert train.digest(changed) != fingerprint
        changed.p.copy_(net.p)
        changed.counter += 1
        assert train.digest(changed) != fingerprint
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for step, source in ((200, net), (400, changed)):
        data = {"step": step, "net": source.state_dict()}
        result = train.store(tmp_path, "resume.pt", data, sha)
        path = tmp_path / "resume.pt"
        assert result == sha(path) and not (tmp_path / "resume.pt.tmp").exists()
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        recovered = copy.deepcopy(net)
        recovered.load_state_dict(loaded["net"])
        assert loaded["step"] == step and train.digest(recovered) == train.digest(source)


class ToyBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(3), requires_grad=False)

    def decode(self, z):
        return z @ self.weight

    def input_embeddings(self, tokens):
        return torch.nn.functional.one_hot(tokens, 3).float()


class Ops:
    @staticmethod
    def fresh(base, x):
        return torch.randn_like(x)

    @staticmethod
    def step(base, z, x, noise=None):
        return .96*z + .04*x + (.4*torch.randn_like(z) if noise is None else noise)

    @classmethod
    def advance(cls, base, z, x, n):
        for _ in range(n):
            z = cls.step(base, z, x)
        return z


@pytest.fixture
def cpu(monkeypatch):
    calls = []
    def reset(seed):
        calls.append(seed)
        torch.random.default_generator.manual_seed(seed)
    monkeypatch.setattr(torch.cuda, "manual_seed", reset)
    monkeypatch.setitem(sys.modules, "models.losses", SimpleNamespace(log_stablemax=torch.log_softmax))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(731)
        yield calls


def test_context_four_exact_peers_and_private_reads(cpu):
    class FixedPeers(Ops):
        @classmethod
        def advance(cls, base, z, x, n):
            assert n == 42 and len(x) == 20
            # One distinct exact hit per worker. No worker solves layout 4.
            pred = torch.zeros(4, 5, 4, dtype=torch.long)
            pred[:, :, -1] = 1
            pred[torch.arange(4), torch.arange(4), -1] = 0
            return base.input_embeddings(pred.flatten(0, 1))

    base = ToyBase()
    tokens = torch.zeros(5, 4, dtype=torch.long)
    (x, z, history), miss = train.context(FixedPeers, base, tokens, tokens, 200)
    assert cpu == [200, 203]
    assert miss.tolist() == [False]*4 + [True]
    torch.random.default_generator.manual_seed(203)
    reference = Ops.fresh(base, x)
    for i in range(3):
        reference = Ops.advance(base, reference, x, 7)
        expected = reference.double().log_softmax(-1).float().exp()
        assert torch.equal(history[:, :, i], expected)
    assert torch.equal(z, reference) and not history.requires_grad


def test_continuation_two_writes_same_noise_and_gradient(cpu):
    base = ToyBase()
    x, z = torch.randn(2, 5, 4, 3)
    delta = torch.randn_like(x, requires_grad=True)
    ctx = (x, z, None)
    pred, logp = train.continuation(Ops, base, ctx, delta, 900)
    with torch.no_grad():
        native = train.continuation(Ops, base, ctx, delta, 900)
        zero = train.continuation(Ops, base, ctx, None, 900)
    assert cpu == [904]*3
    assert torch.equal(pred, native[0]) and torch.equal(logp, native[1])
    # Each pulse precedes a fixed number of linear transitions. Their
    # effects add under shared noise even when the baseline state is unknown.
    factor = .96**21 + .96**7
    expected = (zero[1] + factor*delta).log_softmax(-1)
    assert torch.equal(pred, expected.argmax(-1))
    torch.testing.assert_close(logp, expected, rtol=2e-6, atol=2e-6)
    (grad,) = torch.autograd.grad(logp[..., 0].sum(), delta)
    (expected_grad,) = torch.autograd.grad(expected[..., 0].sum(), delta)
    torch.testing.assert_close(grad, expected_grad, rtol=2e-6, atol=2e-6)

    class Detached(Ops):
        @staticmethod
        def step(*args):
            return Ops.step(*args).detach()

    with pytest.raises(ValueError, match="missing descent gradient"):
        train.continuation(Detached, base, ctx, delta, 900)


def test_preflight_synthetic_frozen_weights(cpu):
    base = ToyBase()
    writer = train.model.Writer(vocab=3, shape=(2, 2), width=4)
    original = train.digest(base), train.digest(writer)
    tokens, labels = torch.randint(0, 3, (2, 250, 4))
    report = train.preflight(Ops, (base, torch.eye(3), tokens, labels), writer)
    assert report["identity"] and report["parity"] and report["frozen"]
    assert .005 < report["rms"] < .12
    assert report["field_grad"] > 0 and report["writer_grad"] > 0
    assert original == (train.digest(base), train.digest(writer))
    assert report["initial"] == original[1]
    assert all(p.grad is None for net in (base, writer) for p in net.parameters())
