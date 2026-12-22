"""C8 CPU-only checks of paired records, clocks, resets and independent state."""
import copy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from . import c8_pairs as p


@dataclass
class Latent:
    z: torch.Tensor


class Inner(torch.nn.Module):
    def fresh_states(self, shape, like):
        return torch.randn(shape, dtype=like.dtype, device=like.device)

    def reset_carry(self, reset, carry):
        z = carry.z.clone()
        z[reset] = self.fresh_states(z[reset].shape, z)
        return Latent(z)


class Reasoner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(reset_cycles_high=15, randomize_min_cycles=15,
                                      explore_k=1, noisy_solution_init=False, training_noise_scale=.4)
        self.inner = Inner()

    def _segment_plan(self, carry, batch, metrics):
        if not self.training:
            return SimpleNamespace(step_size=None, row_cycles=None)
        step_size = torch.rand(64, 1, 1)*50+200
        cycles = torch.randint(7, 16, (64,)) * carry.halted
        metrics.update(reset_cycles_frac=carry.halted.float().sum(),
                       reset_cycles_mean=cycles.float().sum()/carry.halted.sum().clamp_min(1)*64)
        return SimpleNamespace(step_size=step_size, row_cycles=cycles, noise_scale=.4)

    def _halted(self, steps, convergence):
        if not self.training:
            return steps >= 6
        minimum = (torch.rand_like(convergence) < .1) * torch.randint_like(steps, 2, 7)
        return ((steps >= 6) | (convergence > 0)) & (steps >= minimum)


def batch(offset=0):
    x = torch.arange(64) + offset
    return dict(inputs=x[:, None].repeat(1, 4), labels=x[:, None].repeat(1, 4)+1,
                puzzle_identifiers=x.int())


def carry():
    return SimpleNamespace(halted=torch.ones(64, dtype=torch.bool),
                           steps=torch.zeros(64, dtype=torch.int32),
                           current_data=p.pair_batch(batch()), inner_carry=Latent(torch.zeros(64,4,3)))


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(113)
        yield


def test_loader_unmodified_and_complete():
    raw = batch()
    paired = p.pair_batch(raw)
    for k,value in raw.items():
        assert paired[k].dtype == value.dtype
        assert torch.equal(paired[k][:32], value[:32])
        assert torch.equal(paired[k][32:], value[:32])
        paired[k][0] += 1
        assert torch.equal(paired[k][32:], value[:32])
        assert torch.equal(value, batch()[k])
    with pytest.raises(ValueError, match="64 training rows"):
        p.pair_batch({**raw, "inputs": raw["inputs"][:32]})
    with pytest.raises(ValueError, match="labels"):
        p.pair_batch({"inputs": raw["inputs"]})


def test_native_plan_values_and_metric_recomputed():
    model = p.install(Reasoner())
    data = carry()
    data.halted[::3] = False
    data.halted[32:] = data.halted[:32]
    rng = torch.random.get_rng_state()
    native = Reasoner()._segment_plan(data, batch(), {})
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(rng)
    metrics = {}
    actual = model._segment_plan(data, batch(), metrics)
    assert torch.equal(after, torch.random.get_rng_state())
    for name in ("step_size","row_cycles"):
        expected = getattr(native, name)[:32]
        assert torch.equal(getattr(actual, name), torch.cat((expected,expected)))
    assert not actual.row_cycles[~data.halted].any()
    assert metrics["reset_cycles_frac"] == data.halted.sum()
    torch.testing.assert_close(metrics["reset_cycles_mean"]/64,
                               actual.row_cycles[data.halted].float().mean())
    data.halted.zero_()
    model._segment_plan(data, batch(), metrics)
    assert metrics["reset_cycles_frac"] == metrics["reset_cycles_mean"] == 0


def test_full_shape_reset_and_mask_independent_rng():
    model = p.install(Reasoner())
    data = carry()
    old = data.inner_carry.z.clone()
    reset = data.halted.clone()
    reset[::2] = False
    before = torch.random.get_rng_state()
    expected = torch.randn_like(old)
    after = torch.random.get_rng_state()
    for mask in (reset, data.halted, ~data.halted):
        torch.random.set_rng_state(before)
        value = model.inner.reset_carry(mask, data.inner_carry)
        assert torch.equal(after, torch.random.get_rng_state())
        assert torch.equal(value.z[mask], expected[mask])
        assert torch.equal(value.z[~mask], old[~mask])
        assert torch.equal(data.inner_carry.z, old)
        if mask.any():
            assert not torch.equal(value.z[:32], value.z[32:])


def test_one_fair_clock_per_pair_every_segment():
    model = p.install(Reasoner())
    logits = torch.cat((torch.ones(32), -torch.ones(32)))
    steps = torch.ones(64, dtype=torch.int32)
    sampled = []
    for t in (1, 2, 3, 5, 6):
        before = torch.random.get_rng_state()
        raw = Reasoner()._halted(steps*t, logits)
        use_a = torch.rand(32) < .5
        after = torch.random.get_rng_state()
        torch.random.set_rng_state(before)
        actual = model._halted(steps*t, logits)
        expected = torch.where(use_a, raw[:32], raw[32:])
        assert torch.equal(actual, expected.repeat(2))
        assert torch.equal(torch.random.get_rng_state(), after)
        sampled.append(use_a)
    assert not torch.equal(sampled[0], sampled[1]) and actual.all()


def test_carried_pair_correspondence_and_replay():
    model = p.install(Reasoner())
    a, b = carry(), carry()
    for t in range(10):
        start = torch.random.get_rng_state()
        for i, current in enumerate((a,b)):
            torch.random.set_rng_state(start)
            offered = p.pair_batch(batch(64*t))
            plan = model._segment_plan(current, offered, {})
            admitted = current.halted
            current.inner_carry = model.inner.reset_carry(admitted, current.inner_carry)
            for key, value in offered.items():
                current.current_data[key][admitted] = value[admitted]
            current.steps = torch.where(admitted,0,current.steps)+1
            rounds = max(int(torch.randint(15,22,(1,))), int(plan.row_cycles.max()))
            current.inner_carry.z += torch.randn(rounds,64,4,3).sum(0)
            logits = torch.full((64,), 1. if i else -1.)
            current.halted = model._halted(current.steps, logits)
            assert p.check(current)
            if i == 0:
                after = torch.random.get_rng_state()
            else:
                assert torch.equal(torch.random.get_rng_state(), after)
    assert not torch.equal(a.current_data["inputs"], b.current_data["inputs"])


@pytest.mark.parametrize("key", ("steps","halted","inputs","labels","puzzle_identifiers"))
def test_reject_broken_pair(key):
    data = carry()
    value = getattr(data,key) if key in ("steps","halted") else data.current_data[key]
    value[39] = 0 if key=="halted" else 567
    with pytest.raises(ValueError, match="paired carry mismatch"):
        p.check(data)


def test_installation_local_state_free_and_eval_untouched():
    model = Reasoner()
    state = copy.deepcopy(model.state_dict())
    p.install(model)
    assert model.state_dict() == state
    with pytest.raises(ValueError, match="already installed"):
        p.install(model)
    replica = copy.deepcopy(model).eval()
    assert model.training and replica._halted.__self__ is replica
    assert replica.inner.reset_carry.__self__ is replica.inner
    a = torch.arange(10)
    assert torch.equal(replica._halted(a,a.float()), a>=6)
    assert replica._segment_plan(None,None,{}).step_size is None
    z = torch.randn(10,4,2)
    assert torch.equal(replica.inner.reset_carry(a<0, Latent(z)).z,z)
    incompatible = Reasoner()
    incompatible.config.reset_cycles_high = 18
    with pytest.raises(ValueError, match="schedule"):
        p.install(incompatible)
