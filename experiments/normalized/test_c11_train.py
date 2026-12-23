"""C11 training schedule, matched noise, gradient window and frozen EBR replay.

Synthetic CPU fixtures only. No optimizer or parameter updates.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def test_plan_balanced_reproducible_traversal_and_rng_separation():
    from . import c11_train as train
    before = torch.random.get_rng_state()
    folds = [[] for _ in range(4)]
    draws = set()
    for i, (a, b) in enumerate(zip(train.plan(), train.plan(), strict=True), 1):
        step, fold, indices, draw = a
        assert step == b[0] == i
        assert fold == b[1] == (i-1) % 4
        assert torch.equal(indices, b[2]) and indices.dtype == torch.long
        assert len(indices) == len(set(indices.tolist())) == 12
        folds[fold].extend(indices.tolist())
        assert b[3] == draw and draws.isdisjoint(range(draw, draw+4))
        draws.update(range(draw, draw+4))
    assert len(draws) == 4 * train.STEPS
    target = torch.arange(250).expand(96, -1)
    for ids in folds:
        assert torch.equal(torch.tensor(ids).reshape(96, 250).sort(1).values, target)
    assert torch.equal(before, torch.random.get_rng_state())


def test_unroll_replays_forward_and_backpropagates_only_last_seven_steps():
    from . import c11_train as train

    class Linear:
        @staticmethod
        def fresh(base, x):
            return torch.randn_like(x)

        @staticmethod
        def step(base, z, conditioning, eps):
            # The derivative is identical on both paths. A deliberate offset
            # checks that only the native trajectory supplies forward values.
            return .5 * z + conditioning + eps + (7. if torch.is_grad_enabled() else 0.)

        @staticmethod
        def decode(z):
            return z

    with torch.random.fork_rng(devices=[]):
        x = torch.zeros(8, 2, 1, dtype=torch.float64)
        guided = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x).requires_grad_()
        with torch.no_grad():
            native = train.unroll(Linear, Linear, x, guided, 501)
            other = train.unroll(Linear, Linear, x, guided, 505)
        actual = train.unroll(Linear, Linear, x, guided, 501)
        assert torch.equal(native, actual) and not torch.equal(other, actual)
        # Four writes at t=36...39, followed by three native steps. Unequal
        # output weights expose any accidental swap of slots or batch rows.
        weights = torch.arange(1., 9.).view(2, 4, 1, 1)
        grad, = torch.autograd.grad((actual * weights).sum(), guided)
        expected = weights.transpose(0, 1).flatten(0, 1).expand_as(x) * sum(
            .5**(42-t) for t in range(36, 40))
        torch.testing.assert_close(grad, expected.to(grad), rtol=0, atol=0)


def test_protected_accounting_and_sole_success_loss():
    from . import c11_train as train
    y = torch.zeros(5, 2, dtype=torch.long)
    donors = torch.ones(5, 4, 2, dtype=torch.long)
    donors[0, 0] = 0
    native = torch.zeros(5, 4, 2, 2)
    native[..., 1] = 1
    native[2, 2, :, 0] = 2
    native[3, 0, :, 0] = 2
    native[4, :, :, 0] = 2
    altered = native.clone()
    altered[0, 1, :, 0] = 2  # already covered by donors
    altered[1, 2, :, 0] = 2  # new rescue
    altered[2, 2, :, 0] = 0  # sole lost
    altered[3, 0, :, 0] = 0  # sole replaced by a different trajectory
    altered[3, 1, :, 0] = 2
    x = torch.zeros(20, 2, 4)
    shares = torch.full((5, 4, 2, 1), .25)
    miss, counts, diag = train.account(y, donors, native, altered, shares, x, x+.125)
    assert miss.tolist() == [False, True, True, True, True]
    assert {k: v.item() for k,v in counts.items()} == dict(
        misses=4, native_rescues=3, rescues=3, gains=1, losses=1, sole=2,
        sole_lost=1, hard=1, native_hits=6, hits=7, changed=5)
    assert diag["rms"] == .125 and diag["active"] == 4 and diag["between"] == 0


class _Ops:
    """Same calls as the cluster adapter, without importing GPU-only utilities."""
    @staticmethod
    def fresh(base, x):
        return base.fresh_states(tuple(x.shape), x)

    @staticmethod
    def step(base, z, x, eps):
        return base.level(z, x, base.cos_sin(), noise=eps)


@torch.no_grad()
def _reference(base, x, guided, draw):
    """Independent 42-descent replay with both draws made before the split calls."""
    torch.random.default_generator.manual_seed(draw)
    z = _Ops.fresh(base, x)
    torch.random.default_generator.manual_seed(draw+1)
    for t in range(1, 43):
        puzzle = guided if t <= 39 else x
        parts = 1 if t <= 30 else 2
        lanes = z.chunk(parts)
        noise = [.4 * torch.randn_like(a) for a in lanes]
        z = torch.cat([_Ops.step(base, a, inp, eps)
                       for a, inp, eps in zip(lanes, puzzle.chunk(parts), noise, strict=True)])
    return base.decode(z).reshape(4, -1, 16, 6).transpose(0, 1)


def _probe(src):
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(src))
    from models.energy import EnergyReasoner
    from experiments.normalized import c11_train as train
    cfg = yaml.safe_load((src/"config/arch/ebr.yaml").read_text())
    cfg.pop("loss")
    cfg.update(seq_len=16, vocab_size=6, board_height=4, board_width=4, hidden_size=16,
               num_heads=2, energy_cell_activation="softplus", explore_k=1,
               energy_compile=False, descent_wrapper_compile=False, noise_cosine=False,
               noise_scale=.4, training_noise_scale=.4, convergence_threshold=.75, halt_max_steps=8)
    for dtype, backend, rope in (("float32","math","broadcast"), ("bfloat16","fused","fused")):
        torch.random.default_generator.manual_seed(773)
        cfg.update(forward_dtype=dtype, attn_backend=backend, attn_nograd_backend=backend,
                   rope_impl=rope)
        base = EnergyReasoner(cfg).inner.requires_grad_(False).eval()
        # Match roles_train.teacher. The first second-order attention check
        # would otherwise consume part of the paired trajectory's noise.
        with torch.random.fork_rng(devices=[]):
            for layer in base.modules():
                if hasattr(layer, "_ensure_verified"):
                    layer._ensure_verified(torch.device("cpu"), base.forward_dtype)
        base.level.train()
        before = train.folds.digest(base)
        directions = train.model.basis(base)
        tokens = torch.randint(1, 5, (250, 16))
        labels = torch.randint(1, 6, (250, 16))
        teacher = base, directions, tokens, labels
        gen = train.model.Generator("peer_team", shape=(4, 4), width=12)
        initial = train.folds.digest(gen)
        checks = train.preflight(_Ops, teacher, gen)
        assert checks["forward_parity"] and checks["zero_parity"] and checks["frozen"]
        assert checks["field_grad"] > 0 and checks["gen_grad"] > 0
        assert all(p.grad is None for p in gen.parameters())
        ids = torch.tensor([4, 17])
        tokens = tokens[ids]
        x, donors, native = train.paired(_Ops, base, tokens, 442)
        assert torch.equal(donors, _reference(base, x, x, 442).argmax(-1))
        assert torch.equal(native, _reference(base, x, x, 444))
        field, delta, _ = train.propose(gen, tokens, donors, directions, x)
        expected = _reference(base, x, field.detach(), 444)
        graded = train.unroll(_Ops, base, x, field, 444)
        assert torch.equal(graded, expected) and not torch.equal(expected, native)
        loss, _ = train.credit.objective(train.credit.log_probs(graded), labels[ids],
                                         donors, train.credit.log_probs(native), True, .5)
        derivatives = torch.autograd.grad(loss, (delta, *gen.parameters()))
        assert all(g.isfinite().all() and g.norm() > 0 for g in derivatives)
        assert train.folds.digest(base) == before and train.folds.digest(gen) == initial
        assert all(p.grad is None for p in base.parameters())


@pytest.mark.skipif(not os.environ.get("PH_C8_EBR"), reason="requires staged EBR source")
def test_real_ebr_frozen_gradients_and_42_step_parity():
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                    str(Path(os.environ["PH_C8_EBR"]).resolve())], check=True,
                   env={**os.environ, "OMP_NUM_THREADS":"1", "CUDA_VISIBLE_DEVICES":""})


if __name__ == "__main__":
    _probe(Path(sys.argv[1]))
