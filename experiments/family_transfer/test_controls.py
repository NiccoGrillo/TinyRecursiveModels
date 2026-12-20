"""Small synthetic CPU tests. Neither an evaluation input nor a trained reader is used."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import controls as c
from . import transfer as t
from .report import paired, summarize, validate


def test_transforms_and_alignment():
    x = torch.arange(900).reshape(30, 30)
    fwd, inverse = c.permutations("cpu")
    require = torch.testing.assert_close
    require(fwd[0], x.flatten())
    require(fwd[1], x.rot90(1, (0, 1)).flatten())
    require(fwd[4], x.flip(1).flatten())
    assert len(torch.unique(fwd, dim=0)) == 8
    original = torch.arange(2*900*6).reshape(2, 900, 6)
    require(c.align(original[:, fwd], inverse), original[:, None].expand(-1, 8, -1, -1))


def test_confidence_and_consensus_use_only_blanks():
    x = torch.ones(1, 900, dtype=torch.long)
    x[:, 5] = 2
    logits = torch.zeros(1, 8, 900, 6)
    logits[0, 1, 4, 3] = 5000   # frozen wall
    logits[0, 2, 5, 5] = 4
    logits[0, 3:, 5, 2] = 3
    logits[0, 0, 5, 1] = -1
    q = torch.tensor([[2., 0, 0, 0, 0, 0, 0, 0]])
    residual = torch.arange(8).flip(0)[None].float()
    grids, scores = c.statistics(x, logits, q, residual)
    order = dict(zip(c.CONTROLS, c.control_choices(scores)[0].tolist(), strict=True))
    assert order == dict(mean=2, logmean=2, weakest=2, q=0, residual=7, mode=3, medoid=3,
                         consensus=3)
    assert grids[0, 1, 4] == 3  # wall corruption was not projected away
    assert scores[0, 0, 1] == pytest.approx(1/6)
    assert scores[0, 0, 2] == pytest.approx(5/10)
    assert scores[0, 0, 0] == pytest.approx(1/5.5)
    assert scores[0, -1, 3] == pytest.approx(np.log((1/5.5+1/6+1/10+5*(4/9))/8))


def test_ties_and_medoid():
    ranks = torch.ones(2, len(c.CONTROLS), 8)
    ranks[0, 0, [4, 7]] = 5
    ranks[0, 3, 5] = 3
    picked = c.control_choices(ranks)
    assert picked[0, 3] == 5 and picked[0, 1] == 4 and (picked[1] == 0).all()
    # The repeated extreme is the mode. The centre is the medoid.
    bits = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
                         [1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 1],
                         [1, 1, 0, 0], [1, 0, 0, 0]])
    y = torch.zeros(1, 8, 900, dtype=torch.long)
    y[:, :, :4] = bits
    x = torch.full((1, 900), 2)
    _, r = c.statistics(x, torch.nn.functional.one_hot(y, 6).float(),
                        torch.zeros(1, 8), torch.ones(1, 8))
    assert c.control_choices(r)[0, 5] == 0
    assert c.control_choices(r)[0, 6] != 0


class MockNative:
    training = False

    def __init__(self, halt=None, stagger=False):
        self.halt = halt
        self.stagger = stagger
        self.t = 0

    def initial_carry(self, batch):
        return None

    def __call__(self, carry, batch):
        self.t += 1
        assert self.halt is None or self.t <= self.halt
        x = batch["inputs"]
        n = len(x)
        stop = (self.t == self.halt)
        flag = torch.full((n,), stop)
        if self.stagger:
            flag[-1] = True
        state = dict(stepsize=torch.ones((n, 1, 1), dtype=torch.bfloat16),
                     y=torch.ones((n, 1, 1), dtype=torch.bfloat16),
                     residues=torch.full((n,), 0. if stop else .5))
        next_carry = SimpleNamespace(steps=torch.full((n,), self.t), halted=flag,
                                     inner_carry=SimpleNamespace(z_L_state=state))
        out = dict(logits=torch.nn.functional.one_hot(x, 6).to(torch.bfloat16),
                   q_halt_logits=torch.arange(n).float())
        return next_carry, out


@pytest.mark.parametrize("stop,times,halt", [(None, [2, 4], [False, False]), (1, [1, 1], [True, True]),
                                            (2, [2, 2], [True, True]), (3, [2, 3], [False, True]),
                                            (4, [2, 4], [False, True])])
def test_native_halting_without_reset(stop, times, halt, monkeypatch):
    x = torch.arange(900).reshape(1, -1) % 4+1
    monkeypatch.setattr(c, "read", lambda *a: (torch.zeros(1, 3, 4, 8), torch.zeros(1, 3, 4)))
    net = MockNative(stop)
    out = c.generate(net, {}, x, c.permutations("cpu"), 17, clocks=(2, 4))
    assert out["steps"].tolist() == [times]
    assert out["halted"].tolist() == [halt]
    assert net.t == times[-1]
    assert (out["grids"] == x[:, None, None]).all()
    with pytest.raises(ValueError, match="native halt"):
        c.generate(MockNative(stagger=True), {}, x, c.permutations("cpu"), 17, clocks=(2, 4))


def test_synthetic_fits_and_input_independence(tmp_path, monkeypatch):
    root = tmp_path/t.FIT
    root.mkdir()
    cfg = dict(bank=t.BANK, steps=9600, seeds=list(c.SEEDS), clocks=[42, 84, 168], code=t.CHECKS)
    t.save(root/"config.json", cfg)
    fits = []
    torch.manual_seed(1871)
    for arm in c.ARMS:
        net = t.Challenger(arm)
        # Nonconstant synthetic scores in all tested heads.
        with torch.no_grad():
            net.confidence[-1].weight.normal_()
        for s in c.SEEDS:
            path = root/f"{s}_{arm}_9600.pt"
            torch.save(dict(ema=net.state_dict(), arm=arm, seed=s, config=cfg, step=9600,
                            schedule=str(s)), path)
            fits.append(dict(arm=arm, seed=s, steps=9600, schedule=str(s), ema_sha=t.digest(path)))
    t.save(root/"done.json", dict(job=t.FIT, config=cfg, fits=fits))
    monkeypatch.setattr(t, "RECEIPT", t.digest(root/"done.json"))
    nets, hashes = t.readers(root, "cpu")
    assert len(nets) == len(hashes) == 12
    x = torch.arange(900).reshape(1, -1) % 4+1
    out = c.generate(MockNative(), nets, x, c.permutations("cpu"), 17, clocks=(2, 4))
    t.invariant(nets, x, out)
    assert (out["choice"][:, :, -3:] == 0).all()
    z = t.cpu(out)
    first = np.zeros((1, 2, 8), dtype=np.int16)
    t.check_choices(z, first)
    z["choice"][0, 1, -1, 0] = 1
    with pytest.raises(ValueError, match="rank audit"):
        t.check_choices(z, first)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="mismatch"):
        t.readers(root, "cpu")


def fake_groups(n):
    flags = np.zeros((n, 2, 8), bool)
    flags[:n//2, :, 7] = True
    choice = np.zeros((n, 2, len(c.METHODS), 4), np.uint8)
    choice[:, :, -3] = 7
    return dict(strict=flags.copy(), exact=flags.copy(), shortest=flags.copy(),
                steps=np.broadcast_to(np.array(c.CLOCKS, np.int16), (n, 2)).copy(),
                halted=np.zeros((n, 2), bool), choice=choice,
                first=np.broadcast_to(np.arange(8, dtype=np.int16), (n, 2, 8)).copy())


def test_held_together_bootstrap_and_joint_decision():
    data = fake_groups(16*32)
    result = summarize(data)
    assert result["primary_pass"] and result["batches"] == 32
    assert result["by_clock"]["400"]["strict"]["policies"]["identity"]["solved"] == [0]
    assert result["by_clock"]["400"]["strict"]["policies"]["no_energy"]["solved"] == [256]*4
    data["choice"][:, 1, 1] = 7
    result = summarize(data)
    assert not result["primary_pass"] and result["failed_controls"] == ["mean"]
    assert result["by_clock"]["400"]["strict"]["no_energy_minus"]["mean"]["low_pp"] is None
    data["choice"][0, 0, 1, 2] = 3
    with pytest.raises(ValueError, match="control decisions"):
        validate(data, len(data["choice"]))
    # The same per-batch effect, despite heterogeneous layout effects, has no estimable interval.
    x = np.zeros((16*32, 4), bool)
    x[::2] = True
    assert paired(x, np.zeros_like(x))["low_pp"] is None


def test_sealed_halves_and_fingerprint(tmp_path):
    from .report import report
    pre = tmp_path/"preflight"
    pre.mkdir()
    cfg = t.config({f"{s}_{k}_9600.pt": f"{i:064x}"
                    for i, (k, s) in enumerate((k, s) for k in c.ARMS for s in c.SEEDS)})
    env = dict(device="GH200")
    t.save(pre/"preflight.json", dict(job="123", config=cfg, environment=env, dev=t.DEV,
           rows=64, replay_exact=True, energy_invariant=True, replay_sha256="0"*64,
           timing=[{}]*4, estimate_half_s=3., padded_half_s=5.))
    roots = []
    for part in range(2):
        root = tmp_path/str(part)
        root.mkdir()
        roots.append(root)
        data = fake_groups(t.HALF)
        row = dict(steps=list(c.CLOCKS), halted=[False, False], peak_bytes=7, seconds=.2,
                   including_copy_s=.3, all_selectors_s=[.01, .01], nonselection_s=.18)
        meta = dict(job=str(234+part), config=cfg, environment=env, n=t.HALF,
                    half=part, offset=part*t.HALF, table=t.TEST, fresh=t.FRESH,
                    preflight=t.digest(pre/"preflight.json"), timing=[row]*(t.HALF//c.BATCH),
                    elapsed_s=100, grids_sha="a"*64, selections_sha="b"*64)
        t.save(root/"sealed.json", meta)
        sha = t.save_npz(root/"groups.npz", **data)
        t.save(root/"score.json", dict(**meta, seal_sha=t.digest(root/"sealed.json"),
               groups_sha=sha, total_s=110))
    result = report(pre, roots)
    t.save(tmp_path/"report.json", result)
    assert result["primary_pass"] and result["layouts"] == 8192
    with pytest.raises(ValueError, match="unmatched half"):
        report(pre, roots[::-1])
    (roots[0]/"groups.npz").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="mismatch"):
        report(pre, roots)
