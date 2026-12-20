"""Small synthetic CPU oracles. No saved model, task rules or training."""
import pytest
import torch

from experiments.reader_challenge.challengers import Challenger
from experiments.answer_revision.rivals import ARMS, BUDGET, deploy, drafts, search, substitutions


def fixture():
    torch.manual_seed(195)
    b, length, v = 3, 25, 6
    x = torch.randint(0, v, (b, length))
    ordinary = torch.randint(0, v, (b, 8, length), dtype=torch.uint8)
    # Fully agreeing and nearly agreeing examples exercise padded deployments.
    ordinary[0, 1:4] = ordinary[0, 0].clone()
    ordinary[1, 1:4, 3:] = ordinary[1, 0, 3:].clone()
    p = torch.randn(b, 4, length, 3, v).softmax(-1).half()
    p[:, :, 0] = 1/v
    order = torch.tensor([[2, 0, 3, 1], [1, 3, 2, 0], [3, 0, 2, 1]])
    m = Challenger("no_energy", shape=(5, 5), symbols=v)
    torch.nn.init.normal_(m.confidence[-1].weight, std=.5)
    torch.nn.init.normal_(m.frequency, std=.25)
    return x, ordinary, p, order, m.eval().requires_grad_(False)


def oracle(g, p, order, arm):
    """Enumerate each site's eligible symbol set independently."""
    k, length = g.shape
    out = []
    for j in range(k):
        a, b = order[j], order[(j+1) % k]
        choices = []
        for t in range(length):
            if arm == "paired":
                symbols = {int(g[b, t])}
            elif arm == "all_peers":
                symbols = set(g[:, t].tolist())
            else:
                symbols = set(range(p.shape[-1]))
            symbols.discard(int(g[a, t]))
            if symbols:
                value, token = min((-float(p[a, t, :, v].max()), v) for v in symbols)
                choices.append((value, t, token))
        out.append(sorted(choices))
    return out


@pytest.mark.parametrize("arm", ARMS)
def test_oracle_and_reader_parity(arm):
    x, ordinary, p, order, m = fixture()
    found = search(m, x, ordinary[:, :4], p, order, arm)
    assert found.candidates.shape == (len(x), 4, BUDGET, x.shape[-1])
    assert found.eligible.dtype == torch.bool
    for i in range(len(x)):
        for j, choices in enumerate(oracle(ordinary[i, :4], p[i], order[i].tolist(), arm)):
            parent = ordinary[i, order[i, j]]
            proposals = parent.repeat(BUDGET, 1)
            for k, (_, site, token) in enumerate(choices[:BUDGET]):
                proposals[k, site] = token
            mask = torch.arange(BUDGET) < len(choices)
            assert torch.equal(found.candidates[i, j], proposals)
            assert torch.equal(found.eligible[i, j], mask)
            assert torch.equal((found.candidates[i, j] != parent).sum(1), mask.long())
            # Direct scoring past a different packing and with irrelevant energies.
            raw = m(x[i:i+1], proposals[None], torch.randn(1, BUDGET), clocks=1).score[0]
            torch.testing.assert_close(found.scores[i, j], raw, rtol=1e-5, atol=1e-5)
            if choices:
                assert found.choice[i, j] < min(BUDGET, len(choices))
                best = raw.masked_fill(~mask, -torch.inf).max()
                torch.testing.assert_close(raw[found.choice[i, j]], best, rtol=1e-5, atol=1e-5)
            else:
                assert found.choice[i, j] == 0
    winner, panel, scores = deploy(m, x, ordinary, p, order, arm)
    assert torch.equal(panel[:, :8], ordinary)
    assert torch.equal(panel[:, 8:], found.drafts())
    ref = m(x, panel, torch.randn(len(x), 12), clocks=1)
    assert torch.equal(winner, ref.choose()) and torch.equal(scores, ref.score)
    if arm != "private":
        assert winner[0] < 8 and not found.eligible[0].any()


def test_order_ties_and_restricted_information():
    x, g, p, order, m = fixture()
    p.fill_(1/6)
    parent = g.gather(1, order[:, :, None].expand(-1, -1, x.shape[1]))
    proposed, used = substitutions(g[:, :4], p, order, "private", 2)
    assert used.all()
    # With all probabilities tied, visit sites 0 and 1 and use the smallest
    # non-parent ID. A classification rule about particular symbols is absent.
    for k in (0, 1):
        assert torch.equal(proposed[:, :, k, k], (parent[:, :, k] == 0).byte())
        assert (proposed[:, :, k] != parent).sum(2).eq(1).all()
    for arm in ARMS:
        before = drafts(m, x, g[:, :4], p, order, arm)
        changed = g.clone()
        changed[:, 4:] = (changed[:, 4:]+1) % 6
        _, after, _ = deploy(m, x, changed, p, order, arm)
        assert torch.equal(before, after[:, 8:])
    # All other parents and their histories can change without altering a
    # private parent's candidates, scores or output.
    edited, h = g.clone(), torch.rand_like(p)
    edited[:, 1:4] = (edited[:, 1:4]+1) % 6
    h[:, 0] = p[:, 0]
    a = search(m, x, g[:, :4], p, order, "private")
    b = search(m, x, edited[:, :4], h, order, "private")
    for left, right in zip(a, b, strict=True):
        assert torch.equal(left[order == 0], right[order == 0])


def test_rival_rejects_misaligned_inputs():
    x, g, p, order, m = fixture()
    for arm, budget in (("bad", 1), ("private", 0), ("paired", 26)):
        with pytest.raises(ValueError):
            substitutions(g[:, :4], p, order, arm, budget)
    with pytest.raises(ValueError):
        substitutions(g[:, :4], p[:, :, :, :2], order, "private")
    with pytest.raises(ValueError):
        deploy(m, x, g[:, :4], p, order, "paired")
    with pytest.raises(ValueError):
        deploy(m.train(), x, g, p, order, "private")
