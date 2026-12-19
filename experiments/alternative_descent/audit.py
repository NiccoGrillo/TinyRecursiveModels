"""Cluster-only tests for gradients, opposed actions, route, time and memory."""
import json
import sys
import time
from pathlib import Path

import torch

from backbone import setup, released, training, fresh
from descent import Solver, objective, nll, ARMS, d4, step, paired_noise


def prime(model):
    with torch.random.fork_rng(devices=[0]):
        for m in model.modules():
            if hasattr(m, '_ensure_verified'):
                m._ensure_verified(torch.device('cuda'), torch.bfloat16)


def new_state(base, tokens):
    return fresh(base, base.input_embeddings(tokens))


def scalar_grad(x):
    g = x.grad
    value = 0 if g is None else float(g.float().norm())
    assert 0 < value < float('inf'), value
    return value


@torch.no_grad()
def check_route(solver, ids):
    base = solver.base
    solver.eval()
    state = new_state(base, ids)
    rng = torch.cuda.get_rng_state()
    za, la, traces, _, _ = solver(ids, state, prefix=9, observe=True)
    torch.cuda.set_rng_state(rng)
    zb, lb, _, _, _ = solver(ids, state, prefix=9, intervention='self')
    torch.cuda.set_rng_state(rng)
    x = base.input_embeddings(ids)
    z = state
    for _ in range(9):
        z = step(base, z, x)
    for _ in range(4):
        z = step(base, z.repeat(3, 1, 1), x.repeat(3, 1, 1), paired_noise(z))[:len(ids)]
    for _ in range(3):
        z = step(base, z, x)
    assert torch.equal(zb, z)
    assert not torch.equal(za, zb)
    result = []
    for t in traces:
        pivot = t.mask.squeeze(-1).argmax(-1)
        batch = torch.arange(len(ids), device='cuda')
        digits = t.proposed[batch, pivot]
        def contrast(logits):
            s = logits[1:, batch, pivot].gather(-1, digits.unsqueeze(0).expand(2,-1,-1))
            delta = s[:,:,0]-s[:,:,1]
            return float(((delta[0] > 0) & (delta[1] < 0)).float().mean())
        result.append(dict(mask=float(t.mask.amax(1).mean()), mask_mass=float(t.mask.sum(1).mean()),
                           imposed_pair=contrast(t.forced), released_pair=contrast(t.released),
                           disagreement=float((t.released[1].argmax(-1)!=t.released[2].argmax(-1)).float().mean()),
                           mean_write=float(t.write_rms.mean())))
    solver.train()
    return dict(no_message_parity=True, changed_predictions=int((la.argmax(-1)!=lb.argmax(-1)).sum()),
                rounds=result)


def main(data, run):
    setup(run, 241219)
    src, tgt = [d4(v) for v in training(data)]
    reports = {}
    for arm in ARMS:
        torch.manual_seed(431)
        solver = Solver(released(data), arm).cuda()
        prime(solver)
        torch.manual_seed(7828)
        idx = torch.randint(1000, len(src), (24,), device='cuda')
        ids, truth = src[idx], tgt[idx]
        report = dict(parameters=sum(p.numel() for p in solver.parameters()))
        if arm != 'serial':
            report['route'] = check_route(solver, ids)
        print(arm, report)
        torch.manual_seed(365)
        def run_one(k, endpoint):
            solver.zero_grad(set_to_none=True)
            out = solver(ids, new_state(solver.base, ids), prefix=k)
            if endpoint:
                for t in out[2]:
                    for value in (t.mask, t.gates, t.written):
                        value.retain_grad()
                loss = nll(out[1], truth).mean()
            else:
                loss, _ = objective(out, truth)
            loss.backward()
            if endpoint:
                grad = {'core': scalar_grad(solver.base.level.energy.layers[0].mlp.down_proj.weight)}
                if arm != 'serial':
                    grad.update({name:scalar_grad(getattr(solver.exchange, name).weight)
                                 for name in ('priority','axes','vote','write','accept')})
                    grad['rounds'] = [[scalar_grad(v) for v in (t.mask,t.gates,t.written)] for t in out[2]]
                report['endpoint_only'] = grad
            g = torch.nn.utils.clip_grad_norm_(solver.parameters(), 1, error_if_nonfinite=True)
            return torch.stack([loss.detach(), g.detach(), (out[1].argmax(-1)==truth).all(-1).float().mean()])
        torch.cuda.reset_peak_memory_stats()
        print('endpoint', run_one(7, True), report['endpoint_only'])
        run_one(27, False)
        torch.cuda.synchronize()
        start = time.monotonic()
        values = torch.stack([run_one(27, False) for _ in range(6)])
        torch.cuda.synchronize()
        report.update(seconds_per_max_step=(time.monotonic()-start)/6, loss_norm_exact=values.tolist(),
                      peak_bytes=torch.cuda.max_memory_allocated())
        print(arm, report['seconds_per_max_step'], report['peak_bytes'], values)
        reports[arm] = report
        (run/'audit.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
        del solver
    print('Checks passed')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
