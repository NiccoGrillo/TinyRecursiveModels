"""Check identical replay against upstream before fitting. Train rows only."""
import json
import sys
import time
from pathlib import Path
import torch
from backbone import released, training, fresh, step, energy, setup
from models.energy import SegmentPlan


def main(data, run):
    setup(run, 241219)
    model = released(data).eval()
    print(model.config)
    inputs, labels = training(data)
    ids = inputs[:16]
    with torch.no_grad():
        x = model.input_embeddings(ids)
        z = fresh(model, x)
        noise = [0.4 * torch.randn_like(z) for _ in range(21)]
        plan = SegmentPlan(cycles=21)
        end, logits, _, _ = model.rollout(z.clone(), {'inputs': ids}, plan, noise=noise)
        for eps in noise:
            z = step(model, z, x, eps)
        assert torch.equal(z, end) and torch.equal(model.decode(z), logits)
        print('native 21-step replay identical')
        torch.cuda.synchronize()
        trace = []
        start = time.monotonic()
        for d in range(1, 9):
            if d > 1:
                for _ in range(21):
                    z = step(model, z, x)
            pred = model.decode(z).argmax(-1)
            err = (pred != labels[:len(ids)]).sum(-1)
            e = energy(model, z, x)
            assert torch.isfinite(e).all()
            row = dict(depth=21*d, solved=int((err==0).sum()), mean_errors=float(err.float().mean()),
                       seconds=time.monotonic()-start, mean_energy=float(e.mean()))
            print(row)
            trace.append(row)
    model.train()
    x = model.input_embeddings(ids)
    z = z.detach().requires_grad_()
    out = step(model, z, x)
    loss = model.decode(out).float().square().mean()
    loss.backward()
    grad = float(z.grad.norm())
    assert 0 < grad < float('inf')
    result = dict(replay=True, rows=len(ids), trace=trace, input_gradient=grad,
                  parameters=sum(p.numel() for p in model.parameters()), config=model.config.model_dump())
    print('second order OK', grad)
    (run/'check.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
