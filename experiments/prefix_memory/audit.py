"""Check real casts, prefix protection, nonzero endpoint gradients and memory on GH200."""
from pathlib import Path
import sys
import time

import torch

from backbone import released, advance
from io_utils import sources, save_json, start, table
from protocol import ARMS, CHUNK, PACK, objective
from solver import Solver, prime


def norm(name, g):
    if g is None or not 0 < float(g.float().norm()) < float("inf"):
        raise ValueError(f"{name} missing gradient")
    return float(g.float().norm())


@torch.no_grad()
def replay(model, x, draw=512):
    model.eval()
    state = model.start(x, 8)
    def run(mode):
        torch.cuda.manual_seed(draw)
        return model(x, state, mode=mode, observe=True)
    full, off, crossed, own = [run(m) for m in ("full", "off", "cross", "self")]
    torch.cuda.manual_seed(draw)
    native = advance(model.base, state.z, model.inputs(x, 8), CHUNK)
    assert torch.equal(native, off.state.z), "off must reproduce native"
    assert torch.equal(native[:len(x)], full.state.z[:len(x)]), "root leak"
    assert torch.equal(full.state.z[:4*len(x)], crossed.state.z[:4*len(x)]), "prefix leak"
    changes = {name: int((full.logp.argmax(-1) != out.logp.argmax(-1)).sum())
               for name, out in (("vs_self", own), ("vs_off", off), ("vs_cross", crossed))}
    changed = {}
    for key, other in (("vs_self", own), ("vs_off", off), ("vs_cross", crossed)):
        # After the first message (or the second for crossed forecasts) both
        # policies started the update at exactly the same private state.
        i = 1 if key == "vs_cross" else 0
        delta = full.writes[i][0].float() - other.writes[i][0].float()
        changed[key] = dict(after_cast=int(delta.count_nonzero()),
                            rms=float(delta.square().mean().sqrt()),
                            recovered=int((full.state.z != other.state.z).sum()))
    assert not torch.equal(state.z[:len(x)], state.z[len(x):2*len(x)])
    model.train()
    return dict(native=True, prefix=True, endpoint_token_changes=changes, state_changes=changed)


def audit_replay(model, train):
    # Preserve the three-layout diagnostic from audit1. The endpoint test now
    # covers a fixed 192 additional training layouts with no selection by outcome.
    initial = replay(model, train[:3])
    print("first_three", initial)
    rows = [replay(model, train[i:i+8], 513+j)
            for j,i in enumerate(range(3,3+192,8))]
    totals = {}
    for mode in ("vs_self", "vs_off", "vs_cross"):
        totals[mode] = dict(after_cast=sum(r["state_changes"][mode]["after_cast"] for r in rows),
                            recovered=sum(r["state_changes"][mode]["recovered"] for r in rows),
                            tokens=sum(r["endpoint_token_changes"][mode] for r in rows))
    print("192_training_layouts", totals)
    for mode, counts in totals.items():
        assert counts["after_cast"] > 0 and counts["recovered"] > 0, (mode, counts)
        if mode != "vs_cross":
            assert counts["tokens"] > 0, (mode, counts)
    return dict(initial=initial, panels=rows, totals=totals, cases=192)


def audit(data, run):
    start(run, 9197)
    a, b = [table(data, "train", col) for col in ("question", "answer")]
    reports = {}
    for arm in ARMS:
        torch.manual_seed(727)
        model = Solver(released(data), arm).cuda()
        prime(model)
        report = {"parameters": sum(p.numel() for p in model.parameters())}
        x, y = a[:PACK//8], b[:PACK//8]
        if arm == "exchange":
            report["replay"] = audit_replay(model, a)
        print(arm, report["parameters"])
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(8541)
        state = model.start(x, 8)
        out = model(x, state)
        for z, _, _ in out.writes:
            z.retain_grad()
        if arm != "plain":
            assert len(out.targets) == len(out.writes) == 2
            out.targets[0][0].retain_grad()
        endpoint = -out.logp.gather(-1, y[None, ..., None].expand(8,-1,-1,1)).mean()
        endpoint.backward()
        report["endpoint_grad"] = gd = {}
        for name, p in model.named_parameters():
            if name in ("base.level.energy.layers.0.mlp.down_proj.weight", "memory.update.weight",
                        "memory.gate.weight", "memory.write.2.weight", "memory.weight.weight",
                        "memory.forecast.weight", "memory.query.weight", "memory.value.weight"):
                gd[name] = norm(name, p.grad)
        assert any(n.startswith("base.") for n in gd)
        if arm != "plain":
            assert len(gd) == 8
            gd["first_forecast"] = norm("first_forecast", out.targets[0][0].grad)
            for i, (z, _, size) in enumerate(out.writes):
                gd[f"write_{i}"] = norm("write", z.grad)
                assert float(size) > 0
        print("endpoint_only", gd)
        del out, state, endpoint
        timings = []
        for k in (1, 2, 4, 8):
            x, y = a[:PACK//k], b[:PACK//k]
            state = model.start(x, k)
            torch.cuda.synchronize()
            tic = time.perf_counter()
            for index in range(2):
                model.zero_grad(set_to_none=True)
                out = model(x, state)
                loss, stats = objective(out, y, arm)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                state = out.state.detach()
                assert not state.z.requires_grad
                assert bool(torch.isfinite(stats).all())
                del out, loss
            torch.cuda.synchronize()
            timings.append(dict(width=k, seconds=(time.perf_counter()-tic)/2, grad=float(grad),
                                loss=float(stats[0])))
        report.update(timings=timings, peak_bytes=torch.cuda.max_memory_allocated())
        reports[arm] = report
        print(arm, timings, report["peak_bytes"])
        del state, model
    save_json(run/"audit.json", dict(arms=reports, code=sources()))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
