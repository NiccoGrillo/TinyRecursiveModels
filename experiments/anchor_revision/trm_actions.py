"""Matched hidden-state interventions on one token in a frozen Sudoku TRM."""
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.anchor_revision.trm_data import parser, setup, warm
from experiments.decision_stability.model import State, sha256


def scores(z):
    z = z.astype(np.float32)
    s = np.where(z < 0, 1 / (1 + np.maximum(-z, 0)), 1 + z)
    p = s / s.sum(-1, keepdims=True)
    s = np.exp(z - z.max(-1, keepdims=True))
    return p, s / s.sum(-1, keepdims=True)


def describe(z, x):
    p, soft = scores(z)
    top = z.argmax(-1)
    blank = x == 1
    eligible = blank & (top[:, -1] >= 2) & (top[:, -3:] == top[:, -1:]).all(1)
    conf = p.max(-1)
    entropy = -(p * np.log(np.maximum(p, 1.e-30))).sum(-1)
    sorted_z = np.sort(z.astype(np.float32), axis=-1)
    margin = sorted_z[..., -1] - sorted_z[..., -2]
    change = (top[:, 1:] != top[:, :-1]).astype(np.float32)
    local = np.concatenate((conf, entropy, np.log1p(margin), change), axis=1)
    global_features = (local * blank[:, None, :]).sum(-1) / blank.sum(-1, keepdims=True)
    features = np.concatenate((local, np.broadcast_to(global_features[:, :, None], local.shape)), axis=1)
    return eligible, features.transpose(0, 2, 1), top[:, -1], conf[:, -1], soft[:, -1].max(-1)


def risk_head(train):
    eligible, features, pred, _, _ = describe(train["logits"], train["x"])
    x = features[eligible]
    mean, sd = x.mean(0), x.std(0).clip(.01)
    a = torch.tensor((x - mean) / sd, dtype=torch.float64)
    y = torch.tensor((pred != train["y"])[eligible], dtype=torch.float64)
    w = torch.zeros(a.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=90, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a @ w + b, y) + .005 * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(mean=mean, sd=sd, w=w.detach().numpy(), b=b.item())


def sites(z, x, y, head):
    valid, features, pred, confidence, soft = describe(z, x)
    risk = ((features - head["mean"]) / head["sd"]) @ head["w"] + head["b"]
    result = {}
    for name, ranks, mask in (("confidence", confidence, valid), ("risk", risk, valid),
                              ("oracle", confidence, valid & (pred != y))):
        idx = np.where(mask, ranks, -np.inf).argmax(1)
        result[name] = (idx, mask.any(1))
    return result, pred, confidence, soft


def make_edit(base, logits, indices, active, direction, weight, prefix, noise):
    """Minimum Euclidean norm for a score change, or norm-matched null-space noise."""
    rows = np.arange(len(indices))
    s = base.z_H[:, prefix:].float().cpu().numpy()
    z = logits[rows, indices].astype(np.float64)
    order = np.argsort(-z, axis=1, kind="stable")
    top = order[:, 0]
    margin = z[rows, top] - z[rows, order[:, 1]]
    pinv = np.linalg.pinv(weight)
    delta = -.75 * margin[:, None] * pinv[:, top].T
    length = np.linalg.norm(delta, axis=1)
    if direction == "strengthen":
        delta *= -1
    if direction == "null":
        null = noise - (noise @ weight.T) @ pinv.T
        delta = null * (length / np.linalg.norm(null, axis=1))[:, None]
    active = active & (margin > 0)
    delta[~active] = 0
    change = torch.as_tensor(s[rows, indices] + delta, device=base.z_H.device, dtype=base.z_H.dtype)
    new_high = base.z_H.clone()
    ids = torch.as_tensor(indices + prefix, device=new_high.device)
    new_high[torch.arange(len(ids), device=ids.device), ids] = change
    realized = change.float().cpu().numpy() - s[rows, indices]
    return State(new_high, base.z_L), np.linalg.norm(realized, axis=1), margin, active


def interval(diff):
    rng = np.random.default_rng(7102)
    diff = np.asarray(diff, float)
    rep = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    return [float(v) for v in np.quantile(rep, [.025, .975])]


def write_report(rows, timings, args, name):
    summary = {}
    for name2 in rows[0]["arms"]:
        counts = {}
        for t in [9, 12, 16]:
            key = str(t)
            pairs = [(r["arms"][name2][key], r["arms"]["native"][key]) for r in rows]
            counts[key] = dict(exact=sum(p["exact"] for p, _ in pairs),
                gained=sum(p["exact"] and not n["exact"] for p, n in pairs),
                lost=sum(n["exact"] and not p["exact"] for p, n in pairs),
                new_correct_other=sum(p["other_fixed_vs_native"] for p, _ in pairs),
                new_wrong_other=sum(p["other_damaged_vs_native"] for p, _ in pairs))
        summary[name2] = counts
    delta = [int(r["arms"]["risk-dampen"]["16"]["exact"])-int(r["arms"]["risk-null"]["16"]["exact"]) for r in rows]
    dose = {}
    for which in ("risk", "oracle", "confidence"):
        eligible = [r["sites"][which] for r in rows if r["sites"][which]["active"]]
        dose[which] = dict(n=len(eligible), wrong=sum(v["wrong"] for v in eligible),
            mean_stablemax=np.mean([v["stablemax"] for v in eligible]).item() if eligible else None,
            median_norm=float(np.median([v["dampen"]["norm"] for v in eligible])) if eligible else None,
            cast_failures=sum(v["dampen"]["rejected"] for v in eligible),
            max_null_logit_change=max((v["null"]["max_logit_change"] for v in eligible),default=None))
    payload = dict(n=len(rows), arms=summary, primary_difference=float(np.mean(delta)),
        primary_ci=interval(delta), sites=dose, seconds=timings,
        source=sha256(__file__), extraction_source=sha256(Path(__file__).with_name("trm_data.py")),
        weights=sha256(args.weights), data=sha256(args.data), torch=torch.__version__, device=args.device)
    (args.out / (name + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
    with gzip.open(args.out / (name + "-parents.json.gz"), "wt") as f:
        json.dump(rows, f, separators=(",", ":"))


def run():
    p = parser()
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    adapter, _ = setup(args)
    torch.set_num_threads(2)
    head = risk_head(np.load(args.cache / "fit.npz"))
    data = np.load(args.cache / "dev.npz")
    rows = []
    start = time.monotonic()
    weight = adapter.inner.lm_head.weight.detach().float().cpu().numpy().astype(np.float64)
    # Native BF16 forward uses the cast readout matrix.
    weight = torch.tensor(weight).bfloat16().float().numpy().astype(np.float64)
    with torch.inference_mode():
        for off in range(0, len(data["x"]), args.batch):
            sl = slice(off, off + args.batch)
            x, y, ids = (data[k][sl] for k in ("x", "y", "ids"))
            state, batch, z = warm(adapter, x, args.device)
            if not np.array_equal(z, data["logits"][sl]):
                raise RuntimeError("Warm readouts differed from the archived extraction.")
            chosen, native_pred, confidence, soft = sites(z, x, y, head)
            records = [dict(id=str(uid), arms={}, sites={}) for uid in ids]
            idx = np.arange(len(x))
            base_scores = z[:, -1].astype(np.float32)
            def future(s):
                result = {}
                for t in range(9, 17):
                    s, logits = adapter.step(s, batch)
                    if t in (9, 12, 16):
                        result[t] = logits.argmax(-1).cpu().numpy()
                return result
            native = future(state)
            for i, r in enumerate(records):
                r["arms"]["native"] = {str(t):dict(exact=bool((pred[i] == y[i]).all()),
                    other_fixed_vs_native=0,other_damaged_vs_native=0) for t,pred in native.items()}
            noise = np.stack([np.random.default_rng(int(str(uid)[:16], 16)).normal(size=weight.shape[1]) for uid in ids])
            for selector, (pos, active) in chosen.items():
                for i, r in enumerate(records):
                    j = pos[i]
                    r["sites"][selector] = dict(pos=int(j) if active[i] else None,active=bool(active[i]),
                        wrong=bool(native_pred[i,j] != y[i,j]),stablemax=float(confidence[i,j]),softmax=float(soft[i,j]))
                for direction in ("dampen", "null", "strengthen"):
                    edited, norm, margin, applies = make_edit(state, base_scores, pos, active, direction,
                        weight, adapter.inner.puzzle_emb_len, noise)
                    changed = adapter.readout(edited).float().cpu().numpy()[idx, pos]
                    before = base_scores[idx, pos]
                    order = np.argsort(-before, axis=1, kind="stable")
                    new_margin = changed[idx,order[:,0]] - changed[idx,order[:,1]]
                    reject = (changed.argmax(-1) != before.argmax(-1)) | (applies & (norm == 0))
                    if reject.any():
                        mask = torch.as_tensor(reject, device=args.device)[:,None,None]
                        edited = State(torch.where(mask, state.z_H, edited.z_H),state.z_L)
                    endpoints = future(edited)
                    for i, r in enumerate(records):
                        r["sites"][selector][direction] = dict(norm=float(norm[i]),margin=float(margin[i]),
                            new_margin=float(new_margin[i]),rejected=bool(reject[i]),
                            max_logit_change=float(np.abs(changed[i]-before[i]).max()))
                        outcomes = {}
                        for t, pred in endpoints.items():
                            other = (x[i] == 1).copy()
                            if active[i]:
                                other[pos[i]] = False
                            before_ok = native[t][i] == y[i]
                            after_ok = pred[i] == y[i]
                            outcomes[str(t)] = dict(exact=bool(after_ok.all()),
                                other_fixed_vs_native=int((other & ~before_ok & after_ok).sum()),
                                other_damaged_vs_native=int((other & before_ok & ~after_ok).sum()))
                        r["arms"][selector + "-" + direction] = outcomes
            rows.extend(records)
            if len(rows) % 64 == 0:
                print("completed",len(rows),flush=True)
    write_report(rows, time.monotonic()-start, args, "trm-actions")


if __name__ == "__main__":
    run()
