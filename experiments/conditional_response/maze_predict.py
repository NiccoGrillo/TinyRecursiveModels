"""Fit fixed linear forecasts of later movement and test response correspondence."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PATH, SPACE = 5, 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entropy(p):
    return -(p * np.log(np.maximum(p, 1.e-30))).sum(1)


def alignment(left, right, movement):
    evidence = (left * movement).sum()
    return right * evidence


def features(cache, i):
    path = cache / f"maze-{i}.npz"
    with np.load(path) as data:
        p4, p6, p12 = [data[k] for k in ("p4", "p6", "p12")]
        response = data["response"]
        uid = str(data["input_hash"])
        pivot = int(data["pivot"])
        candidates = np.flatnonzero(data["opened"] & (np.arange(len(response)) != pivot))
        record = dict(id=i, sha=digest(path), uid=uid, pivot=pivot,
                      trials=json.loads(str(data["trials"])), observed_steps=int(data["steps"]),
                      seconds=float(data["seconds"]), halted=bool(data["halted"]))
    seed = int(hashlib.sha256(("maze-response-20261212/" + uid).encode()).hexdigest()[:16], 16)
    a, b = np.array_split(np.random.default_rng(seed).permutation(candidates), 2)
    assert not np.intersect1d(a, b).size and pivot not in a and pivot not in b
    change = p6[:, PATH] - p4[:, PATH]
    projection = alignment(response[a], response[b], change[a])
    assert np.array_equal(alignment(-response[a], -response[b], change[a]), projection)
    assert np.array_equal(alignment(-response[a], response[b], change[a]), -projection)
    target = (p12[:, PATH] - p6[:, PATH])[b]
    changed = (p12.argmax(1) != p6.argmax(1))[b]
    base = np.column_stack((p4[:, PATH], p4[:, SPACE], entropy(p4), p6[:, PATH], p6[:, SPACE], entropy(p6),
                            change, np.abs(change), p4[:, PATH] ** 2, p6[:, PATH] ** 2, p4[:, PATH] * p6[:, PATH]))
    means = np.broadcast_to(base[a].mean(0), (len(b), base.shape[1]))
    parent = np.column_stack((base[b], means))
    absolute = np.abs(response)
    unsigned = np.column_stack((parent, absolute[b], response[b] ** 2, np.full(len(b), absolute[a].mean()),
                                np.full(len(b), np.sqrt(np.mean(response[a] ** 2))), np.abs(projection)))
    arms = dict(parent=parent, unsigned=unsigned, signed=np.column_stack((unsigned, projection)),
                crossed=np.column_stack((unsigned, -projection)))
    for f in arms.values():
        assert np.isfinite(f).all()
    record.update(sites_a=len(a), sites_b=len(b), switches=int(changed.sum()),
                  max_response=float(absolute[b].max()), nonzero_response=int((absolute[b] > 0).sum()),
                  projection_norm=float(np.linalg.norm(projection)),
                  projected_nonzero=int((projection != 0).sum()),
                  positive_dot=bool((projection * target).sum() > 0))
    return dict(record=record, x=arms, y=target, changed=changed,
                rank=dict(entropy=entropy(p6)[b], divergence=absolute[b]))


def fit(rows, arm):
    """Equal mass per parent. Fit-only standardization, with a free intercept."""
    x = np.concatenate([r["x"][arm] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    weights = np.concatenate([np.full(len(r["y"]), 1 / (len(rows) * len(r["y"]))) for r in rows])
    mean = np.sum(weights[:, None] * x, axis=0)
    scale = np.sqrt(np.sum(weights[:, None] * (x - mean)**2, axis=0)).clip(1.e-10)
    intercept = np.sum(weights * y)
    z = (x - mean) / scale
    gram = np.einsum("ni,nj,n->ij", z, z, weights)
    rhs = np.einsum("ni,n,n->i", z, y - intercept, weights)
    beta = np.linalg.solve(gram + .001 * np.eye(z.shape[1]), rhs)
    assert np.isfinite(beta).all()
    return dict(beta=beta.tolist(), mean=mean.tolist(), scale=scale.tolist(), intercept=float(intercept))


def predict(x, model):
    return np.einsum("ij,j->i", (x - model["mean"]) / model["scale"], model["beta"]) + model["intercept"]


def score(row, models):
    estimates = dict(zero=np.zeros_like(row["y"]))
    for label, x in row["x"].items():
        model = models["signed" if label == "crossed" else label]
        estimates[label] = predict(x, model)
    record = row["record"]
    record["mse"] = {k:float(np.mean((estimate - row["y"]) ** 2)) for k, estimate in estimates.items()}
    for key in ("parent", "unsigned", "signed", "crossed"):
        row["rank"][key] = np.abs(estimates[key])
    record["top8_hits"] = {k:int(row["changed"][np.argsort(-values, kind="stable")[:8]].sum())
                           for k, values in row["rank"].items()}
    return record


def interval(values):
    if not values:
        return None
    diff = np.array(values)
    rng = np.random.default_rng(71213)
    draws = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    return dict(n=len(values), mean=diff.mean(), ci=np.quantile(draws, [.025, .975]).tolist(),
                positive=int((diff > 0).sum()), negative=int((diff < 0).sum()))


def summary(rows):
    mse = {arm:np.mean([r["mse"][arm] for r in rows]) for arm in rows[0]["mse"]}
    paired = {a + "_minus_" + b:interval([r["mse"][a] - r["mse"][b] for r in rows])
              for a,b in (("unsigned", "signed"), ("crossed", "signed"), ("parent", "unsigned"), ("parent", "signed"))}
    changed = [r for r in rows if r["switches"]]
    hits = {key:sum(r["top8_hits"][key] for r in changed) for key in rows[0]["top8_hits"]}
    recalls = {key:float(np.mean([r["top8_hits"][key] / r["switches"] for r in changed]))
               for key in hits} if changed else None
    diff = interval([(r["top8_hits"]["divergence"] - r["top8_hits"]["entropy"]) / r["switches"]
                     for r in changed])
    pass_gate = all(paired[k]["ci"][0] > 0 for k in ("unsigned_minus_signed", "crossed_minus_signed"))
    return dict(parents=len(rows), censored_before12=sum(r["observed_steps"] < 12 for r in rows),
                successful_pairs=sum(len(r["trials"]) == 2 and all(t["success"] for t in r["trials"]) for r in rows),
                nonzero_projection=sum(r["projection_norm"] > 0 for r in rows),
                positive_projection_target_dot=sum(r["positive_dot"] for r in rows),
                all_b=sum(r["sites_b"] for r in rows), switched=sum(r["switches"] for r in rows),
                any_switch=len(changed), hits=hits, mean_recall=recalls, divergence_minus_entropy_recall=diff,
                mse=mse, paired=paired, pass_gate=pass_gate, seconds=sum(r["seconds"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "maze_manifest.json").read_text())
    assert manifest["source"] == digest(HERE / "maze_extract.py")
    assert manifest["protocol"] == digest(HERE / "maze_protocol.md")
    train = [features(args.cache, i) for i in range(64, 128)]
    models = {k:fit(train, k) for k in ("parent", "unsigned", "signed")}
    held = [features(args.cache, i) for i in range(128, 192)]
    rows = [score(r, models) for r in train + held]
    assert len(set(r["uid"] for r in rows)) == 128
    result = dict(archive=manifest, source=digest(Path(__file__)), coefficients=models, rows=rows,
                  fit=summary(rows[:64]), held=summary(rows[64:]))
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    args.out.write_bytes(gzip.compress(raw, mtime=0))
    print(json.dumps(result["held"], indent=2))


if __name__ == "__main__":
    main()
