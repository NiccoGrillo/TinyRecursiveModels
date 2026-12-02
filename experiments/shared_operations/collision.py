"""Learn a second discrete read from cases an existing message cannot distinguish."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bounded import cases
from .credit import Marginal
from .run import OUT, SEEDS, donors, score
from .signature import classes, fit_grouped


class FrozenPair(Marginal):
    def __init__(self, starter, frozen_index):
        super().__init__()
        self.starter = starter.requires_grad_(False)
        self.frozen_index = frozen_index

    def second(self, x, symbols):
        h = self.keys(x)
        read, weights = self.read(h, symbols, 1, self.roles[1])
        return read, weights

    def forward(self, x, symbols, operation):
        first, weights = self.starter.encode(x, symbols)
        second, second_weights = self.second(x, symbols)
        messages = torch.stack((first[:,self.frozen_index], second), 1)
        return self.decode(messages, operation), messages, torch.stack((weights[:,self.frozen_index],second_weights), 1)


def make_pairs(first, operation, label, parent):
    key = (first*2 + operation)*4 + label
    buckets = [np.flatnonzero(key == k) for k in range(32)]
    groups = list(itertools.product(range(32), range(2)))
    options = {(k, int(same)): np.concatenate(
        [buckets[k//4*4+y] for y in range(4) if (y == k%4) == bool(same)]
    ) for k, same in groups}
    if any(len(indices)==0 for indices in options.values()):
        # Only strata represented by an anchor need a partner.
        assert all(len(options[k, same]) for k in np.unique(key) for same in (0,1))
    for k in np.unique(key):
        assert all(len(set(parent[options[k,same]]))>1 for same in (0,1))
    return key, options


def draw_partners(rng, i, same, key, options, parent):
    j = np.empty(len(i), dtype=int)
    for loc, anchor in enumerate(i):
        pool = options[key[anchor], same[loc]]
        p = rng.choice(pool)
        while parent[p] == parent[anchor]:
            p = rng.choice(pool)
        j[loc] = p
    return j


def accuracy_mapping(codes, values, calibration):
    perms = np.asarray(list(itertools.permutations(range(4))))
    fit = (perms[:,codes[calibration]]==values[calibration]).mean(1)
    return perms[fit.argmax()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",type=int,choices=(7121,9457),required=True)
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, dirs = cases(args.split)
    x, symbols, o, y, parent, ab, op, target = data
    test = parent >= 480
    cal = (parent >= 400) & (parent < 480)
    fit = parent < 400
    donor = np.empty(test.sum(),int)
    placebo = np.empty((test.sum(),2),int)
    for g in range(4):
        idx = np.flatnonzero(dirs[test] == g)
        d, p = donors(parent[test][idx],ab[test][idx],op[test][idx])
        donor[idx],placebo[idx] = idx[d],idx[p]

    starter = fit_grouped(args.seed,x,symbols,o,y,classes(args.split,y))
    with np.load(OUT/f"signature-{args.split}-grouped.npz") as archive:
        _, rows = score(starter,data,donor,placebo)
        assert all(np.array_equal(v, archive[f"{args.seed}_{k}"]) for k,v in rows.items())
    with torch.no_grad():
        z,weights = starter.encode(x,symbols)
        frozen = int((weights[cal]*target[cal,0,None]).sum((0,2)).argmax())
        codes = z[:,frozen].argmax(1).numpy()
    mapping = accuracy_mapping(codes,ab[:,0],cal)
    first_rates = [float((mapping[codes[ix]]==ab[ix,0]).mean()) for ix in (fit,cal,test)]
    key,options = make_pairs(codes[fit],op[fit],y[fit].numpy(),parent[fit])
    first = F.one_hot(torch.tensor(codes),4).float()
    payload = dict(parent=parent[test], donor=donor, placebo=placebo, direction=dirs[test], frozen=codes[test])
    result = dict(split=args.split,seed=args.seed,first_reader=frozen,first_accuracy=first_rates,arms={})
    print(args.split,args.seed,"frozen",first_rates,flush=True)
    for arm in ("endpoint","collision","permuted"):
        rng = np.random.default_rng(args.seed+6503)
        label_rng = np.random.default_rng(4066)
        torch.manual_seed(args.seed+461)
        model = FrozenPair(starter,frozen)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.01)
        for step in range(2200):
            i = rng.integers(fit.sum(),size=128)
            same = rng.integers(2,size=len(i))
            j = draw_partners(rng,i,same,key,options,parent)
            batch = np.concatenate((i,j))
            model.temp = 1-.6*min(step/1500,1)
            right,_ = model.second(x[batch],symbols[batch])
            loss = model.expected_loss(first[batch],right,o[batch].argmax(1),y[batch])
            if arm != "endpoint":
                labels = same if arm == "collision" else label_rng.permutation(same)
                agreement = (right[:len(i)]*right[len(i):]).sum(1)
                loss = loss + F.binary_cross_entropy(agreement.clamp(1e-6,1-1e-6),torch.tensor(labels).float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.hard = True
        report,outcomes = score(model,data,donor,placebo,role=(0,1))
        with torch.no_grad():
            _,messages,_ = model(x[test],symbols[test],o[test])
            assert ((messages==0)|(messages==1)).all() and (messages.sum(-1)==1).all()
            assert torch.equal(messages[:,0],first[test])
        report["second_accuracy_best_permutation"] = max(float((np.asarray(p)[messages[:,1].argmax(1)]==ab[test,1]).mean()) for p in itertools.permutations(range(4)))
        report["by_direction"] = {k:[float(r[dirs[test]==g].mean()) for g in range(4)] for k,r in outcomes.items()}
        result["arms"][arm] = report
        payload.update({f"{arm}_{k}":correct for k,correct in outcomes.items()})
        print(args.split,args.seed,arm,{k:round(v["rate"],3) for k,v in report["metrics"].items()},flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    stem = args.out / f"{args.split}-{args.seed}"
    stem.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(stem.with_suffix(".npz"),**payload)


if __name__ == "__main__":
    main()
