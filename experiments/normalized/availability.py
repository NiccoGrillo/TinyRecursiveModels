"""Descriptive A2 replay. Run with the private outcome directory as argument."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from .paired import SEEDS, DRAWS, RNG, bootstrap

EVIDENCE = Path(__file__).parent/"evidence"


def summarize(root):
    benchmark = json.loads((EVIDENCE/"evaluate.json").read_text())
    first, chosen = benchmark["rows"]
    hashes, pairs = {}, {"exact":[], "strict":[]}
    for i,seed in enumerate(SEEDS):
        path, = root.glob(f"seed{seed}_*.npz")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert path.stem == f"seed{seed}_{digest}"
        hashes[seed] = digest
        with np.load(path,allow_pickle=False) as data:
            energy = data["energy"][-1]
            assert energy.shape==(1000,5) and np.isfinite(energy).all()
            pick = energy.argmin(1)
            for k,values in pairs.items():
                flags = data[k][-1]
                assert flags.dtype==np.bool_ and flags.shape==energy.shape
                a,b = flags[:,0],flags[np.arange(1000),pick]
                for x,r in ((a,first),(b,chosen)):
                    assert r["by_seed"][i]["seed"]==seed and r["by_seed"][i]["counts"][k]==x.sum()
                values.append(np.stack((a,b,flags.any(1))))
    results = {}
    for k,data in pairs.items():
        a,b,any_hit = np.stack(data,axis=1)
        diff = b.astype(int)-a.astype(int)
        results[k] = dict(available_by_seed=any_hit.sum(1).tolist(), available_pct=100*any_hit.mean(),
                          missed=int((any_hit & ~b).sum()),gains=int((diff>0).sum()),
                          losses=int((diff<0).sum()),delta_pp=100*diff.mean(),ci95=bootstrap(diff))
    return dict(seeds=list(SEEDS),layouts=1000,draws=DRAWS,rng=RNG,
                unit="maze with all three paired fits",outcome_sha=hashes,metrics=results)


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,allow_nan=False))
