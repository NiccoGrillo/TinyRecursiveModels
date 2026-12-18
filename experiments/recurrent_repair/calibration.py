"""Descriptive statistics only on archived calibration readouts. No network calls."""
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    dataset = []
    ledger = json.loads(Path("bank-cluster.json").read_text())
    for name,file in ledger["raw"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==ledger["hashes"][file]
        part = Path(name).parent/"cal.npz"
        digest = hashlib.sha256(part.read_bytes()).hexdigest()
        assert digest==json.loads(Path(name).read_text())["parts"]["cal"]["sha"]
        with np.load(part,allow_pickle=False) as io:
            dataset.append(dict(io))
    data = {k:np.concatenate([x[k] for x in dataset]) for k in dataset[0]}
    y,h = data["y"],data["hist"]
    blank = data["x"]==1
    masses = np.take_along_axis(h,(y[:,None,:,None]-2).astype(int),3)[:,:,:,0]
    wrong = (h.argmax(3)+2!=y[:,None,:])&blank[:,None,:]
    normalized = masses/h.sum(3)
    avg = h[:,2:].mean(1)
    vote = np.take_along_axis(avg,(y[:,:,None]-2).astype(int),2)[:,:,0]/avg.sum(2)
    prior = data["prior"]!=y
    final = data["final"]!=y
    remain = data["confidence"]<.98
    out = {}
    for key,m in (("all",np.ones(len(y),bool)),("survivors",remain),("retired",~remain)):
        probes = {}
        for i,k in enumerate(("step6","step8","step10","A","B")):
            errors = wrong[m,i].sum(1)
            p = masses[m,i][blank[m]]
            probes[k] = dict(exact=int((errors==0).sum()),mean_wrong=round(float(errors.mean()),3),
                             ce=round(float(-np.log(p).mean()),5),
                             digit_ce=round(float(-np.log(normalized[m,i][blank[m]]).mean()),5))
        misses = wrong.all(1)&prior
        out[key] = dict(n=int(m.sum()),probes=probes,prior=int((~prior[m].any(1)).sum()),
                        vote_ce=round(float(-np.log(vote[m][blank[m]]).mean()),5),
                        post=int((data["post"][m]==y[m]).all(1).sum()),
                        final=int((~final[m].any(1)).sum()),final_error_mean=round(float(final[m].sum(1).mean()),3),
                        missing=int(misses[m].any(1).sum()),missing_mean=round(float(misses[m].sum(1).mean()),3))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
