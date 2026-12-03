"""Train the first-pivot ranker and evaluate the whole conditional-memory workload."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments.adaptive_clues.feasibility import SOURCE_SHA, WORLD_FILES, select
from experiments.parallel_hypotheses_worlds.generate import digest, sha
from experiments.proof_by_cases.audit import certify

from .controlled import audit as check_mechanism


SEEDS = (17,43,107)
RATES = (.01,.03)
BUDGETS = (4096,12288,32768)
POLICIES = ("root","direct","serial_memory","paired_common","paired_memory","learned","learned_common")
FIELDS = ("ticks","scans","checked","fired","admitted","audit_supported","strict_both","one_sided")


def public_requests(rows):
    requests=[]
    for uid,x,_,_ in rows:
        order=sorted(range(81),key=lambda i:digest(f"conditional-memory/query/{uid}/{i}"))
        rank=[0]*81
        for j,i in enumerate(order):
            rank[i]=j
        cells=[f"{rank[i]} {int(digest(f'conditional-memory/digit/{uid}/{i}')[:8],16)}"
               for i in range(81)]
        requests.append("".join(map(str,x))+" "+" ".join(cells))
    return "\n".join(requests)+"\n"


def run(executable, requests, *flags):
    return subprocess.run([str(executable),*map(str,flags)],input=requests,text=True,
                          check=True,capture_output=True).stdout.splitlines()


def labels(lines):
    out=[]
    for line in lines:
        n,_,rest=line.partition(" ")
        k=int(n)
        a=np.fromstring(rest,sep=" ",dtype=np.float64).reshape(k,9)
        assert (a[:,8]>=0).all() and (a[:,8]<=16).all()
        out.append(a)
    return out


def calibration(model, expert):
    wi=model[0].weight.detach().numpy().astype(np.float64)
    bi=model[0].bias.detach().numpy().astype(np.float64)
    wo=model[2].weight.detach().numpy().ravel().astype(np.float64)
    bo=float(model[2].bias.detach().item())
    counts=[]
    for group in expert:
        if not len(group):
            counts.append(16)
            continue
        hidden=np.tile(bi,(len(group),1))
        for i in range(8):
            hidden += group[:,i,None]*wi[:,i]
        score=np.full(len(group),bo)
        for i in range(16):
            score += np.tanh(hidden[:,i])*wo[i]
        pick=int(score.argmax())
        counts.append(int(group[pick,8]))
    return sum(counts)


def fit(train, dev, weights):
    torch.set_num_threads(1)
    useful=[r for r in train if len(r)]
    feature=torch.tensor(np.concatenate([r[:,:8] for r in useful]),dtype=torch.float32)
    answer=torch.tensor(np.concatenate([(r[:,8]-r[0,8])/16 for r in useful]),dtype=torch.float32)
    influence=torch.tensor(np.concatenate([np.full(len(r),1./len(r)) for r in useful]),dtype=torch.float32)
    attempts=[]
    winner,best=None,-1
    for seed in SEEDS:
        for rate in RATES:
            torch.manual_seed(seed)
            model=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,1))
            opt=torch.optim.Adam(model.parameters(),lr=rate)
            for _ in range(240):
                opt.zero_grad(set_to_none=True)
                objective=(((model(feature).squeeze(-1)-answer)**2)*influence).sum()/influence.sum()
                objective.backward()
                opt.step()
            dev_score=calibration(model,dev)
            attempts.append(dict(seed=seed,rate=rate,calibrated_proofs=dev_score,mse=float(objective.detach())))
            if dev_score>best:
                winner,best=model,dev_score
    vector=np.concatenate([winner[0].weight.detach().numpy().T.ravel(),
                           winner[0].bias.detach().numpy(),
                           winner[2].weight.detach().numpy().ravel(),
                           winner[2].bias.detach().numpy()])
    np.savetxt(weights,vector,fmt="%.17g")
    return dict(parameters=len(vector),attempts=attempts,configuration=max(attempts,key=lambda t:t["calibrated_proofs"]),
                training_pivots=len(feature),training_eligible=len(useful),weights=vector.tolist(),
                calibration_heuristic=sum(int(r[0,8]) if len(r) else 16 for r in dev),
                calibration_oracle=sum(int(r[:,8].max()) if len(r) else 16 for r in dev))


def read_record(parent,line):
    uid,board,solution,family=parent
    xs=iter(map(int,line.split()))
    row=dict(id=uid,family=family,root_scans=next(xs),chosen_pivot=next(xs),policies={})
    qs=[next(xs) for _ in range(16)]
    pairs=[divmod(q-1,9) for q in qs]
    assert len({i for i,d in pairs})==16 and all(board[i]==0 for i,d in pairs)
    labels=[1 if solution[i]==d+1 else -1 for i,d in pairs]
    row.update(query=qs,labels=labels)
    for work in BUDGETS:
        trials={}
        for policy in POLICIES:
            stats={field:next(xs) for field in FIELDS}
            assert 0<=stats["ticks"]<=work
            values=[next(xs) for _ in qs]
            assert all(v in (0,y) for v,y in zip(values,labels,strict=True)), (uid,policy,values,labels)
            trials[policy]=dict(**stats,certificates=values)
        row["policies"][work]=trials
    assert next(xs,None) is None
    return row


def summarize(rows,budget):
    outcomes={p:np.array([[v!=0 for v in row["policies"][budget][p]["certificates"]] for row in rows])
              for p in POLICIES}
    boot=np.random.default_rng(8117).integers(len(rows),size=(5000,len(rows)))
    def paired(a,b):
        delta=a.astype(float)-b
        bootstrap=delta.mean(1)[boot].mean(1)
        return dict(gains=int((delta>0).sum()),losses=int((delta<0).sum()),mean=float(delta.mean()),
                    parents_gain=int((delta>0).any(1).sum()),interval95=np.quantile(bootstrap,[.025,.975]).tolist())
    rivals=("direct","serial_memory","paired_common","paired_memory")
    comparisons={p:paired(outcomes["learned"],outcomes[p]) for p in rivals}
    strict=sum(row["policies"][budget]["learned"]["strict_both"]>0 for row in rows)
    total=outcomes["root"].size
    return dict(queries=total,certified={p:int(a.sum()) for p,a in outcomes.items()},
                whole_workloads={p:int(a.all(1).sum()) for p,a in outcomes.items()},
                actually_used={p:{k:int(sum(r["policies"][budget][p][k] for r in rows)) for k in FIELDS}
                               for p in POLICIES},
                paired_learning=comparisons,memory_vs_common=paired(outcomes["paired_memory"],outcomes["paired_common"]),
                serial_memory_vs_direct=paired(outcomes["serial_memory"],outcomes["direct"]),
                learned_same_pivot_cache_effect=paired(outcomes["learned"],outcomes["learned_common"]),
                strict_parents=strict,
                joint_gate=(strict>0 and all(v["mean"]>=.05 and v["interval95"][0]>0 and v["parents_gain"]>=20
                                             for v in comparisons.values())))


def main():
    p=argparse.ArgumentParser()
    for k in ("source","solver","training","membership","private","out","prior-audit",
              "proof-audit","enumerator","weights"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="+",required=True)
    a=p.parse_args()
    controlled=check_mechanism()
    excluded=set()
    for path in (a.prior_audit,a.proof_audit):
        excluded.update(r["id"] for r in json.loads(path.read_text())["rows"])
    sample=select(a,salt="conditional-memory/v1/",excluded_originals=sorted(excluded),count=768)
    train,dev,hold=sample[:384],sample[384:512],sample[512:]
    certify(a.enumerator,sample,node_limit=3_000_000)
    begin=perf_counter()
    fit_rows=labels(run(a.solver,public_requests(train+dev),"labels"))
    assert len(fit_rows)==512
    print("512 fitting and calibration workloads labeled",flush=True)
    learning=fit(fit_rows[:384],fit_rows[384:],a.weights)
    training_seconds=perf_counter()-begin
    print("selected",learning["configuration"],flush=True)
    # Publish the selection in a separate local artifact before invoking fresh test execution.
    lock=a.out.with_name("ranker-lock.json")
    lock.write_text(json.dumps(dict(learning=learning,weight_sha=sha(a.weights)),indent=2)+"\n")
    dev_verification=run(a.solver,public_requests(dev),"evaluate",a.weights,POLICIES.index("learned"))
    assert sum(map(int,dev_verification))==learning["configuration"]["calibrated_proofs"]
    requests=public_requests(hold)
    all_lines=run(a.solver,requests,"evaluate",a.weights)
    rows=[read_record(r,line) for r,line in zip(hold,all_lines,strict=True)]
    counts={budget:summarize(rows,budget) for budget in BUDGETS}
    print("256 final workloads verified",flush=True)
    # The timing run excludes certificate enumeration, intervention replays, and other policies.
    clocks={p:[] for p in POLICIES}
    order=np.random.default_rng(5674)
    for _ in range(3):
        for i in order.permutation(len(POLICIES)):
            start=perf_counter()
            check=run(a.solver,requests,"evaluate",a.weights,i)
            clocks[POLICIES[i]].append(perf_counter()-start)
            observed=list(map(int,check))
            expected=[sum(x!=0 for x in row["policies"][12288][POLICIES[i]]["certificates"]) for row in rows]
            assert observed==expected
    bins={}
    for family in sorted({r["family"] for r in rows}):
        subset=[r for r in rows if r["family"]==family]
        bins[family]=dict(parents=len(subset),confirmed=summarize(subset,12288)["certified"])
    excluded_files=[a.training,a.membership,a.prior_audit,a.proof_audit,*a.exclude,
                   *(a.private/(f+".json") for f in WORLD_FILES)]
    payload=dict(source=SOURCE_SHA,solver_sha=sha(a.solver),enumerator_sha=sha(a.enumerator),
                 exclusions={f.name:sha(f) for f in excluded_files},
                 fit_ids=[r[0] for r in train],calibration_ids=[r[0] for r in dev],learning=learning,
                 training_cpu_seconds=training_seconds,weight_sha=sha(a.weights),controlled=controlled,
                 timing_seconds=clocks,summary=counts,families=bins,rows=rows)
    a.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":
    main()
