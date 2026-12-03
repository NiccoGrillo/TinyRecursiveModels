"""Select fresh Sudoku originals, certify outcomes and compare matched-work policies."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from experiments.adaptive_clues.feasibility import SOURCE_SHA, WORLD_FILES, select
from experiments.parallel_hypotheses_worlds.generate import digest, sha, valid

from .controlled import audit as controlled_audit


BUDGETS = (64,192,512)
CONTROLS = ("direct_positive","direct_balanced","lookahead","hybrid")
POLICIES = (*CONTROLS,"oracle","same_pivot_no_merge","oracle_no_merge")
ROUTES = {0:"",1:"common_direct",2:"open_cases_continuation",3:"case_refutation",4:"one_case_had_query"}


def statements(path, rows):
    """Send only puzzles and public query keys to the planner."""
    requests = []
    for uid,board,_,_ in rows:
        keys = [""]*81
        ranked = sorted(range(81),key=lambda i:digest(f"proof-cases/cell/{uid}/{i}"))
        for j,i in enumerate(ranked):
            keys[i]=str(j)
        digits = [str(int(digest(f"proof-cases/digit/{uid}/{i}")[:8],16)) for i in range(81)]
        keys_and_digits = " ".join(f"{a} {b}" for a,b in zip(keys,digits,strict=True))
        requests.append("".join(map(str,board))+" "+keys_and_digits)
    completed = subprocess.run([str(path)],input="\n".join(requests)+"\n",text=True,
                               check=True,capture_output=True)
    return completed.stdout.splitlines()


def certify(path, rows, *, node_limit=300_000):
    requests = ["".join(map(str,board))+f" 0 {node_limit}" for _,board,_,_ in rows]
    checked = subprocess.run([str(path),"2"],input="\n".join(requests)+"\n",text=True,
                             check=True,capture_output=True)
    for (_,board,answer,_),line in zip(rows,checked.stdout.splitlines(),strict=True):
        capped,_,count,*solutions=line.split()
        assert capped=="0" and count=="1" and len(solutions)==1
        exact=list(map(int,solutions[0]))
        assert exact==answer and valid(exact,board)


def read_row(row,line):
    uid,board,answer,family = row
    v=iter(map(int,line.split()))
    root,next_pivots=next(v),next(v)
    queries=[]
    for _ in range(8):
        i,initial = next(v),next(v)
        cell,value = divmod(i,9)
        value += 1
        assert board[cell]==0
        label = 1 if answer[cell]==value else -1
        assert initial in (0,label)
        queries.append(dict(cell=cell,candidate=value,root=initial,label=label))
    assert len({r["cell"] for r in queries})==8
    retrospective={}
    for budget in BUDGETS:
        retrospective[budget]=next(v)
        for q in queries:
            q[budget]={}
            for policy in POLICIES:
                verdict,work,pivot,route = next(v),next(v),next(v),next(v)
                assert verdict in (0,q["label"]), (uid,policy,q,verdict)
                assert 0<=work<=budget
                assert route in ROUTES
                q[budget][policy]=dict(certified=verdict!=0,work=work,pivot=pivot,route=ROUTES[route])
            if q[budget]["oracle"]["certified"] and not q["root"]:
                assert q[budget]["oracle"]["pivot"]==q[budget]["same_pivot_no_merge"]["pivot"]
    both_closed,refuted=next(v),next(v)
    assert both_closed+refuted==next_pivots
    assert next(v,None) is None
    return dict(id=uid,family=family,root_work=root,legal_pivots=next_pivots,
                closure_identity_cases=both_closed,closed_case_refutations=refuted,
                retrospective_work=retrospective,queries=queries)


def summarize(rows, budget):
    flags={method:np.array([[q[budget][method]["certified"] for q in r["queries"]] for r in rows])
           for method in POLICIES}
    root=np.array([[q["root"]!=0 for q in r["queries"]] for r in rows])
    affirmative=np.array([[q["label"]==1 for q in r["queries"]] for r in rows])
    merge_continuation=np.array([[q[budget]["oracle"]["route"]=="open_cases_continuation"
                                  for q in r["queries"]] for r in rows])
    states=np.random.default_rng(8117).integers(len(rows),size=(5000,len(rows)))
    def paired(a,b):
        delta=a.astype(float)-b
        boot=delta.mean(1)[states].mean(1)
        return dict(mean=float(delta.mean()),interval95=np.quantile(boot,[.025,.975]).tolist(),
                    parents_gain=int((delta>0).any(1).sum()),
                    parents_loss=int((delta<0).any(1).sum()),
                    gains=int((delta>0).sum()),losses=int((delta<0).sum()))
    oracle=flags["oracle"]
    separate=flags["same_pivot_no_merge"]
    contrasts={control:paired(oracle,flags[control]) for control in CONTROLS}
    merge=paired(oracle,separate)
    causal=(oracle & ~separate & merge_continuation)
    strict_parents=int(causal.any(1).sum())
    schedule=all(c["mean"]>=.05 and c["interval95"][0]>0 and c["parents_gain"]>=20 for c in contrasts.values())
    return dict(n=root.size,root=int(root.sum()),unresolved=int((~root).sum()),affirmative=int(affirmative.sum()),
                certified={k:int(m.sum()) for k,m in flags.items()},
                certified_unresolved={k:int((m&~root).sum()) for k,m in flags.items()},
                certified_true={k:int((m&affirmative).sum()) for k,m in flags.items()},
                certified_false={k:int((m&~affirmative).sum()) for k,m in flags.items()},
                oracle_routes={route:sum(q[budget]["oracle"]["route"]==route for r in rows for q in r["queries"])
                               for route in ROUTES.values() if route},
                oracle_recoveries=contrasts,matched_no_merge=merge,
                strict_open_continuation=int(causal.sum()),strict_open_parents=strict_parents,
                schedule_gate=schedule,shared_write_gate=schedule and strict_parents>=10 and merge["interval95"][0]>0,
                retrospective_work=sum(r["retrospective_work"][budget] for r in rows))


def main():
    p=argparse.ArgumentParser()
    for k in ("source","solver","training","membership","private","out","prior-audit","enumerator"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="+",required=True)
    a=p.parse_args()
    controlled=controlled_audit()
    excluded=[r["id"] for r in json.loads(a.prior_audit.read_text())["rows"]]
    rows=select(a,salt="proof-cases/audit/",excluded_originals=excluded)
    assert not (set(excluded)&{r[0] for r in rows})
    verify_start=perf_counter()
    certify(a.enumerator,rows)
    verify_seconds=perf_counter()-verify_start
    began=perf_counter()
    results=statements(a.solver,rows)
    runtime=perf_counter()-began
    ledger=[read_row(r,line) for r,line in zip(rows,results,strict=True)]
    exclusions=[a.training,a.membership,a.prior_audit,*a.exclude,*(a.private/(f+".json") for f in WORLD_FILES)]
    bundle = dict(source=SOURCE_SHA,solver_sha=sha(a.solver),enumerator_sha=sha(a.enumerator),parents=len(ledger),
                  source_exclusions={f.name:sha(f) for f in exclusions},controlled=controlled,
                  summary={b:summarize(ledger,b) for b in BUDGETS},
                  verified_two_case_fixed_points=sum(r["closure_identity_cases"] for r in ledger),
                  closed_single_case_refutations=sum(r["closed_case_refutations"] for r in ledger),
                  verification_seconds=verify_seconds,compiled_audit_wall_seconds=runtime,rows=ledger)
    a.out.write_text(json.dumps(bundle,indent=2)+"\n")
    print(json.dumps({k:v for k,v in bundle.items() if k!="rows"},indent=2))


if __name__=="__main__":
    main()
