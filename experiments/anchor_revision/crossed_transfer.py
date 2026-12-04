"""Count crossed conditional Sudoku literals and audit the complete-selection shortcut."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time

from experiments.parallel_hypotheses_worlds.independent_check import solve


HERE=Path(__file__).resolve().parent
WORLD=HERE.parent/"parallel_hypotheses_worlds"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def invariant(board):
    """Different fingerprints prove no standard Sudoku symmetry relates two puzzles.
    Equal fingerprints are conservatively excluded, without claiming isomorphism.
    """
    rows=sorted(sum(bool(v) for v in board[9*r:9*r+9]) for r in range(9))
    cols=sorted(sum(bool(board[i]) for i in range(c,81,9)) for c in range(9))
    rowcol=sorted((tuple(rows),tuple(cols)))
    boxes=sorted(sum(bool(board[(3*r+i)*9+3*c+j]) for i in range(3) for j in range(3))
                 for r in range(3) for c in range(3))
    colors=sorted(board.count(v) for v in range(1,10))
    return tuple(rowcol),tuple(boxes),tuple(colors)


def load(work,source):
    cohorts=[]
    for name,stem in (("training","training-"),("discovery",""),("fresh","new-")):
        path=work/(stem+"worlds-private.json");blob=path.read_bytes()
        assert digest(blob)==json.loads((WORLD/(stem+"manifest.json")).read_text())["pairs_sha256"]
        rows=json.loads(blob)
        for r in rows:
            r["fingerprint"]=invariant(r["board"])
            r["cohort"]=name
        cohorts.append(rows)
    ids=set(r["id"] for part in cohorts for r in part)
    assert len(ids)==sum(map(len,cohorts))
    # Attribute only these existing originals; ignore the source answer column.
    names=defaultdict(set);file_hash=hashlib.sha256()
    table=bytes.maketrans(b".0123456789",bytes([0,0,1,2,3,4,5,6,7,8,9]))
    with source.open("rb") as f:
        file_hash.update(next(f))
        for line in f:
            file_hash.update(line)
            family,question,_=line.split(b",",2)
            key=digest(question.translate(table))
            if key in ids:names[key].add(family.decode())
    assert file_hash.hexdigest()=="64b46674db0148e0d73a16346dadeb2b1c00824d3fca3f85b2ae7037f6b4b38e"
    for part in cohorts:
        for r in part:
            assert len(names[r["id"]])==1
            r["family"]=next(iter(names[r["id"]]))
    return cohorts


def audit(donors,recipients):
    by_id={d["id"]:d for d in donors}
    index=defaultdict(list)
    for d in donors:
        p=d["pivot"]
        for w,sol in enumerate(d["solutions"]):
            for q in range(81):
                if q!=p and not d["board"][q]:
                    index[p,sol[p],q].append((d,w))
    metrics=Counter()
    per_rec=[]
    used=set()
    for r in recipients:
        p=r["pivot"];choices=[];rworlds=set();bothmap=False
        for w,sol in enumerate(r["solutions"]):
            other=r["solutions"][1-w]
            for q,literal in enumerate(sol):
                if q==p or literal==other[q]:continue
                alternate=other[q]
                pool=[]
                neutral=[]
                for d,dw in index[p,sol[p],q]:
                    if d["fingerprint"]==r["fingerprint"] or d["family"]==r["family"]:continue
                    own,opp=d["solutions"][dw],d["solutions"][1-dw]
                    if any(v==s for v in (own,opp) for s in r["solutions"]): continue
                    if own[q]!=opp[q]:
                        pool.append((d,dw,own[q],opp[q],opp[p]))
                    else:
                        neutral.append((d,dw,own[q]))
                positives=[t for t in pool if t[2]==literal]
                negatives=[t for t in pool if t[2]!=literal]
                if not positives: continue
                metrics["literal_matches"]+=len(positives)
                rworlds.add(w)
                for d,dw,val,stale,other_digit in positives:
                    dual=(other_digit==other[p] and stale==alternate)
                    bothmap|=dual
                    independent=sorted((t for t in pool if t[0]["id"]!=d["id"]),
                                       key=lambda t:t[0]["id"])
                    remote=(q//9!=p//9 and q%9!=p%9 and (q//27,q%9//3)!=(p//27,p%9//3))
                    # Sorting uses only identifiers/pivot literal, never a neural outcome.
                    choices.append(dict(donor=d["id"],world=w,q=q,donor_world=dw,dual=dual,
                        outside_unit=remote,negative=bool(negatives),neutral=bool(neutral),
                        independent=bool(independent),independent_matches=bool(independent and independent[0][2]==literal),
                        stale_is_opposite=(stale==alternate),same_pivot_alternate=(other_digit==other[p]),
                        donor_family=d["family"]))
                    used.add(d["id"])
        if choices:
            metrics["parents"]+=1
            metrics["covered_worlds"]+=len(rworlds)
            for fld in ("dual","outside_unit","negative","neutral","independent","same_pivot_alternate","stale_is_opposite"):
                metrics["any_"+fld]+=any(c[fld] for c in choices)
            metrics["parents_both_worlds_covered"]+=len(rworlds)==2
            metrics["any_remote_plus_negative_plus_neutral"]+=any(c["outside_unit"] and c["negative"] and c["neutral"] for c in choices)
            # One deterministic positive tuple per parent, without preferring successful controls.
            c=min(choices,key=lambda t:(t["world"],t["q"],t["donor"]))
            w,q=c["world"],c["q"];target=r["solutions"][w]
            pboard=r["board"].copy();pboard[p]=target[p]
            qboard=r["board"].copy();qboard[q]=target[q]
            before=time.perf_counter()
            bank,_=solve(r["board"])
            selected=[candidate for candidate in bank if candidate[p]==target[p]]
            selected_q=[candidate for candidate in bank if candidate[q]==target[q]]
            sec=time.perf_counter()-before
            assert selected==[target]==selected_q and len(bank)==2
            assert any(target[i]!=r["solutions"][1-w][i] for i in range(81) if i not in (p,q))
            assert solve(pboard)[0]==solve(qboard)[0]==[target]
            conditional=pboard.copy();conditional[q]=target[q]
            assert solve(conditional)[0]==[target]
            conditional[q]=r["solutions"][1-w][q]
            assert not solve(conditional)[0]
            donor=by_id[c["donor"]]
            conditional[q]=donor["solutions"][1-c["donor_world"]][q]
            assert not solve(conditional)[0]
            metrics["pivot_and_stale_donor_unsatisfiable"]+=1
            metrics["bank_and_pivot_exact"]+=1;metrics["bank_and_literal_exact"]+=1
            metrics["pivot_and_opposite_literal_unsatisfiable"]+=1
            metrics["selected_with_independent"]+=c["independent"]
            metrics["selected_independent_matches"]+=c["independent_matches"]
            per_rec.append(dict(id=r["id"],cohort=r["cohort"],family=r["family"],
                witnessed_tuples=len(choices),worlds_covered=len(rworlds),chosen=c,
                extra_differing_cells=sum(a!=b for a,b in zip(*r["solutions"]))-2,bank_seconds=sec))
    metrics["unique_donors_used"]=len(used)
    return dict(n_donors=len(donors),n_recipients=len(recipients),eligible=dict(metrics),
                recipient_families=dict(Counter(r["family"] for r in recipients)),
                covered_families=dict(Counter(r["family"] for r in per_rec)),
                median_bank_ms=1000*statistics.median(r["bank_seconds"] for r in per_rec) if per_rec else None,
                witnesses=per_rec)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    donors,discovery,fresh=load(a.work,a.source)
    result={"source_sha":digest(Path(__file__).read_bytes()),"donor_families":dict(Counter(r["family"] for r in donors)),
            "discovery":audit(donors,discovery),"fresh":audit(donors,fresh)}
    # A single globally disjoint family partition, complementary to pairwise exclusions.
    only=lambda rows:[r for r in rows if r["family"]=="puzzles1_unbiased"]
    others=lambda rows:[r for r in rows if r["family"]!="puzzles1_unbiased"]
    result["globally_disjoint"]={k:audit(only(donors),others(rows)) for k,rows in
                                 (("discovery",discovery),("fresh",fresh))}
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print([(k,result[k]["eligible"]) for k in ("discovery","fresh")])


if __name__=="__main__":main()
