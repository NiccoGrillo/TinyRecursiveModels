"""Descriptive audit of how better digit scores translate into whole grids.

The decision rules live in report.py. Nothing here selects a fit or a policy.
"""
import json
import numpy as np
from .report import (EVIDENCE, W, SEEDS, LEARNED, FIXED, SERIAL,
                     data_grid, ledger, masks, name, ROWS, contrast, totals)


def loads():
    return [w for result in ledger(*ROWS[2])[1] for w in result["waves"]]


def decimal(diff,count,draws):
    """Difference in per-blank log losses, averaging seeds before resampling."""
    m = diff.mean(0)
    samples = m[draws].sum(1)/count[draws].sum(1)
    return dict(delta=float(m.sum()/count.sum()),ci=np.percentile(samples,[2.5,97.5]).tolist())


def depth(waves,key):
    """Serial TRM rounds under the actual scheduling barriers, with parallel siblings.

    Full-width calls at a given round can still require several GPU dispatches.
    This logical count excludes reader depth and does not predict latency.
    """
    group = "serial" if key==SERIAL else "joint"
    work = np.array([w[group]["policies"][key]["work"] for w in waves])
    full = (work-6)//4
    ongoing = 6+4*(full//2)
    rounds = ongoing+2*((full+1)//2)
    if key==SERIAL:
        rounds += 2*(work>=8)
    assert np.all(rounds<=work)
    return dict(active=int(work.sum()),deepest_parent=int(ongoing.max()),
                mean_parent=float(ongoing.mean()),mean_rounds=float(rounds.mean()),
                max_rounds=int(rounds.max()),full_limit=int((work==126).sum()),
                mean_logical_wave_max=float(rounds.max(1).mean()))


def differences(waves):
    m = masks(waves)
    draws = np.random.default_rng(18181).integers(0,W,(10000,W))
    hard = m["hard"][None]
    count = np.array([w["joint"]["blanks"] for w in waves])
    def rows(k):
        return [[w["joint"]["policies"][name(k,s)] for w in waves] for s in SEEDS]
    def nll(k):
        return np.array([[v["nll"] for v in group] for group in rows(k)])
    a = data_grid(waves,"paired")
    losses = nll("paired")
    baseline = data_grid(waves,"frozen")["correct"]
    secondary = {k:contrast(data_grid(waves,k)["correct"]-baseline,m["all"],draws)
                 for k in ("avoid","rotate",SERIAL)}
    schedule = {k:depth(waves,k) for k in ("frozen","paired-101","guesses-101","rotate",SERIAL)}
    out = {}
    witness = hard & (a["hit"]!=0) & (a["post"]!=0) & (a["correct"]!=0)
    # The stringent witness was specified for seed 101. Also show its frequency
    # at the two other seeds, keeping original boards paired throughout.
    for k in (*FIXED,*LEARNED):
        b = a if k=="paired" else data_grid(waves,k)
        if k in ("frozen","guesses","proxy","first","second","mean","range","unbound","crossed"):
            witness &= (b["hit"]==0)&(b["correct"]==0)
        flow = {}
        for f in ("exact_input","hit","post","correct"):
            flow[f] = totals(b[f]*hard)
        flow["right_discarded"] = totals((b["hit"]>b["post"])&hard)
        flow["lost_later"] = totals((b["post"]>b["correct"])&hard)
        flow["found_later"] = totals((b["post"]<b["correct"])&hard)
        flow["wrong_guess_success"] = totals((b["hit"]>b["exact_input"])&hard)
        flow["right_guess_failure"] = totals((b["hit"]<b["exact_input"])&hard)
        # Both outcomes are charged. Count unique contributions before selection.
        overlap = []
        for group in rows(k):
            counts = np.zeros(4,dtype=np.int64)
            for j,record in enumerate(group):
                ok = np.asarray(record["exact"],dtype=int)
                mask = m["hard"][j,waves[j]["joint"]["ids"]]
                counts += np.bincount((ok[0]+2*ok[1])[mask],minlength=4)
            overlap.append(counts)
        for label,v in zip(("neither","only_a","only_b","both"),np.array(overlap).T,strict=True):
            flow[label] = v.tolist()
        assert np.array_equal(np.array(flow["only_a"])+flow["only_b"]+flow["both"],flow["hit"])
        assert np.array_equal(np.array(flow["exact_input"])-flow["right_guess_failure"]+
                              flow["wrong_guess_success"],flow["hit"])
        assert np.array_equal(np.array(flow["hit"])-flow["right_discarded"],flow["post"])
        assert np.array_equal(np.array(flow["post"])-flow["lost_later"]+flow["found_later"],flow["correct"])
        d = a["correct"]-b["correct"]
        row = dict(flow=flow,proposal=contrast(a["exact_input"]-b["exact_input"],m["hard"],draws))
        if k not in ("avoid","rotate"):
            row["digit_loss"] = decimal(losses-nll(k),count,draws)
            # All actions, eligibility and archives up to the second trial agree.
            changed = np.zeros_like(d,dtype=bool)
            for i,group in enumerate(rows("paired")):
                for j,q in enumerate(group):
                    changed[i,j,waves[j]["joint"]["ids"]] = q["changed"][k]
            assert not np.any((d!=0)&~m["eligible"][None])
            stable = ~changed&(d!=0)
            row.update(unchanged_wins=totals(stable&(d>0)),unchanged_losses=totals(stable&(d<0)),
                       changed_failed=totals(changed&hard))
            # With an unchanged action, another row in this same pool must
            # have changed, and the budget assigned to this row must differ.
            assert not (stable.reshape(3,W,-1,64).any(3)&~changed.reshape(3,W,-1,64).any(3)).any()
            wa,wb = (np.array([[v["work"] for v in group] for group in rows(r)]) for r in ("paired",k))
            assert not (stable&(wa==wb)).any()
        row["other_net"] = totals(d*~hard)
        row["through_archive"] = totals((a["post"]>b["post"])&(d>0)&hard)
        row["reverse_archive"] = totals((a["post"]<b["post"])&(d<0)&hard)
        out[k] = row
    examples = np.flatnonzero(witness[0].reshape(-1))
    first = next((w["examples"]["consequential"]["index"] for w in waves if "consequential" in w["examples"]),None)
    assert first==(int(examples[0]) if len(examples) else None)
    skip = sum(w["serial"]["first"]-w["serial"]["second"] for w in waves)
    return dict(eligible_blanks=int(count.sum()),stricter_witness=totals(witness),
                minus_frozen=secondary,schedule=schedule,
                first_index=first,first_trials=sum(w["joint"]["first"] for w in waves),
                serial_skips=skip,serial_eligible=sum(len(w["serial"]["ids"]) for w in waves),policies=out)


if __name__=="__main__":
    result = differences(loads())
    (EVIDENCE/"diagnostics.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="policies"})
    for k,v in result["policies"].items():
        print(k,v["flow"]["exact_input"],v["flow"]["right_discarded"],
              v["flow"]["lost_later"],v["flow"]["found_later"],v.get("digit_loss",{}).get("delta"))
