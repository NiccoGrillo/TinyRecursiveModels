"""Exploratory contrasts from sealed FPRM decisions and correctness flags only.

Run python -m experiments.family_transfer.diagnostic --out PATH from the repository root.
"""
import argparse
from pathlib import Path

import numpy as np

from . import report, transfer
from .controls import BATCH, CLOCKS, CONTROLS, LANES, METHODS, SEEDS, require


HERE = Path(__file__).resolve().parent
ROOT = HERE/"evidence"
JOBS = ("9716956", "9717122", "9719749")
VIEWS = ("identity", "ccw90", "ccw180", "ccw270", "flip_lr",
         "flip_lr_ccw90", "flip_lr_ccw180", "flip_lr_ccw270")
METRICS = ("strict", "exact")
FIXED = ("identity", *CONTROLS)
READER = METHODS.index("no_energy")


def verified():
    """Rebuild and compare the locked report. Independently bind the training receipt."""
    roots = [ROOT/"jobs"/job for job in JOBS]
    reference = report.report(roots[0], roots[1:])
    require(reference == transfer.load(ROOT/"report.json"), "locked report differs from archived flags")
    sources = reference["sources"]
    require([sources["preflight_job"], *[v["job"] for v in sources["halves"]]] == list(JOBS),
            "unexpected preflight or half ordering")
    fit = HERE.parent/"replication"/"evidence"/"jobs"/transfer.FIT/"train"/transfer.FIT/"done.json"
    receipt = transfer.load(fit, transfer.RECEIPT)
    weights = {f"{r['seed']}_{r['arm']}_{r['steps']}.pt":r["ema_sha"] for r in receipt["fits"]}
    require(all(weights[k] == v for k,v in sources["config"]["ema"].items()),
            "reported EMA differs from archived fit")
    rows = []
    for path,metadata in zip(roots[1:], sources["halves"], strict=True):
        require((path/"sealed.json").is_file(), "missing seal")
        transfer.checked(path/"groups.npz", metadata["groups_sha"])
        with np.load(path/"groups.npz",allow_pickle=False) as rec:
            rows.append(dict(rec))
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return data, dict(report_sha=transfer.digest(ROOT/"report.json"), fit_sha=transfer.RECEIPT,
                      table_sha=sources["table_sha"], halves=sources["halves"])


def outcomes(flags, choice):
    """Gather [layout, method, fit] from [layout, view]."""
    return np.take_along_axis(flags[:,None,:],choice,axis=-1)


def comparison(x, y):
    # These are descriptive contrasts. Do not assign new pass or fail criteria.
    result = report.paired(x,y)
    result.pop("criterion")
    result.update(discordant_layouts=int((x != y).any(1).sum()),
                  layouts_with_both_signs=int(((x & ~y).any(1) & (y & ~x).any(1)).sum()))
    return result


def distribution(values, maximum):
    return np.bincount(values.astype(np.int64), minlength=maximum+1).tolist()


def by_identity(strict, exact, selected, matched):
    strata = {"strict":strict[:,0], "not_strict":~strict[:,0],
              "exact":exact[:,0], "strict_other":strict[:,0] & ~exact[:,0]}
    results = {}
    for name, mask in strata.items():
        results[name] = dict(layouts=int(mask.sum()), any_strict=int(strict[mask].any(1).sum()),
            any_exact=int(exact[mask].any(1).sum()), returned_strict=selected[mask].sum(0).tolist(),
            returned_exact=matched[mask].sum(0).tolist(),
            returned_other_shortest=(selected[mask] & ~matched[mask]).sum(0).tolist(),
            failed=(~selected[mask]).sum(0).tolist())
    return results


def horizon(strict, exact, choice, first):
    primary = choice[:,READER]
    selected = outcomes(strict,choice)[:,READER]
    matched = outcomes(exact,choice)[:,READER]
    consensus = outcomes(strict,choice)[:,METHODS.index("consensus"),0]
    available = strict.any(1)
    missed = available[:,None] & ~selected
    missed_any = missed.any(1)
    multiplicity = (first[:,None,:] == primary[...,None]).sum(2)
    require((multiplicity >= 1).all(), "invalid reader selection")
    def orientation(flags):
        base = flags[:, :1]
        pair = flags[:,[0,4]].any(1)
        return dict(correct=flags.sum(0).tolist(),
                    gains_over_identity=(flags & ~base).sum(0).tolist(),
                    losses_to_identity=(~flags & base).sum(0).tolist(),
                    available=int(flags.any(1).sum()),
                    identity_or_flip=int(pair.sum()),
                    additional_from_other_six=int((~pair & flags.any(1)).sum()))
    return dict(
        per_view=dict(strict=orientation(strict), exact=orientation(exact),
                      picked_per_fit=[distribution(row,LANES-1) for row in primary.T],
                      exact_picks_pooled=distribution(primary[matched],LANES-1)),
        identity_strata=by_identity(strict,exact,selected,matched),
        strict_failures=dict(
            no_solution_in_bank=int((~available).sum()),
            missed_by_fit=missed.sum(0).tolist(),
            layouts_with_any_miss=int(missed_any.sum()),
            missed_layouts_by_number_of_successful_views=distribution(
                strict[missed_any].sum(1),LANES),
            missed_layouts_by_number_of_failing_fits=distribution(
                missed[missed_any].sum(1),len(SEEDS)),
            mistaken_decisions_by_number_of_copies=distribution(multiplicity[missed],LANES),
            consensus_correct_on_missed_layouts=int(consensus[missed_any].sum()),
            identity_correct_on_missed_layouts=int(strict[missed_any,0].sum()),
            reference_available_on_missed_layouts=int(exact[missed_any].any(1).sum())))


def summarize(data):
    n = len(data["choice"])
    report.validate(data,n)
    choice = data["choice"]
    result = dict(layouts=n, batches=n//BATCH, fit_order=list(SEEDS), view_order=list(VIEWS),
                  clocks=list(CLOCKS), halted_layouts=data["halted"].sum(0).tolist(),
                  shortest_without_strict=(data["shortest"] & ~data["strict"]).sum((0,2)).tolist(),
                  by_clock={}, reader100_minus_400={})
    for t,clock in enumerate(CLOCKS):
        result["by_clock"][str(clock)] = horizon(data["strict"][:,t],data["exact"][:,t],
                                                choice[:,t],data["first"][:,t])
    for metric in METRICS:
        early = outcomes(data[metric][:,0],choice[:,0])[:,READER]
        late = outcomes(data[metric][:,1],choice[:,1])
        result["reader100_minus_400"][metric] = {
            name:comparison(early,late[:,METHODS.index(name)]) for name in (*FIXED,"no_energy")}
    result["notes"] = [
        "Exploratory analysis of the existing flags. The only locked decision is in report.json.",
        "A gain is a success at 100 and failure at 400 for the named comparison. Losses reverse the signs.",
        "Intervals resample 512 original batches jointly over the four frozen fits, 20000 draws at seed 27611.",
        "The two clocks share the initial trajectories. The 100 reading has no separate deployment timing.",
        "Identity strata strict and not_strict partition layouts. Exact and strict_other partition strict.",
        "A miss means a failed reader choice despite some strict success. The histogram bins start at zero.",
        "Choices use first duplicate indices. Pick counts depend on tie order. Each view also has a different initialization.",
        "The reference uses directional tie breaking. Equal-length legal alternatives count as strict successes.",
        "No raw grids, logits or reference strings were used. Duplicate identities are scoped to one clock."
    ]
    return result


def diagnostic():
    flags, sources = verified()
    return dict(sources=sources, **summarize(flags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    transfer.save(parser.parse_args().out,diagnostic())
