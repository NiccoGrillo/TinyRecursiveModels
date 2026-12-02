"""Run the locked full-input repair cohort and write per-parent decisions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter, perf_counter_ns

import numpy as np

from experiments.adaptive_karel.audit import EMULATOR, SOURCE, grid_key, partition, stable_hash
from experiments.adaptive_karel.proposals import ACTIONS, encoded

from .runtime import features, run, trace_emulator, visible_quality
from .search import BUDGET, Program, contextual_order, order, prepare, rank_frontier, replace, select_program, statements, topology

CHEAPER = ("raw","local","pass_masks","mask_placebo","context")
CONTROLS = (*CHEAPER,"trace_placebo")
ARMS = (*CONTROLS,"aligned")


@dataclass
class ParentCase:
    uid: str
    inputs: list
    goals: list
    vectors: list


def inventory(tasks):
    probes,targets,bank = partition(tasks)
    excluded = {topology(t["program_json"]) for t in targets}
    source = [t["program_json"] for t in bank if topology(t["program_json"]) not in excluded]
    assert len(probes)==len(targets)==256 and len(source)==1102
    return probes,targets,source


def initialize(repo, probes, source):
    global DONOR_GRIDS, BANK, CODES, EMU, TRACE, WORLD
    sys.path.insert(0,str(repo))
    from karel import fast_emulator, world
    fast_emulator.xrange = range
    EMU = fast_emulator.FastEmulator(max_ticks=400,max_actions=200)
    TRACE = trace_emulator(fast_emulator)
    WORLD = world.World
    DONOR_GRIDS = [WORLD.parseJson(t["examples"][0]["inpgrid_json"]) for t in probes]
    BANK = [(p,encoded(p),statements(p)) for p in source]
    CODES = {code for _,code,_ in BANK}


def setup_case(task):
    examples = task["examples"]
    worlds = [WORLD.parseJson(e["inpgrid_json"]) for e in examples[:5]]
    finals = [WORLD.parseJson(e["outgrid_json"]) for e in examples[:5]]
    return ParentCase(task["guid"],worlds,[grid_key(w) for w in finals],[features(w) for w in finals])


def discover(case):
    ranked = []
    ticks = 0
    ns = 0
    for ast,code,sites in BANK:
        output = [run(EMU,ast,x) for x in case.inputs]
        ticks += sum(o.ticks for o in output)
        ns += sum(o.ns for o in output)
        mask,quality = visible_quality(code,len(sites),output,case.goals)
        ranked.append(Program(ast,code,sites,mask,quality,output))
    leaders = sorted(ranked,key=lambda p:p.quality)[:12]
    trace_ticks = 0
    trace_ns = 0
    for p in leaders:
        p.traces = [run(TRACE,p.ast,w,trace=True) for w in case.inputs]
        assert all(a.key==b.key and a.ticks==b.ticks for a,b in zip(p.traces,p.visible,strict=True))
        trace_ticks += sum(r.ticks for r in p.traces)
        trace_ns += sum(r.ns for r in p.traces)
    return leaders,dict(bank_ticks=ticks,bank_exec_ns=ns,trace_ticks=trace_ticks,trace_exec_ns=trace_ns)


def assess_visible(case,edit):
    output = [run(EMU,edit.ast,x) for x in case.inputs]
    _,quality = visible_quality(edit.code,edit.size,output,case.goals)
    return quality,sum(r.ticks for r in output),sum(r.ns for r in output)


def hidden(task):
    stored = task["examples"]
    program = task["program_json"]
    inputs = [WORLD.parseJson(e["inpgrid_json"]) for e in stored]
    archived_keys = [grid_key(WORLD.parseJson(e["outgrid_json"])) for e in stored]
    ref = [run(EMU,program,x) for x in inputs]
    if not all(r.key==y for r,y in zip(ref,archived_keys,strict=True)):
        return [],[],False
    rng = random.Random(stable_hash("karel-repair/v1/probes/"+task["guid"]))
    seen = {grid_key(x) for x in inputs}
    keep = [inputs[-1]]
    labels = [archived_keys[-1]]
    for x in rng.sample(DONOR_GRIDS,16):
        key = grid_key(x)
        if key in seen:
            continue
        seen.add(key)
        r = run(EMU,program,x)
        if len(r.key)>1:
            keep.append(x)
            labels.append(r.key)
    return keep,labels,True


def hidden_flags(ast, worlds, answers):
    return [run(EMU,ast,x).key==y for x,y in zip(worlds,answers,strict=True)]


def strict_donor_case(found, edit, parents, provenance, fragments, x, y):
    receiver,site,key,donor,_ = provenance
    parent,donor_program = parents[receiver],parents[donor]
    # Full robust recovery is required before measuring donor-content necessity.
    if len(x)<4 or not all(found):
        return False
    prev = hidden_flags(parent.ast,x,y)
    other = hidden_flags(donor_program.ast,x,y)
    if all(prev) or all(other) or not any(prev):
        return False
    executed = [i for i,(p,d) in enumerate(zip(prev,other,strict=True))
                if not p and d and run(TRACE,edit.ast,x[i],trace=True).points.get(site) is not None]
    if not executed:
        return False
    source = fragments[key]
    # Try one matched, independently sourced alternative. Primitive and block statements have
    # different size tiers, so choose the closest alternative of the same top-level AST type.
    original = parent.ast
    for step in site:
        original = original[step]
    original_code = encoded(original)
    def native_kind(fragment):
        kind = fragment.ast["type"]
        return "action" if kind in ACTIONS else kind
    considered = sorted((f for k,f in fragments.items()
                         if k not in (key,original_code) and native_kind(f)==native_kind(source)
                         and abs(f.size-source.size)<=2
                         and any(i not in (receiver,donor) for i,_ in f.occurrences)),
                        key=lambda f:(abs(f.size-source.size),encoded(f.ast)))
    if not considered:
        return False
    replacement = replace(parent.ast,site,considered[0].ast)
    counter = hidden_flags(replacement,x,y)
    return all(not p or c for p,c in zip(prev,counter,strict=True)) and any(not counter[i] for i in executed)


def run_task(task):
    started = perf_counter()
    case = setup_case(task)
    parents,account = discover(case)
    built = perf_counter_ns()
    frontier,fragments,total = prepare(parents,CODES,case.uid)
    build_ns = perf_counter_ns()-built
    rank_start = perf_counter_ns()
    scores,sources,eligible,diagnostic = rank_frontier(parents,fragments,frontier,case.vectors,case.uid)
    for policy in ("local","pass_masks","mask_placebo","aligned","trace_placebo"):
        scores.setdefault(policy,[])
        sources.setdefault(policy,[])
    orders = {k:order(seq) for k,seq in scores.items()}
    rank_ns = perf_counter_ns()-rank_start

    context_start = perf_counter_ns()
    orders["context"],context_ticks,context_exec_ns,context_calls = contextual_order(
        EMU,parents,fragments,scores,sources,case.vectors)
    context_ns = perf_counter_ns()-context_start
    cache = [assess_visible(case,e) for e in frontier]
    choice = {"raw":(None,0,0,0)}
    for policy,queue in orders.items():
        spent = context_ticks if policy=="context" else 0
        choice[policy] = select_program(parents[0],cache,queue,BUDGET,spent)

    # Only the following block knows any hidden answers or the reference AST.
    x,y,replay = hidden(task)
    base_flags = hidden_flags(parents[0].ast,x,y)
    answers = {None:base_flags}
    def flags(i):
        if i not in answers:
            answers[i] = hidden_flags(frontier[i].ast,x,y)
        return answers[i]
    def score(i):
        checks = flags(i)
        return bool(checks and checks[0]),len(checks)>=4 and all(checks)

    outcomes = {}
    for policy in ARMS:
        picked,ticks,ns,checked = choice[policy]
        archived,robust = score(picked)
        outcomes[policy] = dict(archive=archived,robust=robust,selected=picked,checked=checked,
                                verified_ticks=ticks,verification_ns=ns,
                                selected_demo_passes=-parents[0].quality[0] if picked is None else -cache[picked][0][0])

    oracle = bool(score(None)[1])
    oracle_index = None
    if replay and len(y)>=4 and not oracle:
        for i,(_,ticks,_) in enumerate(cache):
            if ticks<=BUDGET and score(i)[1]:
                oracle,oracle_index = True,i
                break
    assert oracle or not any(a["robust"] for a in outcomes.values())
    chosen = choice["aligned"][0]
    strict = False
    if chosen is not None and outcomes["aligned"]["robust"]:
        provenance = sources["aligned"][chosen]
        if provenance is not None:
            strict = strict_donor_case(flags(chosen),frontier[chosen],parents,provenance,fragments,x,y)
    return dict(id=case.uid,family=stable_hash(topology(task["program_json"])),replay=replay,
                extra_probes=max(0,len(y)-1),eligible=eligible,frontier=len(frontier),frontier_uncapped=total,
                best_raw_visible=sum(parents[0].correct),strict_donor=strict,oracle_robust=oracle,
                oracle_child=oracle_index,chosen_trace_rank_changed=choice["aligned"][0]!=choice["trace_placebo"][0],
                **diagnostic,resources=dict(**account,build_ns=build_ns,rank_ns=rank_ns,
                context_ns=context_ns,context_exec_ns=context_exec_ns,context_ticks=context_ticks,context_calls=context_calls,
                cpu_audit_seconds=perf_counter()-started),arms=outcomes)


def summarize(rows):
    scored = {arm:np.asarray([r["arms"][arm]["robust"] for r in rows],dtype=int) for arm in ARMS}
    labels = np.asarray([r["family"] for r in rows])
    groups,i = np.unique(labels,return_inverse=True)
    rng = np.random.default_rng(8117)
    choices = rng.integers(len(groups),size=(5000,len(groups)))
    mass = np.bincount(i)[choices].sum(1)
    contrasts = {}
    for arm in CONTROLS:
        delta = scored["aligned"]-scored[arm]
        boots = np.bincount(i,weights=delta)[choices].sum(1)/mass
        contrasts[arm] = dict(mean=float(delta.mean()),interval95=np.quantile(boots,[.025,.975]).tolist(),
                              gains=int((delta>0).sum()),losses=int((delta<0).sum()))
    best = max(CHEAPER,key=lambda arm:int(scored[arm].sum()))
    upper = sum(r["oracle_robust"] and not r["arms"][best]["robust"] for r in rows)
    eligible = sum(r["eligible"] for r in rows)
    strict = sum(r["strict_donor"] for r in rows)
    return dict(parents=len(rows),topologies=len(groups),replay=sum(r["replay"] for r in rows),
                enough_probes=sum(r["extra_probes"]>=3 for r in rows),eligible=eligible,
                archive_exact={arm:sum(r["arms"][arm]["archive"] for r in rows) for arm in ARMS},
                robust_exact={arm:int(v.sum()) for arm,v in scored.items()},
                all_robust_possible=sum(r["oracle_robust"] for r in rows),
                best_rival=best,oracle_recoveries_over_best=upper,
                strict_donor=strict,trace_changed_score=sum(r["changed_edit_scores"]>0 for r in rows),
                trace_changed_choice=sum(r["chosen_trace_rank_changed"] for r in rows),
                median_frontier=float(np.median([r["frontier"] for r in rows])),
                contrasts=contrasts,
                gate=(eligible>=20 and strict>=5
                      and all(contrasts[arm]["mean"]>=.05 and contrasts[arm]["interval95"][0]>0 for arm in CHEAPER)
                      and contrasts["trace_placebo"]["interval95"][0]>0))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--emulator",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    raw=args.data.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE
    rev=subprocess.check_output(["git","-C",str(args.emulator),"rev-parse","HEAD"],text=True).strip()
    assert rev==EMULATOR
    assert not subprocess.check_output(["git","-C",str(args.emulator),"status","--porcelain"],text=True).strip()
    probes,targets,source=inventory([json.loads(line) for line in raw.splitlines()])
    start=perf_counter()
    rows=[]
    with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(args.emulator.resolve(),probes,source)) as pool:
        for row in pool.map(run_task,targets,chunksize=2):
            rows.append(row)
            if len(rows)%16==0:
                print(len(rows),"targets evaluated",flush=True)
    totals=summarize(rows)
    report=dict(data_sha=SOURCE,emulator=EMULATOR,bank=len(source),search_budget=BUDGET,
                wall_seconds=perf_counter()-start,summary=totals,rows=rows)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(totals,indent=2),flush=True)


if __name__=="__main__":
    main()
