"""Evaluate existing executable Karel tasks with no learned policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from .planner import crossed_replies, evaluate, modal, plan
from .proposals import edited_candidates, mismatch

SOURCE = "612d8564801c80bd39d80fca306e18d76f1694d3fe98cc58215ac96452728b63"
EMULATOR = "5ff32d9e179d52e1353ff0b9a5c11f948c9ad188"
INTERFACES = ("grid","pose")


def stable_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def ast_text(task):
    return json.dumps(task["program_json"],sort_keys=True,separators=(",",":"))


def partition(tasks):
    unique = {}
    for task in sorted(tasks,key=lambda t:t["guid"]):
        unique.setdefault(ast_text(task),task)
    rows = sorted(unique.values(),key=lambda t:stable_hash("adaptive-karel/v1/"+t["guid"]))
    return rows[:256], rows[256:512], sorted(rows[512:],key=lambda t:len(ast_text(t)))


def caption(world):
    return int(world.heroRow),int(world.heroCol),str(world.heroDir)


def grid_key(world):
    return (world.rows,world.cols,caption(world),
            world.blocked.astype(np.uint8).tobytes(),world.markers.astype(np.uint16).tobytes())


def initialize(repo, donor_records, bank, expand):
    global WORLD, EMU, DONORS, BANK, EXPAND
    EXPAND = expand
    sys.path.insert(0,str(repo))
    from karel import fast_emulator, world
    fast_emulator.xrange = range
    WORLD = world.World
    EMU = fast_emulator.FastEmulator(max_ticks=400,max_actions=200)
    DONORS = [WORLD.parseJson(d["examples"][0]["inpgrid_json"]) for d in donor_records]
    BANK = [wrap(t["program_json"]) for t in bank]


def wrap(program):
    return SimpleNamespace(getJson=lambda:program)


def observe(program, world):
    result = EMU.emulate(program,world)
    if result.status!="OK":
        return (result.status,), (result.status,)
    return grid_key(result.outgrid),caption(result.outgrid)


def encode(candidates, actual, sensor):
    # Integer encodings preserve exact equality without hashing individual grids.
    ids = {}
    def number(key):
        return ids.setdefault(key,len(ids))
    def encode_row(row):
        return tuple(number(x[sensor]) for x in row[:-1])+(number(row[-1][0]),)
    rows = sorted(set(encode_row(row) for row in candidates))
    return rows,encode_row(actual)


def score(candidates, actual, sensor):
    rows, reference = encode(candidates,actual,sensor)
    rules = plan(rows)
    finals = {r[-1] for r in rows}
    return dict(behaviors=len(rows),covered=reference in rows,distinct_final_grids=len(finals),
                final_covered=reference[-1] in finals,exact_without_probe=modal(rows)==reference[-1],
                plans={name:evaluate(rows,rule,reference) for name,rule in rules.items()},
                crossings=crossed_replies(rows,rules["adaptive"]))


def read_task(task):
    examples = task["examples"]
    assert len(examples)==6
    reference = wrap(task["program_json"])
    inputs = [WORLD.parseJson(e["inpgrid_json"]) for e in examples]
    outputs = [grid_key(WORLD.parseJson(e["outgrid_json"])) for e in examples]
    actual_archived = [observe(reference,x)[0] for x in inputs]
    exact = all(a==b for a,b in zip(actual_archived,outputs))
    row = dict(id=task["guid"],replay=exact,replay_matches=sum(a==b for a,b in zip(actual_archived,outputs)))
    if not exact:
        return row
    rng = random.Random(stable_hash("adaptive-karel/v1/pool/"+task["guid"]))
    seen = {grid_key(x) for x in (inputs[0],inputs[1],inputs[-1])}
    probes,provenance = [],[]
    pool = [(x,"archived") for x in inputs[2:5]]+[(x,"donor") for x in rng.sample(DONORS,13)]
    for x,source in pool:
        key = grid_key(x)
        if key not in seen:
            probes.append(x)
            provenance.append(source)
            seen.add(key)
    actual = [observe(reference,x) for x in [*probes,inputs[-1]]]
    assert actual[-1][0]==outputs[-1]
    kept = []
    distances, passes = [], []
    for hypothesis in BANK:
        first = observe(hypothesis,inputs[0])[0]
        if EXPAND:
            second = observe(hypothesis,inputs[1])[0]
            distance = mismatch(first,outputs[0])+mismatch(second,outputs[1])
            passes.append(int(first==outputs[0])+int(second==outputs[1]))
            distances.append(distance)
        elif first!=outputs[0]:
            continue
        else:
            second = observe(hypothesis,inputs[1])[0]
        if first==outputs[0] and second==outputs[1] and len(kept)<64:
            kept.append(hypothesis)
            if not EXPAND and len(kept)==64:
                break
    originals = len(kept)
    attempted = 0
    if EXPAND and originals<64:
        for variant in edited_candidates([m.getJson() for m in BANK],distances,passes):
            attempted += 1
            hypothesis = wrap(variant)
            if all(observe(hypothesis,x)[0]==y for x,y in zip(inputs[:2],outputs[:2])):
                kept.append(hypothesis)
                if len(kept)==64:
                    break
    candidates = [[observe(hypothesis,x) for x in [*probes,inputs[-1]]] for hypothesis in kept]
    row.update(probes=provenance,candidates=len(candidates),originals=originals,
               edits_attempted=attempted,reference_probe_failures=sum(len(reply[0])==1 for reply in actual[:-1]),
               candidate_probe_failures=sum(len(reply[0])==1 for trial in candidates for reply in trial[:-1]),
               interfaces={})
    for i,name in enumerate(INTERFACES):
        augmented = score([*candidates,actual],actual,i)
        ordinary = score(candidates,actual,i) if candidates else None
        row["interfaces"][name] = dict(blind=ordinary,augmented=augmented)
    if EXPAND and candidates:
        row["probe_sensitivity"] = {}
        for source in ("archived","donor"):
            keep = [i for i,origin in enumerate(provenance) if origin==source]+[-1]
            if len(keep)<3:
                continue
            subset = [[h[i] for i in keep] for h in candidates]
            reference = [actual[i] for i in keep]
            row["probe_sensitivity"][source] = {
                name:dict(blind=score(subset,reference,i),augmented=None)
                for i,name in enumerate(INTERFACES)
            }
    return row


def summarize(rows,sensor,mode):
    data = [r["interfaces"][sensor][mode] for r in rows if r["replay"] and r["interfaces"][sensor][mode]]
    eligible = [r for r in data if r["covered"] and r["behaviors"]>=4]
    plans = ("fixed","greedy","goal_greedy","adaptive")
    def stat(key, policies, collection):
        return {name:float(np.mean([r["plans"][name][key] for r in collection]))
                for name in policies} if collection else None
    expected = stat("expected",plans,eligible)
    gain = expected["adaptive"]-expected["fixed"] if expected else None
    adv_greedy = expected["adaptive"]-expected["greedy"] if expected else None
    wins = sum(r["plans"]["adaptive"]["expected"]>r["plans"]["fixed"]["expected"] for r in eligible)
    matched = stat("exact",plans,data)
    if data:
        deltas = np.array([int(r["plans"]["adaptive"]["exact"])-int(r["plans"]["fixed"]["exact"]) for r in data])
        boot = np.random.default_rng(8117).integers(len(data),size=(5000,len(data)))
        ci = np.quantile(deltas[boot].mean(1),[.025,.975]).tolist()
    else:
        ci = None
    return dict(n=len(data),covered=sum(r["covered"] for r in data),eligible=len(eligible),
                final_covered=sum(r["final_covered"] for r in data),
                exact_without_probe=sum(r["exact_without_probe"] for r in data),
                wins=wins,expected=expected,advantage_fixed=gain,advantage_greedy=adv_greedy,
                advantage_goal_greedy=expected["adaptive"]-expected["goal_greedy"] if expected else None,
                exact=matched,exact_difference_ci=ci,
                crossings_hurt=sum(r["crossings"]["harmed"] for r in eligible),
                gate=mode=="blind" and wins>=20 and gain>=.05 and adv_greedy>=.02)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--emulator",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--expand",action="store_true")
    args = parser.parse_args()
    raw = args.data.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE
    revision = subprocess.check_output(["git","-C",str(args.emulator),"rev-parse","HEAD"],text=True).strip()
    assert revision==EMULATOR
    assert not subprocess.check_output(["git","-C",str(args.emulator),"status","--porcelain"],text=True).strip()
    targets,donors,bank=partition([json.loads(line) for line in raw.splitlines()])
    assert len(targets)==len(donors)==256 and bank
    rows=[]
    with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(args.emulator.resolve(),donors,bank,args.expand)) as pool:
        for row in pool.map(read_task,targets,chunksize=4):
            rows.append(row)
            if len(rows)%32==0:
                print(len(rows), "checked",flush=True)
    summary={sensor:{mode:summarize(rows,sensor,mode) for mode in ("blind","augmented")} for sensor in INTERFACES}
    document = dict(source=SOURCE,emulator=revision,n=len(rows),replays=sum(r["replay"] for r in rows),
                    library=len(bank),expanded=args.expand,summary=summary,rows=rows)
    if args.expand:
        document["probe_sensitivity"] = {}
        for source in ("archived","donor"):
            per_parent = [dict(replay=True,interfaces=r["probe_sensitivity"][source])
                          for r in rows if source in r.get("probe_sensitivity",{})]
            document["probe_sensitivity"][source] = {
                name:summarize(per_parent,name,"blind") for name in INTERFACES
            }
    args.out.write_text(json.dumps(document,indent=2)+"\n")
    print(json.dumps({k:v for k,v in document.items() if k!="rows"},indent=2),flush=True)


if __name__=="__main__":
    main()
