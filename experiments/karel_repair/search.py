"""Shared one-statement edit frontier and trace-guided ranking controls."""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from experiments.adaptive_karel.audit import stable_hash
from experiments.adaptive_karel.proposals import ACTIONS, BLOCKS, encoded

from .runtime import context, features, run


MAX_EDITS = 512
BUDGET = 6_000


def statements(program):
    def walk(block,path):
        for i,node in enumerate(block):
            site = (*path,i)
            yield site,node
            for key in BLOCKS:
                if key in node:
                    yield from walk(node[key],(*site,key))
    return list(walk(program["run"],("run",)))


def topology(program):
    def shape(block):
        return tuple((node["type"] if node["type"] not in ACTIONS else "action",
                      tuple(shape(node[key]) for key in BLOCKS if key in node))
                     for node in block)
    return repr(shape(program["run"]))


def replace(root, path, fragment):
    if not path:
        return fragment
    key,*tail = path
    new = root.copy()
    new[key] = replace(root[key],tail,fragment)
    return new


@dataclass
class Program:
    ast: dict
    code: str
    sites: list
    correct: tuple
    quality: tuple
    visible: list
    traces: list = field(default_factory=list)


@dataclass
class Fragment:
    ast: dict
    size: int
    occurrences: list = field(default_factory=list)


@dataclass
class Edit:
    ast: dict
    code: str
    size: int
    contexts: list = field(default_factory=list)


def prepare(parents, bank_codes, uid):
    recipients = [i for i,p in enumerate(parents) if not all(p.correct)]
    picks = recipients[:2]
    masks = {parents[i].correct for i in picks}
    for i in recipients[2:]:
        if len(picks)==4:
            break
        if parents[i].correct not in masks:
            picks.append(i)
            masks.add(parents[i].correct)
    primitives = {encoded({"type":action}) for action in ACTIONS}
    fragment_bank = {key:Fragment({"type":action},1) for key,action in
                     [(encoded({"type":action}),action) for action in ACTIONS]}
    for donor,program in enumerate(parents):
        for site,node in program.sites:
            size = len(statements({"run":[node]}))
            if size<=12:
                fragment_bank.setdefault(encoded(node),Fragment(node,size)).occurrences.append((donor,site))
    def fragment_rank(item):
        key,frag = item
        frequency = len({donor for donor,_ in frag.occurrences})
        return key not in primitives,-frequency,stable_hash(uid+"/fragment/"+key)
    fragments = dict(sorted(fragment_bank.items(),key=fragment_rank)[:96])
    edits = {}
    for i in picks:
        p = parents[i]
        for site,original in p.sites:
            original_code = encoded(original)
            old_size = len(statements({"run":[original]}))
            for key,frag in fragments.items():
                new_size = len(p.sites)-old_size+frag.size
                if key==original_code or new_size>48:
                    continue
                child = replace(p.ast,site,frag.ast)
                code = encoded(child)
                if code not in bank_codes:
                    edit = edits.setdefault(code,Edit(child,code,new_size))
                    edit.contexts.append((i,site,key))
    def edit_rank(edit):
        primitive = any(key in primitives for _,_,key in edit.contexts)
        return not primitive,stable_hash(uid+"/edit/"+edit.code)
    frontier = sorted(edits.values(),key=edit_rank)[:MAX_EDITS]
    return frontier,fragments,len(edits)


def mask_permutation(masks,rng):
    changed = masks.copy()
    for _ in range(128):
        i,j = rng.choice(len(masks),2,replace=False)
        a,b = rng.choice(masks.shape[1],2,replace=False)
        if changed[i,a]==changed[j,b] and changed[i,b]==changed[j,a] and changed[i,a]!=changed[i,b]:
            changed[np.ix_([i,j],[a,b])] = ~changed[np.ix_([i,j],[a,b])]
    return changed


def points(program,site):
    return [demo.points.get(site) for demo in program.traces]


def complemented(left,right):
    return bool((left & ~right).any() and (right & ~left).any() and not left.all() and not right.all())


def estimated_gain(parent, site_points, donor_points, target):
    score = 0.
    for i,(a,b) in enumerate(zip(site_points,donor_points,strict=True)):
        if a is None or b is None or len(parent.visible[i].key)==1 or context(a.entry)!=context(b.entry):
            continue
        residual = target[i]-parent.visible[i].vector
        updated = residual-(b.delta-a.delta)
        score += float(residual@residual-updated@updated)
    return score/5.


def shuffled_deltas(donor_points,recipient_mask,donor_mask,rng):
    groups = defaultdict(list)
    for i,point in enumerate(donor_points):
        if point is not None:
            groups[(bool(recipient_mask[i]),bool(donor_mask[i]),context(point.entry))].append(i)
    changed = list(donor_points)
    for positions in groups.values():
        if len(positions)>1:
            others = rng.permutation(positions)
            for i,j in zip(others,np.roll(others,1),strict=True):
                changed[i] = type(changed[i])(changed[i].entry,donor_points[j].delta)
    return changed


def rank_frontier(parents,fragments,edits,target,uid):
    rng = np.random.default_rng(int(stable_hash(uid+"/rank")[:16],16))
    masks = np.asarray([p.correct for p in parents])
    switched = mask_permutation(masks,rng)
    scores = defaultdict(list)
    sources = defaultdict(list)
    eligible = False
    trace_keys = {}
    for edit in edits:
        local_best,mask_best,switched_best,aligned_best,shuffled_best = [],[],[],[],[]
        for receiver,site,key in edit.contexts:
            p = parents[receiver]
            frag = fragments[key]
            a_pts = points(p,site)
            found = sum(a is not None and not p.correct[i] for i,a in enumerate(a_pts))
            local = (sum(p.correct),found,len({j for j,_ in frag.occurrences}),-p.quality[1])
            local_best.append((local,receiver,site,key))
            mask_best.append(((0,*local),None))
            switched_best.append(((0,*local),None))
            aligned_best.append(((0.,0,*local),None))
            shuffled_best.append(((0.,0,*local),None))
            for donor,origin in frag.occurrences:
                if donor==receiver:
                    continue
                gain = int((masks[donor]&~masks[receiver]).sum())
                other_gain = int((switched[donor]&~masks[receiver]).sum())
                provenance = (receiver,site,key,donor,origin)
                mask_best.append(((gain,*local),provenance))
                switched_best.append(((other_gain,*local),provenance))
                b_pts = points(parents[donor],origin)
                uses = any(a is not None and b is not None and masks[donor,i] and not masks[receiver,i]
                           for i,(a,b) in enumerate(zip(a_pts,b_pts,strict=True)))
                valid_pair = uses and complemented(masks[receiver],masks[donor])
                eligible |= valid_pair
                if not valid_pair:
                    aligned_best.append(((0.,gain,*local),None))
                    shuffled_best.append(((0.,gain,*local),None))
                    continue
                alignment = (receiver,donor,origin)
                if alignment not in trace_keys:
                    trace_rng=np.random.default_rng(int(stable_hash(uid+repr(alignment))[:16],16))
                    trace_keys[alignment] = shuffled_deltas(b_pts,masks[receiver],masks[donor],trace_rng)
                aligned = estimated_gain(p,a_pts,b_pts,target)
                shuffled = estimated_gain(p,a_pts,trace_keys[alignment],target)
                # A zero fallback leaves edits with adverse estimated effects available to each scorer.
                aligned_best.append(((aligned,gain,*local),provenance))
                shuffled_best.append(((shuffled,gain,*local),provenance))
        loc = max(local_best,key=lambda x:x[0])
        scores["local"].append(loc[0])
        sources["local"].append(loc[1:])
        for arm,values in (("pass_masks",mask_best),("mask_placebo",switched_best),
                           ("aligned",aligned_best),("trace_placebo",shuffled_best)):
            score,source = max(values,key=lambda x:x[0])
            scores[arm].append(score)
            sources[arm].append(source)
    return dict(scores),dict(sources),eligible,dict(mask_switches=int((masks!=switched).sum()),
             changed_edit_scores=sum(a!=b for a,b in zip(scores["aligned"],scores["trace_placebo"])))


def order(scores):
    return sorted(range(len(scores)),key=scores.__getitem__,reverse=True)


def contextual_order(emu,parents,fragments,scores,sources,target):
    queue = order(scores["pass_masks"])
    budget = BUDGET//4
    costs = 0
    elapsed_ns = 0
    projected = {}
    attempts = 0
    for idx in queue:
        provenance = sources["pass_masks"][idx]
        receiver,site,key = provenance[:3] if provenance is not None else sources["local"][idx]
        parent = parents[receiver]
        expected = 0.
        for i,a in enumerate(points(parent,site)):
            if a is None or len(parent.visible[i].key)==1:
                continue
            # Reserve a full per-call cap. This policy never incurs unreported probes.
            if budget-costs<401:
                break
            reply = run(emu,{"run":[fragments[key].ast]},a.entry)
            costs += reply.ticks
            elapsed_ns += reply.ns
            attempts += 1
            residual = target[i]-parent.visible[i].vector
            if len(reply.key)==1:
                expected -= float(residual@residual)
            else:
                # The change in total effect is the new fragment exit minus the old exit.
                change = reply.vector-features(a.entry)-a.delta
                updated = residual-change
                expected += float(residual@residual-updated@updated)
        projected[idx] = expected/5.
        if budget-costs<401:
            break
    return sorted(queue,key=lambda i:projected.get(i,0.),reverse=True),costs,elapsed_ns,attempts


def select_program(root, candidates, queue, budget, prefix=0):
    """Budgeted replay of visible program choices; each candidate pays its actual ticks."""
    chosen = None
    best = root.quality
    spent = prefix
    elapsed = 0
    completed = 0
    for i in queue:
        q,ticks,ns = candidates[i]
        if spent+ticks>budget:
            break
        spent += ticks
        elapsed += ns
        completed += 1
        if q<best:
            chosen,best = i,q
    return chosen,spent,elapsed,completed
