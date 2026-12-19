"""An ordinary trial and a return to a saved state have the same four-step price."""
import numpy as np
import torch

from experiments.adaptive_depth.live import take, put
from experiments.live_pairing.choice import ordinary
from experiments.live_pairing.execute import dispatch, allocate, WIDTH
from experiments.recurrent_repair.proposals import propose
from experiments.consequence_reader.policy import guesses
from experiments.consequence_reader.train import SEEDS,bits
from .prefix import prefix,prior

FIXED = ("base","rotate")
SPECIAL = ("parallel","balanced","both")
TYPES = ("paired","keep","live","proxy","plain","guesses","reverse","crossed","unbound","second","late")
JOINT = (*FIXED,*(f"{k}-{s}" for k in TYPES for s in SEEDS))
ALL = (*JOINT,*SPECIAL)
SLOT = 14
END = 10+4*SLOT


def rule(key):
    """Second proposer and choice at the late funding opportunity."""
    if key in SPECIAL or key=="base":
        return "frozen","ordinary"
    if key=="rotate":
        return "frozen","other"
    k,s = key.split("-")
    if k=="reverse":
        return "frozen","paired-"+s
    arm = dict(keep="paired",live="paired",plain="proxy").get(k,k)
    return arm+"-"+s,dict(paired="ordinary",plain="ordinary",live="live").get(k,"return")


def compact(obs,loc):
    return {k:v[loc] for k,v in obs.items()}


def pad(n):
    return n+(-n)%WIDTH


def solve(model,x,nets,readers,names,wave):
    """No label inputs. A joint run only shares deterministic computation."""
    assert len(set(names))==len(names)>0
    special = len(names)==1 and names[0] in SPECIAL
    assert special or set(names)<=set(JOINT)
    serial = names not in (("parallel",),("both",))
    balanced = names in (("balanced",),("both",))
    q = prefix(model,x,nets,serial,balanced)
    perm,inv = q["perm"],q["inverse"]
    obs,idx,ids = q["obs"],q["at"],q["ids"]
    b,s,p,c = (q[k] for k in ("b","s","p","c"))
    initial,late = zip(*(rule(k) for k in names),strict=True)
    needed = tuple(dict.fromkeys((*initial,"frozen")))
    random = bits(len(idx),19120+wave,idx.device) if any(k.startswith("unbound-") for k in needed) else None
    proposals,_ = guesses(obs,nets,readers,needed,random)
    trial = torch.stack([proposals[needed.index(k)] for k in initial])
    frozen = proposals[needed.index("frozen")]
    keep = any(v not in ("live","ordinary") for v in late)
    old = take(s,idx) if keep else None  # Advanced indexing copies only eligible rows.
    old_batch = {k:v[idx] for k,v in b.items()} if keep else None
    memory = sum(v.numel()*v.element_size() for v in (old.z_H,old.z_L)) if keep else 0
    w,n = len(names),len(x)
    best = q["best"][None].expand(w,-1).clone()
    grid = q["grid"][None].expand(w,-1,-1).clone()
    work = np.broadcast_to(q["work"],(w,n)).copy()
    remain = np.broadcast_to(q["remaining"],(w,n//WIDTH)).copy()

    def save(rows,eligible,conf,answer):
        use = eligible & (conf>best[:,rows])
        best[:,rows] = torch.where(use,conf,best[:,rows])
        grid[:,rows] = torch.where(use[:,:,None],answer,grid[:,rows])

    rows = idx.repeat_interleave(2).repeat(w)
    _,_,val,cand,k = dispatch(model,b,s,rows,trial.reshape(-1,81))
    calls = q["calls"]+k
    cand = cand.reshape(w,len(ids),2,81)
    val = val.reshape(w,len(ids),2)
    for i in range(2):
        save(idx,True,val[:,:,i],cand[:,:,i])
    post = grid[:,idx]
    active = np.zeros_like(work,dtype=bool)
    active[:,ids] = best[:,idx].cpu().numpy()<.98
    visits = {}
    more_prior = 0
    more_reader = 0
    for purchase in range(3,30):
        funded = allocate(active[:,perm],c.cpu().numpy()[perm],remain,4)[:,inv]
        use = np.flatnonzero(funded.any(0))
        if not len(use):
            break
        rows = torch.as_tensor(use,device=p.device)
        eligible = torch.as_tensor(funded[:,use],device=p.device)
        if purchase==SLOT:
            # Use identical work but separate actual funded rows and state per policy.
            assert (work[funded]==END-4).all()
            for i,(name,how) in enumerate(zip(names,late,strict=True)):
                u = np.flatnonzero(funded[i])
                if not len(u):
                    continue
                r = torch.as_tensor(u,device=p.device)
                loc = torch.searchsorted(idx,r)
                assert torch.equal(idx[loc],r)
                current = how in ("live","ordinary")
                if how=="ordinary":
                    edit = ordinary(b["inputs"][r],p[r],None)[0]
                elif how in ("return","live"):
                    edit = frozen[loc]
                elif how=="other":
                    z = prior(nets,obs["x"][loc],obs["h"][loc],47)
                    edit = propose(obs["x"][loc],obs["h"][loc,2],z.softmax(-1),"shift-4")
                    more_prior += len(r)
                else:
                    # Re-evaluate the residual only on the late recipients.
                    edit = guesses(compact(obs,loc),nets,readers,(how,),None)[0][0]
                    more_reader += len(r)
                inputs,state,source = (b,s,r) if current else (old_batch,old,loc)
                _,_,value,answer,k = dispatch(model,inputs,state,source.repeat_interleave(2),edit.reshape(-1,81))
                calls += k
                prev = grid[i,r]
                for branch in range(2):
                    strength = value[branch::2]
                    better = strength>best[i,r]
                    grid[i,r] = torch.where(better[:,None],answer[branch::2],grid[i,r])
                    best[i,r] = torch.where(better,strength,best[i,r])
                visits[name] = dict(ids=u,before=prev,edit=edit,early=trial[i,loc],
                    answer=answer.reshape(len(r),2,81),strength=value.reshape(len(r),2),
                    after=grid[i,r],retired=best[i,r]>=.98)
        elif purchase%2:
            for _ in range(4):
                state,now,value,answer,k = dispatch(model,b,s,rows)
                calls += k
                put(s,rows,state)
                save(rows,eligible,value[None],answer[None])
            p[rows],c[rows] = now,value
        else:
            edits = ordinary(b["inputs"][rows],p[rows],None)[0]
            _,_,value,answer,k = dispatch(model,b,s,rows.repeat_interleave(2),edits.reshape(-1,81))
            calls += k
            for i in range(2):
                save(rows,eligible,value[i::2][None],answer[i::2][None])
        work[funded] += 4
        active = funded & (best.cpu().numpy()<.98) & (work<126)
    assert np.all(work[:,perm].reshape(w,-1,64).sum(2)+remain==1024) and work.max()<=126
    assert np.array_equal(work>=18,np.broadcast_to(q["work"]>=18,work.shape))
    early_reader = len(idx) if initial[0]!="frozen" else 0
    charges = dict(steps=calls*WIDTH,prior=q["reads"]+more_prior,
            padded_prior=q["padded_reads"]+pad(more_prior),
            correction=early_reader+more_reader,padded_correction=pad(early_reader)+pad(more_reader),
            saved_state_bytes=memory) if w==1 else None
    return dict(ids=ids,perm=perm,first=q["first"],second=q["second"],obs=obs,prior=q["prior"],
                raw=q["raw"],trial=trial,val=val,cand=cand,post=post,visits=visits,
                grid=grid.cpu().numpy(),best=best,work=work,charges=charges)


@torch.inference_mode()
def run_policy(model,x,nets,readers,name,wave=0):
    """One full 1,024-puzzle study wave. Step-ten recipients must be present."""
    if x.shape!=(1024,81):
        raise ValueError("Expected 1,024 rows of 81 input tokens")
    q = solve(model,x,nets,readers,(name,),wave)
    return dict(grid=q["grid"][0],confidence=q["best"][0].cpu().numpy(),work=q["work"][0],
                charges=q["charges"])
