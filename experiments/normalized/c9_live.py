"""C9 live, matched eight-start deployments. No answers or metrics."""
import numpy as np
import torch

if __package__:
    from . import mix_eval as mix, c8_live
else:
    import mix_eval as mix
    import c8_live

SELECTORS, FIELDS, BATCH = mix.SELECTORS, c8_live.FIELDS, mix.BATCH
require = mix.require
MIXED = ("ab", "ba", "next", "previous")


def draw(seed, repeat, batch):
    require(all(type(i) is int for i in (seed,repeat,batch)) and batch>=0
            and seed in mix.SEEDS and repeat in range(3), "unregistered stream")
    return mix.draw(seed, batch) + repeat*100000000


def names(seed):
    return (*c8_live.POLICIES, "original", "next", "previous") + (("tied",) if seed==17 else ())


def schedule(seed, roles, originals):
    a,b = (roles[f"split{seed}"][k] for k in "ab")
    base = originals[seed]
    right,left = (originals[k] for k in mix.partners(seed))
    pairs = dict(aa=(a,a), ab=(a,b), ba=(b,a), bb=(b,b), original=(base,base),
                 next=(base,right), previous=(base,left))
    if seed==17:
        pairs["tied"] = (roles["tied17"]["a"],)*2
    require(tuple(pairs)==names(seed), "wrong deployment order")
    return pairs


@torch.no_grad()
def deploy(ops, pairs, reader, tokens, seed, repeat):
    policies = names(seed)
    require(tuple(pairs)==policies and not any(getattr(m,"training",False)
            for pair in pairs.values() for m in pair) and reader.arm=="private"
            and tokens.ndim==2 and min(tokens.shape)>0
            and tokens.dtype in (torch.int64,torch.int32,torch.uint8)
            and not reader.training and not torch.is_inference_mode_enabled(), "invalid deployment")
    probe_x = c8_live._pad(tokens[:BATCH])
    first = draw(seed,repeat,0)
    start = mix._sync(tokens)
    mix.mix_roll.probe(ops,pairs["aa"][0],[pairs[p][1] for p in policies],probe_x,first)

    def call(k,x,stream):
        a,b = pairs[k]
        return mix.live(ops,a,(b,),reader,x,stream,"mix_fwd")

    warm = {k:call(k,probe_x,first)[0] for k in policies}
    warmup = mix._sync(tokens)-start
    blocks = {k:[] for k in policies}
    records = []
    for b,batch in enumerate(tokens.split(BATCH)):
        x = c8_live._pad(batch)
        offset = b % len(policies)
        rows = {}
        for k in policies[offset:]+policies[:offset]:
            row, cost = call(k,x,draw(seed,repeat,b))
            if b==0:
                require(all(torch.equal(warm[k][f],row[f]) for f in FIELDS),
                        "C9 warm replay differs for "+k)
            rows[k] = row
            blocks[k].append(cost)
        if b==0:
            del warm
        c8_live._paired(rows,False)
        records.append({f:torch.stack([rows[k][f][:len(batch)] for k in policies],1)
                        .cpu().numpy() for f in FIELDS})
        del rows, row
        if b==0 or (b+1)%16==0:
            print("C9 seed",seed,"repeat",repeat,"batches",b+1,flush=True)
    arrays = {f:np.concatenate([record[f] for record in records]) for f in FIELDS}
    arrays.update(policies=np.asarray(policies),selectors=np.asarray(SELECTORS),
                  draws=np.array([draw(seed,repeat,b) for b in range(len(records))],dtype=np.int64))
    timing = dict(seed=seed,repeat=repeat,donors=list(mix.partners(seed)),batch=BATCH,
                  padded=(-len(tokens))%BATCH,logical_depth=42,serial_depth=84,per_policy_steps=336,
                  executed_per_live_policy=len(records)*BATCH*336,warmup_seconds=warmup,
                  probes=dict(canonical_noise=True,matched_initial=True,live_replay=True,role_halves=True),
                  live={p:mix.summarize_times(blocks[p],len(tokens)) for p in policies})
    return arrays,timing


def validate(arrays, seed, repeat):
    """Check all sealed assignments, including first halves shared by the two-A1 controls."""
    policies = names(seed)
    require(set(arrays)=={*FIELDS,"policies","selectors","draws"}, "unexpected C9 prediction fields")
    data = {k:arrays[k] for k in arrays}
    require(all(isinstance(v,np.ndarray) and not np.ma.isMaskedArray(v) for v in data.values()),
            "expected plain NumPy arrays")
    g,e,s,keep,choice = (data[k] for k in FIELDS)
    require(g.ndim==4 and min(g.shape)>0 and g.shape[1:3]==(len(policies),8),
            "invalid C9 grid dimensions")
    n = len(g)
    require(data["policies"].tolist()==list(policies) and data["selectors"].tolist()==list(SELECTORS)
            and data["draws"].dtype==np.int64 and data["draws"].tolist()==[
                draw(seed,repeat,b) for b in range((n+BATCH-1)//BATCH)]
            and g.dtype==np.uint8 and g.max()<=5
            and e.shape==s.shape==keep.shape==g.shape[:-1] and keep.dtype==np.bool_
            and e.dtype==s.dtype==np.float32 and np.isfinite(e).all() and np.isfinite(s).all()
            and choice.dtype==np.uint8 and choice.shape==(n,len(policies),len(SELECTORS)),
            "invalid C9 prediction archive")
    for value in (g,e):
        for i,j in ((1,0),(2,3)):
            require(np.array_equal(value[:,i,:4],value[:,j,:4])
                    and np.array_equal(value[:,i,4:],value[:,3-j,4:]),"C9 role half mismatch")
        for i in (5,6):
            require(np.array_equal(value[:,4,:4],value[:,i,:4]),"C9 original half mismatch")
    votes = np.empty(g.shape[:-1],dtype=np.uint8)
    for i in range(8):
        same = (g==g[:,:,i:i+1]).all(-1)
        votes[:,:,i] = same.sum(-1)
        first = np.where(same,e,np.inf).argmin(-1)
        require(np.array_equal(keep[:,:,i],first==i), "C9 duplicate representative mismatch")
    allowed = keep & (votes==votes.max(-1,keepdims=True))
    expected = np.stack((np.where(keep,s,-np.inf).argmax(-1),
                         np.where(allowed,e,np.inf).argmin(-1),
                         np.where(keep,e,np.inf).argmin(-1)),axis=-1)
    require(np.array_equal(choice,expected), "C9 nominations do not replay")
    return g,choice


def align(e):
    grouped = e.reshape(-1,2,4)
    shifted = grouped - grouped.mean(-1, keepdim=True) + grouped.mean((1,2),keepdim=True)
    return shifted.reshape_as(e)


@torch.no_grad()
def intervene(reader, tokens, bank):
    """Re-run complete selection on identical panels. Never replace the live primary scores."""
    n = len(tokens)
    raw = bank["choices"][:,:,0]
    policies = bank["policies"].tolist()
    require(raw.shape==(n,len(policies)), "reader panel dimensions")
    picks = np.repeat(raw[:,:,None],3,axis=-1)
    replayed = np.empty_like(raw)
    for start in range(0,n,BATCH):
        end = min(start+BATCH,n)
        idx = np.array([*range(start,end), *([start]*(BATCH-end+start))])
        x = c8_live._pad(tokens[start:end])
        for p,policy in enumerate(policies):
            y = torch.as_tensor(bank["grids"][idx,p],device=x.device)
            e = torch.as_tensor(bank["energy"][idx,p],device=x.device)

            def choose(values):
                d = mix.visible(reader,x,y,values,8,42)
                require(torch.isfinite(d.score).all(),"nonfinite reader replay")
                return d.choose()[:end-start].byte().cpu().numpy()

            replayed[start:end,p] = choose(e)
            picks[start:end,p,1] = choose(torch.full_like(e,600.))
            if policy in MIXED:
                picks[start:end,p,2] = choose(align(e))
    return picks,replayed
