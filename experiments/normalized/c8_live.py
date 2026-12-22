"""C8 live prediction, timing and independent choice replay. No labels or scores of correctness."""
import numpy as np
import torch

if __package__:
    from . import mix_eval as mix
else:
    import mix_eval as mix


POLICIES = ("aa", "ab", "ba", "bb")
SELECTORS = mix.SELECTORS
BATCH, SEED = mix.BATCH, 17
FIELDS = ("grids", "energy", "score", "keep", "choices")
require = mix.require


def draw(repeat, batch):
    return mix.draw(SEED, batch) + repeat*100000000


def _policies(repeat, tied, baseline):
    require(type(repeat) is int and repeat in (0,1,2) and type(tied) is bool
            and type(baseline) is bool, "expected repeat 0, 1 or 2 and boolean arm flags")
    return POLICIES[:1] if baseline else POLICIES


def _pad(x):
    return x if len(x)==BATCH else torch.cat((x,x[:1].expand(BATCH-len(x),-1)))


def _live(ops, models, reader, x, seed, policy):
    # The matched MIX1 path always regenerates and synchronizes both groups.
    # No cached prefix, even when both letters use the same weights.
    first, second = (models[letter] for letter in policy)
    return mix.live(ops, first, (second,), reader, x, seed, "mix_fwd")


def _paired(rows, tied):
    for name in ("ab","ba"):
        for half,group in enumerate((slice(None,4),slice(4,None))):
            same = rows[name[half]*2]
            for field in ("grids","energy"):
                require(torch.equal(rows[name][field][:,group],same[field][:,group]),
                        f"changed role half in {name} {field}")
    if tied:
        require(all(torch.equal(rows["aa"][k],rows[p][k]) for p in POLICIES[1:] for k in FIELDS),
                "tied roles differ")


@torch.no_grad()
def deploy(ops, models, reader, tokens, repeat, tied, baseline=False):
    """Fixed updated solver roles, one frozen local reader and one common repeat."""
    policies = _policies(repeat,tied,baseline)
    require((set(models)=={"a","b"} or (baseline and set(models)=={"a"}))
            and not any(getattr(m,"training",False) for m in models.values())
            and reader.arm=="private" and not reader.training
            and tokens.ndim==2 and min(tokens.shape)>0
            and tokens.dtype in (torch.int64,torch.int32,torch.uint8)
            and not torch.is_inference_mode_enabled(), "invalid frozen C8 deployment")
    probe_x = _pad(tokens[:BATCH])
    first = draw(repeat,0)
    start = mix._sync(tokens)
    mix.mix_roll.probe(ops,models["a"],() if baseline else (models["b"],),probe_x,first)
    with torch.autocast("cuda",enabled=False):
        warm = {k:_live(ops,models,reader,probe_x,first,k)[0] for k in policies}
        warmup = mix._sync(tokens)-start
        blocks = {k:[] for k in policies}
        records = []
        for b,batch in enumerate(tokens.split(BATCH)):
            x = _pad(batch)
            offset = b % len(policies)
            rows = {}
            for k in policies[offset:]+policies[:offset]:
                row, cost = _live(ops,models,reader,x,draw(repeat,b),k)
                if b==0:
                    require(all(torch.equal(warm[k][f],row[f]) for f in FIELDS),
                            "C8 warm replay differs for "+k)
                rows[k] = row
                blocks[k].append(cost)
            if b==0:
                del warm
            if not baseline:
                _paired(rows,tied)
            # Archive transfer is outside the synchronized deployment interval.
            records.append({f:torch.stack([rows[k][f][:len(batch)] for k in policies],1)
                            .cpu().numpy() for f in FIELDS})
            del rows, row
            if b==0 or (b+1)%16==0:
                print("C8 repeat",repeat,"batches",b+1,flush=True)
    arrays = {f:np.concatenate([record[f] for record in records]) for f in FIELDS}
    arrays.update(policies=np.asarray(policies),selectors=np.asarray(SELECTORS),
                  draws=np.array([draw(repeat,b) for b in range(len(records))],dtype=np.int64))
    probes = dict(canonical_noise=True,matched_initial=True,live_replay=True)
    if not baseline:
        probes["role_halves"] = True
        if tied:
            probes["tied_equal"] = True
    timing = dict(seed=SEED,repeat=repeat,batch=BATCH,padded=(-len(tokens))%BATCH,
                  logical_depth=42,serial_depth=84,per_policy_steps=336,
                  executed_per_live_policy=len(records)*BATCH*336,warmup_seconds=warmup,
                  probes=probes,live={p:mix.summarize_times(blocks[p],len(tokens)) for p in policies})
    return arrays,timing


def validate(arrays, repeat, tied, baseline=False):
    """Reconstruct representatives, votes and first-on-tie choices from sealed NumPy data."""
    policies = _policies(repeat,tied,baseline)
    require(set(arrays)=={*FIELDS,"policies","selectors","draws"}, "unexpected C8 prediction fields")
    data = {k:arrays[k] for k in arrays}
    require(all(isinstance(v,np.ndarray) and not np.ma.isMaskedArray(v) for v in data.values()),
            "expected plain NumPy arrays")
    g,e,s,keep,choice = (data[k] for k in FIELDS)
    require(g.ndim==4 and min(g.shape)>0 and g.shape[1:3]==(len(policies),8),
            "invalid C8 grid dimensions")
    n = len(g)
    require(data["policies"].tolist()==list(policies) and data["selectors"].tolist()==list(SELECTORS)
            and data["draws"].dtype==np.int64 and data["draws"].tolist()==[
                draw(repeat,b) for b in range((n+BATCH-1)//BATCH)]
            and g.dtype==np.uint8 and g.max()<=5
            and e.shape==s.shape==keep.shape==g.shape[:-1] and keep.dtype==np.bool_
            and e.dtype==s.dtype==np.float32 and np.isfinite(e).all() and np.isfinite(s).all()
            and choice.dtype==np.uint8 and choice.shape==(n,len(policies),len(SELECTORS)),
            "invalid C8 prediction archive")
    if not baseline:
        # In order AA, AB, BA, BB the two cross-role halves must reproduce
        # their corresponding homogeneous runs exactly, slot by slot.
        for value in (g,e):
            for i,j in ((1,0),(2,3)):
                require(np.array_equal(value[:,i,:4],value[:,j,:4])
                        and np.array_equal(value[:,i,4:],value[:,3-j,4:]),
                        "C8 role half mismatch")
        if tied:
            require(all(np.array_equal(v[:,i],v[:,0]) for v in (g,e,s,keep,choice)
                        for i in range(1,len(policies))), "tied roles differ")
    votes = np.empty(g.shape[:-1],dtype=np.uint8)
    for i in range(8):
        same = (g==g[:,:,i:i+1]).all(-1)
        votes[:,:,i] = same.sum(-1)
        first = np.where(same,e,np.inf).argmin(-1)
        require(np.array_equal(keep[:,:,i],first==i), "C8 duplicate representative mismatch")
    allowed = keep & (votes==votes.max(-1,keepdims=True))
    expected = np.stack((np.where(keep,s,-np.inf).argmax(-1),
                         np.where(allowed,e,np.inf).argmin(-1),
                         np.where(keep,e,np.inf).argmin(-1)),axis=-1)
    require(np.array_equal(choice,expected), "C8 nominations do not replay")
    return g,choice
