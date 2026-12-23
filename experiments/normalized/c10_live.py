"""Deploy C10 with ordinary Maze-Hard sampling and no answer access.

All live comparisons recompute both groups. Cycle controls reuse already sealed
proposal values, so they have no independent inference timing.
"""
import numpy as np
import torch

if __package__:
    from . import c10_model, c10_roll as roll, mix_eval as mix
else:
    import c10_model, c10_roll as roll, mix_eval as mix

SEED, BATCH = 17, mix.BATCH
ARMS = c10_model.ARMS
GUARDS = ("guard", "random")
NATIVE = dict(original=17,next=53,previous=107)
LIVE = (*NATIVE,*ARMS,"shuffle",*GUARDS,"delayed",*roll.REPEATS)
CYCLES = ("slots","cycle1","cycle2","cycle3")
NAMES = (*LIVE,*CYCLES[1:])
READERS = (*mix.SELECTORS,"constant")
FIELDS = ("grids","energy","score","keep","choices","constant_score","constant_keep")
require, Bank = mix.require, mix.a.Bank


def draw(repeat, batch):
    require(type(repeat) is int and repeat in range(3) and type(batch) is int and batch>=0,
            "wrong C10 stream")
    return mix.draw(SEED,batch)+repeat*100000000


def pad(x):
    require(1<=len(x)<=BATCH,"wrong deployment batch size")
    return x if len(x)==BATCH else torch.cat((x,x[:1].expand(BATCH-len(x),-1)))


def record(reader,x,bank,d,i):
    row = mix._records(bank,d,i)
    # A3's fixed neutral level also changes how tied copies are represented.
    neutral = Bank(torch.full_like(bank.e,600.),bank.y)
    c,j,_ = mix._read(reader,x,neutral,False)
    require(torch.isfinite(c.score).all(),"invalid constant-energy scores")
    row["choices"] = torch.cat((row["choices"],j.byte()[:,None]),1)
    row.update(constant_score=c.score.float(),constant_keep=c.keep)
    return row


def live(ops,originals,models,reader,x,n,stream,name):
    """Warm, synchronized timing ends at the live local reader's chosen grid."""
    base = originals[SEED]
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    start = mix._sync(x)
    left = mix.mix_roll.prefix(ops,base,x,stream,0)[1]
    between = mix._sync(x)
    if name in NATIVE:
        right = mix.mix_roll.prefix(ops,originals[NATIVE[name]],x,stream,1)[1]
        info = {}
    else:
        alt, gen = models[name if name in ARMS else "slots"]
        policy = "mixed" if name in ARMS or name=="shuffle" else name
        context = pad(x[:n].roll(1,0)) if name=="shuffle" else None
        right,info = roll.run(ops,base,alt,gen,x,stream,policy,context)
    bank = left.append(right)
    after = mix._sync(x)
    d,i,answer = mix._read(reader,x,bank,False)
    end = mix._sync(x)
    peak = torch.cuda.max_memory_allocated() if x.is_cuda else 0
    seconds = dict(total=end-start,generation=after-start,reader=end-after,
                   first=between-start,second=after-between)
    return (record(reader,x,bank,d,i),info,
            dict(seconds=seconds,peak=peak,extra=peak-before if x.is_cuda else 0))


def cycle(rows,shift):
    """For auxiliary start i, take query (i + shift) mod 4 with that start's noise."""
    def take(name):
        aux = [rows[roll.REPEATS[(i+shift)%4]][name][:,4+i] for i in range(4)]
        return torch.cat((rows["original"][name][:,:4],torch.stack(aux,1)),1)
    return Bank(take("energy"),take("grids"))


def pack(rows,info,trace,n):
    require(torch.equal(trace[42],rows["original"]["grids"][:,4:]),"native clock replay")
    result = {f:torch.stack([rows[k][f][:n] for k in NAMES],1).cpu().numpy() for f in FIELDS}
    result["early"] = torch.stack([trace[t][:n] for t in (7,21)],1).cpu().numpy()
    for field in ("mask","signal"):
        values = [torch.stack([info[k][field+str(t)][:n] for t in (7,21)],1) for k in GUARDS]
        result[field+"s"] = torch.stack(values,1).cpu().numpy()
    return result


@torch.no_grad()
def deploy(ops,originals,models,reader,tokens,repeat,progress=None):
    require(set(originals)==set(mix.SEEDS) and set(models)==set(ARMS)
            and all(not getattr(m,"training",False) for m in originals.values())
            and reader.arm=="private" and not reader.training and not torch.is_inference_mode_enabled()
            and tokens.ndim==2 and len(tokens)>=2 and len(tokens)%BATCH!=1
            and tokens.dtype in (torch.int64,torch.int32,torch.uint8),"invalid deployment")
    base = originals[SEED]
    probe = pad(tokens[:BATCH])
    first = draw(repeat,0)
    start = mix._sync(tokens)
    mix.mix_roll.probe(ops,base,list(originals.values()),probe,first)
    warm = {k:live(ops,originals,models,reader,probe,min(BATCH,len(tokens)),first,k)[:2]
            for k in LIVE}
    native = warm["original"][0]
    for alt,gen in models.values():
        off,_ = roll.run(ops,base,alt,gen,probe,first,"off")
        require(torch.equal(off.y,native["grids"][:,4:]) and torch.equal(off.e,native["energy"][:,4:]),
                "zero-gate GPU parity failed")
    warmup = mix._sync(tokens)-start
    blocks = {k:[] for k in LIVE}
    records = []
    for b,batch in enumerate(tokens.split(BATCH)):
        x, n, stream = pad(batch),len(batch),draw(repeat,b)
        offset = (b+repeat)%len(LIVE)
        rows,info = {},{}
        for k in LIVE[offset:]+LIVE[:offset]:
            row,extra,cost = live(ops,originals,models,reader,x,n,stream,k)
            if b==0:
                require(all(torch.equal(row[f],warm[k][0][f]) for f in FIELDS)
                        and all(torch.equal(extra[f],warm[k][1][f]) for f in extra),
                        "warm replay changed "+k)
            rows[k],info[k] = row,extra
            blocks[k].append(cost)
        if b==0:
            del warm
        for shift,k in enumerate(CYCLES):
            bank = cycle(rows,shift)
            d,i,_ = mix._read(reader,x,bank,False)
            row = record(reader,x,bank,d,i)
            if shift:
                rows[k] = row
            else:
                require(all(torch.equal(row[f],rows[k][f]) for f in FIELDS),"cycled proposals differ")
        trace = roll.native_trace(ops,base,x,stream)
        records.append(pack(rows,info,trace,n))
        if progress is not None:
            progress(b+1)
        if b==0 or (b+1)%16==0:
            print("C10 draw",repeat,"batches",b+1,flush=True)
    data = {k:np.concatenate([r[k] for r in records]) for k in records[0]}
    data.update(policies=np.asarray(NAMES),readers=np.asarray(READERS),
                draws=np.array([draw(repeat,b) for b in range(len(records))],dtype=np.int64))
    timing = dict(seed=SEED,repeat=repeat,batch=BATCH,padded=(-len(tokens))%BATCH,logical_depth=42,
                  serial_depth=84,per_policy_steps=336,executed_per_live_policy=len(records)*BATCH*336,
                  warmup_seconds=warmup,live={p:mix.summarize_times(blocks[p],len(tokens)) for p in LIVE},
                  probes=dict(canonical=True,zero_gates=True,native_replay=True,warm=True,cycles=True))
    return data,timing


def validate(data,repeat,n,length):
    """Independently recover every selector and protected lane from serialized data."""
    require(set(data)=={*FIELDS,"draws","policies","readers","early","masks","signals"}
            and all(isinstance(v,np.ndarray) and not np.ma.isMaskedArray(v) for v in data.values()),
            "unexpected C10 data")
    g,e,s,keep,choice,flat,flat_keep = (data[k] for k in FIELDS)
    early,active,signals = (data[k] for k in ("early","masks","signals"))
    require(data["policies"].tolist()==list(NAMES) and data["readers"].tolist()==list(READERS)
            and data["draws"].dtype==np.int64 and data["draws"].tolist()==[
                draw(repeat,b) for b in range((n+BATCH-1)//BATCH)]
            and g.shape==(n,len(NAMES),8,length) and g.dtype==np.uint8 and g.max()<=5
            and early.shape==(n,2,4,length) and early.dtype==np.uint8 and early.max()<=5
            and active.shape==signals.shape==(n,2,2,4) and active.dtype==np.bool_
            and signals.dtype==np.float32 and np.isfinite(signals).all() and (signals>=0).all()
            and e.shape==s.shape==flat.shape==keep.shape==flat_keep.shape==g.shape[:-1]
            and keep.dtype==flat_keep.dtype==np.bool_ and e.dtype==s.dtype==flat.dtype==np.float32
            and all(np.isfinite(v).all() for v in (e,s,flat)) and choice.dtype==np.uint8
            and choice.shape==(n,len(NAMES),len(READERS)),"bad C10 arrays")
    current = np.ones((n,2,4),dtype=bool)
    for t in (0,1):
        chosen = np.where(current,signals[:,:,t],np.inf).argmin(2)
        np.put_along_axis(current,chosen[...,None],False,axis=2)
        require(np.array_equal(current,active[:,:,t]),"wrong protected slots")
    for v in (g,e):
        require((v[:,:,:4]==v[:,:1,:4]).all(),"first four changed")
        for j,k in enumerate(GUARDS):
            locked = ~active[:,j,0]
            require(np.array_equal(v[:,NAMES.index(k),4:][locked],v[:,0,4:][locked]),
                    "protected start changed")
        for offset,k in enumerate(CYCLES):
            for i in range(4):
                src = NAMES.index(roll.REPEATS[(i+offset)%4])
                require(np.array_equal(v[:,NAMES.index(k),4+i],v[:,src,4+i]),"invalid cycle")
    votes = np.empty(g.shape[:-1],dtype=np.uint8)
    for i in range(8):
        same = (g==g[:,:,i:i+1]).all(-1)
        votes[:,:,i] = same.sum(-1)
        first = np.where(same,e,np.inf).argmin(-1)
        require(np.array_equal(keep[:,:,i],first==i) and
                np.array_equal(flat_keep[:,:,i],same.argmax(-1)==i),"duplicate mismatch")
    allowed = keep & (votes==votes.max(-1,keepdims=True))
    expected = np.stack((np.where(keep,s,-np.inf).argmax(-1),
                         np.where(allowed,e,np.inf).argmin(-1),
                         np.where(keep,e,np.inf).argmin(-1),
                         np.where(flat_keep,flat,-np.inf).argmax(-1)),axis=-1)
    require(np.array_equal(choice,expected),"reader choices do not replay")
