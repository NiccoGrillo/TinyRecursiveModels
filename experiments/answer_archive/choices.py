"""Pure functions for reading the same complete candidates across all policies."""
import numpy as np
import torch

SEEDS = (17,53)
PARTS = ("first","last")
CLOCKS = (0,1,3)
READERS = ("private","votes","joint")
BASES = ("terminal","archive","plurality")
NAMES = BASES+READERS+("shuffle","anchored","others")+tuple(
    f"{arm}_{mode}" for mode in ("nocount","crossfit") for arm in READERS)


def panel(a):
    """Select the ordinary solver at 42, 84 and 168 in time-major order."""
    if a.ndim not in (4,5) or a.shape[:2]!=(6,4) or a.shape[3]!=8:
        raise ValueError("use the six-arm eight-path outcome tensor")
    x = a[0,list(CLOCKS)].swapaxes(0,1)
    return np.ascontiguousarray(x.reshape(len(x),24,*x.shape[3:]))


def baselines(y,e):
    if y.ndim!=3 or y.shape[:2]!=e.shape or y.shape[1]!=24:
        raise ValueError("unaligned archive")
    # Count occurrences of exactly equal, complete grids. Keep repeated votes.
    counts = (y[:,:,None]==y[:,None,:]).all(-1).sum(-1)
    best = counts==counts.amax(1,keepdim=True)
    return dict(terminal=16+e[:,16:].argmin(1),archive=e.argmin(1),
                plurality=e.masked_fill(~best,torch.inf).argmin(1))


def pick(flags,indices):
    if (flags.ndim!=3 or flags.shape[-1]!=24 or flags.shape[:2]!=indices.shape
            or flags.dtype!=np.bool_ or indices.dtype.kind not in "ui"
            or indices.min()<0 or indices.max()>=24):
        raise ValueError("invalid or unmatched choice")
    return np.take_along_axis(flags,indices[...,None],axis=-1)[...,0]

class ProbeContext:
    """Optional history interventions for an already trained joint reader."""
    intervention = None

    def context(self,one,k,mode):
        if self.intervention is None:
            return super().context(one,k,mode)
        if mode!="joint" or k<3:
            raise ValueError("use complete joint records")
        b,c,l,v = one.shape
        if self.intervention=="anchored":
            # Undo the early rotations where the corresponding nomination is scored.
            linked,pooled = super().context(one,k,"shuffle")
            records = linked[:,:k]
            return torch.cat((records.roll(-1,1),records.roll(1,1),records),1),pooled
        if self.intervention!="others":
            raise ValueError(self.intervention)
        # Each recipient has the unmodified three-clock record for its own lane.
        # Rotate all other lanes in opposite directions at clocks 1 and 2.
        own,_ = super().context(one,k,mode)
        grids = one.view(b,3,k,l,v)
        static = self.record(grids.mean(2).transpose(1,2).reshape(b,l,3*v))
        order = torch.arange(k,device=one.device)
        pooled = []
        for j in range(k):
            others = torch.cat((order[:j],order[j+1:]))
            first,second = order.clone(),order.clone()
            first[others] = others.roll(1)
            second[others] = others.roll(-1)
            records = torch.cat((grids[:,0].index_select(1,first),
                                 grids[:,1].index_select(1,second),grids[:,2]),-1)
            pooled.append(.5*(static+self.record(records).mean(1)))
        return own,torch.stack(pooled,1).repeat(1,3,1,1)
