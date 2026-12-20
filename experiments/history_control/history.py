"""Two controls for distinguishing a stable personal history from a shared signal."""
import torch

if __package__:
    from ..answer_archive.reader import Reader
else:
    from reader import Reader

READERS = ("private","votes","own","ownvotes","joint")
FIT_SEEDS = (17,53,79,107)
BASE_SEEDS = (17,53)
STEPS = 9600


class Control(Reader):
    def __init__(self,kind,**kwargs):
        if kind not in READERS:
            raise ValueError(kind)
        super().__init__("joint" if kind in ("own","ownvotes") else kind,**kwargs)
        self.kind = kind

    def context(self,one,k,mode):
        if self.kind not in ("own","ownvotes"):
            return super().context(one,k,mode)
        if mode!="joint":
            raise ValueError("use unshuffled records")
        b,c,l,v = one.shape
        y = one.view(b,3,k,l,v)
        linked = self.record(y.permute(0,2,3,1,4).reshape(b,k,l,3*v))
        own = linked[:,None].expand(-1,3,-1,-1,-1).reshape(b,c,l,-1)
        if self.kind=="own":
            return own,own.mean(2,keepdim=True).expand_as(own)
        static = self.record(y.mean(2).transpose(1,2).reshape(b,l,3*v))
        return own,static[:,None].expand_as(own)


def model_for(kind,seed):
    torch.manual_seed(seed+2768)
    return Control(kind).cuda().to(memory_format=torch.channels_last)


def plan(hit,seed):
    good = hit.all(1)
    bad = ~hit.any(1)
    groups = [mask.nonzero().flatten() for mask in (~(good|bad),good,bad)]
    if not all(g.numel() for g in groups):
        raise ValueError("missing class")
    rng = torch.Generator().manual_seed(seed+571729)
    for s in range(1,STEPS+1):
        ids = torch.cat([g[torch.randint(len(g),(n,),generator=rng)]
                         for g,n in zip(groups,(8,2,2),strict=True)])
        size = 4 if s%4==0 and s<=2400 else 8
        lanes = torch.randperm(8,generator=rng)[:size]
        transform = int(torch.randint(8,(),generator=rng))
        yield s,ids,torch.cat([lanes+i*8 for i in range(3)]),transform


def pairwise(d,valid):
    """Report one misordering fraction per eligible layout, excluding duplicates."""
    pos,neg = valid&d.keep, ~valid&d.keep
    pairs = pos[:,:,None] & neg[:,None,:]
    total = pairs.sum((1,2))
    margin = d.score[:,:,None]-d.score[:,None,:]
    errors = ((2*(margin<0).long()+(margin==0).long())*pairs).sum((1,2))
    return torch.stack((errors,total),1).short()
