"""Policy plug-in for the locked Sudoku evaluator. No change to its source."""
from . import sudoku as bench

GROUPS = {"third": (6,11), "ordinary": (6,11)}
ARMS = {name+str(i):(name,i) for name in GROUPS for i in range(3)}


def content_choices(x, p, name):
    """Reuse the exact top-two operation including its tie convention."""
    import torch
    values, idx = p[...,2:].topk(2,dim=-1)
    margin = (values[...,0]-values[...,1]).masked_fill(x!=1,torch.inf)
    site = margin.argmin(1)
    row = torch.arange(len(x),device=x.device)
    pair = idx[row,site]
    yield x.scatter(1,site[:,None],(pair[:,:1]+2).to(x.dtype))
    if name=="ordinary":
        yield x
    else:
        bench.require(name=="third","unknown content condition")
        remaining = p[row,site,2:].scatter(1,pair,-torch.inf)
        third = remaining.argmax(1,keepdim=True)+2
        yield x.scatter(1,site[:,None],third.to(x.dtype))


def capture(model,x,group):
    import torch
    from ..branch_controls import policies as p
    batch=p.inputs(x)
    state=model.initial(batch)
    blank=x==1
    grids, scores=[],[]
    def record(logits,carry):
        probs=p.probabilities(logits)
        highest=probs.amax(-1)
        avg=(highest*blank).sum(1)/blank.sum(1)
        low=highest.masked_fill(~blank,1.).amin(1)
        scores.append(torch.stack((avg,low,model.q_logit(carry)),1))
        grids.append(logits.argmax(-1).byte())
        return probs
    for _ in range(9):
        state,z=model.step(state,batch)
    probs=record(z,state)
    for proposal in content_choices(x,probs,group):
        child,_=model.step(state,p.inputs(proposal))
        child,z=model.step(child,batch)
        record(z,child)
    return p.Panel(x,torch.stack(grids,1),torch.stack(scores,1))


def solve(model,x,name,batch_index):
    import torch
    from ..branch_controls import policies as p
    group,draw=ARMS[name]
    seed=bench.ROOT+100*batch_index+10*draw
    trace=bench.Traced(model,False)
    view=p.symmetry(x,seed+7)
    a=capture(trace,x,group)
    b=capture(trace,view.apply(x),group)
    bank=torch.cat((a.grids,view.invert(b.grids)),1)
    scores=torch.cat((a.features,b.features),1)[...,0]
    chosen=bank[torch.arange(len(x),device=x.device),scores.argmax(1)]
    bench.require((trace.work,trace.depth,bank.shape[1])==(26,11,6),"work mismatch")
    return chosen,bank


if __name__=="__main__":
    # This entry point runs in a separate process. Keep the primary evaluator byte-identical.
    bench.GROUPS,bench.ARMS,bench.solve=GROUPS,ARMS,solve
    bench.main()
