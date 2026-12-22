"""C8. Paired 32+32 EBR training from scratch on the original Maze-Hard split."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import torch

if __package__:
    from . import c8_energy, c8_objective, c8_pairs, solver
else:
    import c8_energy, c8_objective, c8_pairs, solver

ARMS = ("tied_mean","tied_pair","split_mean","split_pair")
ROWS, STEPS = 64, 50000
SEED, OTHER_SEED = 17, 810017
HERE = Path(__file__).parent
require, sha, write = solver.require, solver.sha, solver.write


def read(path):
    return json.loads(path.read_text())


def digest(values):
    h = hashlib.sha256()
    for name,value in sorted(values.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def adjust(native_result, logits, step, paired, loss_fn):
    carry, loss, metrics, detached, halted = native_result
    c8_pairs.check(carry)
    labels = carry.current_data["labels"]
    require(logits.shape == (*labels.shape,6) and len(labels)==ROWS, "training grid shape")
    # Maze-Hard has no ignored cells. Keep all native interior and convergence losses.
    board = loss_fn(logits,labels,valid_mask=torch.ones_like(labels,dtype=torch.bool)).mean(-1)
    with torch.no_grad():
        grid = logits.argmax(-1)
        correct = (grid==labels).all(-1)
        a,b = grid.chunk(2)
        ca,cb = correct.chunk(2)
        repeated = ((a==b).all(-1) & ~ca & ~cb).float().mean()
    delta,extra = c8_objective.adjustment(board,correct,step,paired)
    total = loss+delta
    metrics.update(extra, c8_same_wrong_loss=repeated*ROWS, total_loss=total.detach())
    return carry, total, metrics, detached, halted


def paired_forward(head,loss_fn,step,paired,**kwargs):
    # Capture the differentiable endpoint before LossHead detaches requested outputs.
    batch = c8_pairs.pair_batch(kwargs.pop("batch"))
    cache = []
    def endpoint(module,inputs,out):
        cache.append(out[1]["logits"])
    handle = head.model.register_forward_hook(endpoint)
    try:
        native = head(batch=batch,**kwargs)
    finally:
        handle.remove()
    require(len(cache)==1, "expected one native segment")
    return adjust(native,cache[0],step,paired,loss_fn)


def make_head(head,arm,step,loss_fn):
    """Preserve native module names, trainer, checkpoints and parameter grouping."""
    require(arm in ARMS, "unregistered configuration")
    split, paired = arm.startswith("split"),arm.endswith("pair")
    c8_energy.install(head,split,OTHER_SEED)
    c8_pairs.install(head.model)
    # Pass a callable with the original forward method to avoid recursive dispatch.
    class Segment:
        model = head.model
        __call__ = staticmethod(head.forward)
    original = Segment()
    def forward(**kwargs):
        return paired_forward(original,loss_fn,step[0],paired,**kwargs)
    head.forward = forward
    return head


def train(args):
    import pretrain as ebr
    from models.losses import stablemax_cross_entropy
    out = args.out
    arm = args.arm
    job = os.environ.get("SLURM_JOB_ID","")
    require(job.isdigit() and job==out.name and arm in ARMS, "wrong C8 job")
    identity = dict(arm=arm,seed=SEED,other_seed=OTHER_SEED,train=solver.TRAIN_SHA,
                    paired_layouts=32,rows=ROWS,steps=STEPS,code=sha(out/"code.txt"))
    if args.resume:
        previous = args.resume.parent
        require(args.resume.name=="resume.pt" and read(previous/"c8.json")["identity"]==identity
                and sha(previous/"code.txt")==identity["code"],"C8 resume mismatch")
    factory,update = ebr.build_model,ebr.train_batch
    step = [0]
    gradients,handles = {},[]
    info = dict(identity=identity,job=job,training_only=True)
    write(out/"c8.json",info)
    def build(config,metadata,device):
        head = factory(config,metadata,device=device)
        initial = digest(head.state_dict())
        make_head(head,arm,step,stablemax_cross_entropy)
        params = c8_energy.counts(head)
        require(params["native"]==1773064 and params["extra"]==(524288 if arm.startswith("split") else 0),
                "unexpected model size")
        require(digest(c8_energy.native(head.state_dict(),"a"))==initial, "role A init changed")
        other = digest(c8_energy.native(head.state_dict(),"b"))
        require((other!=initial)==arm.startswith("split"), "role B init")
        def watch(key):
            def record(g):
                gradients[key]=g.detach().float().norm()
            return record
        for key,p in head.named_parameters():
            if key.endswith(("o_proj.weight","down_proj.weight",".other")):
                handles.append(p.register_hook(watch(key)))
        info.update(parameters=params,initial_a=initial,initial_b=other)
        write(out/"c8.json",info)
        print("C8 initialized",arm,params,flush=True)
        return head
    def advance(config,state,batch,global_batch_size):
        step[0] = state.step+1
        require(global_batch_size==ROWS,"wrong batch size")
        metrics = update(config,state,batch,global_batch_size)
        if handles:
            for handle in handles:
                handle.remove()
            handles.clear()
            norms = {k:float(v) for k,v in gradients.items()}
            require(len(norms)==(8 if arm.startswith("split") else 4)
                    and all(math.isfinite(v) and v>0 for v in norms.values()),"missing role gradients")
            info["first_gradient_norms"]=norms
            write(out/"c8.json",info)
            print("C8 gradient check",norms,flush=True)
        if metrics is not None and (state.step==1 or state.step%100==0):
            summary={k[9:-5]:float(v) for k,v in metrics.items()
                     if k.startswith("train/c8_") and k.endswith("_loss")}
            require(all(math.isfinite(x) for x in summary.values()) and
                    abs(summary["grad_a"]+summary["grad_b"]-1)<1e-5, "invalid C8 diagnostics")
            write(out/"roles.json",dict(step=state.step,**summary))
        return metrics
    ebr.build_model,ebr.train_batch = build,advance
    try:
        solver.run(args)
    finally:
        ebr.build_model,ebr.train_batch = factory,update
    status=read(out/"status.json")
    if status["completed"]:
        path=out/"solver.pth"
        require(status["step"]==STEPS and sha(path)==status["solver_sha"],"final solver integrity")
        final=torch.load(path,map_location="cpu",weights_only=False)
        shadow=final["ema"]["shadow"]
        roles={role:digest(c8_energy.native(shadow,role)) for role in ("a","b")}
        require((roles["a"]!=roles["b"])==arm.startswith("split"),"final roles")
        write(out/"done.json",dict(**info,step=STEPS,roles=roles,solver=sha(path),status=sha(out/"status.json")))
        print("C8 sealed",arm,roles,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=ARMS,required=True)
    for k in ("out","train","resume"):
        cli.add_argument("--"+k,type=Path,required=k!="resume")
    cli.set_defaults(check_only=False,seed=SEED,seconds=31500)
    train(cli.parse_args())
