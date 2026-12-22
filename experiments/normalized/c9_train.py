"""C9. Persistent role projections on the unmodified EBR loss, sampler and recurrent schedule."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import torch

if __package__:
    from . import c8_energy, solver
else:
    import c8_energy, solver


ARMS = ("split17", "split53", "split107", "tied17")
STEPS = 50000
ROWS = 64
require, sha, write = solver.require, solver.sha, solver.write


def settings(arm):
    require(arm in ARMS, "unknown C9 fit")
    split = arm.startswith("split")
    seed = int(arm[5:] if split else arm[4:])
    return split, seed, 810000+seed


def identity(arm, code):
    split, seed, other = settings(arm)
    return dict(arm=arm, seed=seed, other_seed=other, split=split, train=solver.TRAIN_SHA,
                rows=ROWS, steps=STEPS, schedule="native", code=code)


def read(path):
    return json.loads(path.read_text())


def digest(values):
    h = hashlib.sha256()
    for name,value in sorted(values.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class RoleCounts:
    """Observe actual completed training rows. No changes to carry, loss, batch or RNG."""
    def __init__(self):
        self.total = None
        self.steps = 0

    @torch.no_grad()
    def __call__(self, module, args, output):
        carry, result = output
        halted = carry.halted
        labels = carry.current_data["labels"]
        require(halted.shape == (ROWS,) and labels.shape[0] == ROWS, "C9 batch changed")
        match = (result["logits"].argmax(-1) == labels).all(-1)
        counts = torch.stack([halted, match & halted]).reshape(2, 2, ROWS//2).sum(-1)
        self.total = counts if self.total is None else self.total + counts
        self.steps += 1

    def take(self, step):
        require(self.steps > 0, "missing C9 diagnostics")
        halted, solved = self.total.cpu().tolist()
        values = dict(step=step, window=self.steps, halted=halted, solved=solved)
        require(all(0 <= s <= n <= (ROWS//2)*self.steps for s,n in zip(solved,halted)),
                "invalid native counts")
        self.total = None
        self.steps = 0
        return values


def train(args):
    import pretrain as ebr
    out, arm = args.out, args.arm
    job = os.environ.get("SLURM_JOB_ID","")
    require(job.isdigit() and job==out.name and args.resume is None, "fresh C9 run required")
    fit = identity(arm,sha(out/"code.txt"))
    require(args.seed==fit["seed"], "mismatched seed")
    factory, update = ebr.build_model, ebr.train_batch
    counts, gradients, handles = RoleCounts(), {}, []
    info = dict(identity=fit,job=job,training_only=True)
    write(out/"c9.json",info)

    def build(config, metadata, device):
        head = factory(config,metadata,device=device)
        initial = digest(head.state_dict())
        c8_energy.install(head,fit["split"],fit["other_seed"])
        params = c8_energy.counts(head)
        require(params["native"]==1773064 and params["extra"]==524288*int(fit["split"]),
                "unexpected C9 shape")
        require(digest(c8_energy.native(head.state_dict(),"a"))==initial, "role A init changed")
        other = digest(c8_energy.native(head.state_dict(),"b"))
        require((other!=initial)==fit["split"], "role B init")
        def watch(key):
            def record(g):
                gradients[key]=g.detach().float().norm()
            return record
        for key,p in head.named_parameters():
            if key.endswith(("o_proj.weight","down_proj.weight",".other")):
                handles.append(p.register_hook(watch(key)))
        head.model.register_forward_hook(counts)
        info.update(parameters=params,initial_a=initial,initial_b=other)
        write(out/"c9.json",info)
        print("C9 initialized",arm,params,flush=True)
        return head

    def advance(config,state,batch,global_batch_size):
        require(global_batch_size==ROWS,"wrong batch size")
        metrics = update(config,state,batch,global_batch_size)
        if handles:
            for handle in handles:
                handle.remove()
            handles.clear()
            norms = {k:float(v) for k,v in gradients.items()}
            require(len(norms)==(8 if fit["split"] else 4)
                    and all(math.isfinite(v) and v>0 for v in norms.values()),"missing role gradients")
            info["first_gradient_norms"]=norms
            write(out/"c9.json",info)
        if metrics is not None and (state.step==1 or state.step%100==0):
            block = counts.take(state.step)
            write(out/"roles.json",block)
            print("role_counts",json.dumps(block),flush=True)
        return metrics

    ebr.build_model, ebr.train_batch = build, advance
    try:
        solver.run(args)
    finally:
        ebr.build_model, ebr.train_batch = factory, update
    status=read(out/"status.json")
    require(status["completed"] and status["step"]==STEPS,"incomplete C9 training")
    path=out/"solver.pth"
    require(sha(path)==status["solver_sha"],"final solver integrity")
    final=torch.load(path,map_location="cpu",weights_only=False)
    shadow=final["ema"]["shadow"]
    roles={role:digest(c8_energy.native(shadow,role)) for role in ("a","b")}
    require((roles["a"]!=roles["b"])==fit["split"],"final roles")
    write(out/"done.json",dict(**info,step=STEPS,roles=roles,solver=sha(path),status=sha(out/"status.json")))
    print("C9 sealed",arm,roles,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=ARMS,required=True)
    for k in ("out","train"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.set_defaults(check_only=False,resume=None,seconds=31500)
    args = cli.parse_args()
    args.seed = settings(args.arm)[1]
    train(args)
