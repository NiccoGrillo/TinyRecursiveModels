"""Read the first full checkpoint from each known private fit, with no compute steps.

Run within the pinned training environment on CPU, with solver.py available.
The checkpoint loader is for this study's authenticated exports only. The output
contains aggregate state checks, no tensors, tokens, labels or machine paths.
"""
import json
from pathlib import Path
import sys
import torch

if __package__:
    from . import solver
else:
    import solver

require = solver.require


def inspect(job, seed):
    import pretrain as ebr
    from utils import checkpoint
    require(not torch.cuda.is_available(), "read-only CPU audit")
    solver.source(Path(ebr.__file__).resolve().parent)
    frozen = json.loads((job/"frozen.json").read_text())
    status = json.loads((job/"status.json").read_text())
    identity = frozen["identity"]
    require(status["seed"]==identity["seed"]==seed and seed in solver.SEEDS and
            identity["driver"]==solver.sha(solver.__file__) and identity["train"]==solver.TRAIN_SHA
            and identity["source"]==solver.SOURCE_SHA and frozen["training_only"]
            and not frozen["check_only"] and solver.sha(job/"frozen.json")==status["frozen_sha"],
            "unrecognized training run")
    step = solver.INTERVAL
    path = job/"checkpoints"/f"step_{step}.pth"
    expected = status["checkpoints"][str(step)]
    require(solver.sha(path)==expected,"checkpoint bytes differ from training receipt")
    if status["step"]==step:
        require(solver.sha(job/"resume.pt")==expected==status["resume_sha"],"stale resume copy")
    raw = checkpoint.load_checkpoint(str(path),map_location="cpu")
    require(raw["step"]==int(raw["grad_clip"]["count"])==step and raw["total_steps"]==solver.STEPS,
            "wrong scheduler or clipping position")
    require(raw["carry"] is not None and raw["train_dataset"]["train_state"] is not None
            and raw["rng"]["torch"] is not None and len(raw["rng"]["cuda"])==1
            and raw["python"] is not None and raw["numpy"] is not None, "lost carry or RNG")
    cfg = solver.configuration(ebr,job/"arrays",seed)
    train, metadata = solver.loader(ebr,cfg)
    state = ebr._build_train_state(cfg,metadata,torch.device("cpu"),0,1)
    checkpoint.load_model_state_dict(state.model, raw["model"], strict=True)
    state.ema_helper.load_state_dict(checkpoint.load_ema_shadow(raw))
    state.grad_clip.load_state_dict(raw["grad_clip"])
    train.dataset.load_state_dict(raw["train_dataset"])
    for opt,record in zip(state.optimizers, raw["optimizers"],strict=True):
        opt.load_state_dict(record)
        require(len(opt.state)>0, "missing optimizer moments")
    counts = solver.verify_optimizers(state)
    require(counts==status["optimizer_parameters"] and state.grad_clip.count==step and
            all(torch.isfinite(p).all() for p in state.ema_helper.shadow.values())
            and all(torch.isfinite(p).all() for p in state.model.parameters()),
            "incomplete optimizer state or nonfinite weights")
    return dict(job=job.name,seed=seed,step=step,sha256=expected,bytes=path.stat().st_size,
                optimizer_states=[len(o.state) for o in state.optimizers],ema_tensors=len(state.ema_helper.shadow),
                restored_cpu=["model","EMA","optimizers","clip","sampler"],
                present=["carry","CPU RNG","CUDA RNG","NumPy RNG","Python RNG"],updates_performed=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for folder,seed in zip(sys.argv[1:],solver.SEEDS,strict=True):
        print("CHECK",json.dumps(inspect(Path(folder),seed)),flush=True)
