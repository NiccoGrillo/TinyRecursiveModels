"""One fixed-budget Maze-Hard EBR fit. Run from a training-only Isambard stage.

PYTHONPATH must put the pinned EBR tree ahead of the TRM tree. Use
  python -u solver.py --train .../train.csv --out JOB --seed 17 --seconds 31500
The check-only path validates the preset and sampler without constructing a
model. A guarded job produces resume.pt. Start the next job in a new directory
with the same seed and --resume OLD/resume.pt. Only step 50,000 is exported.

The release's recommended train/maze_hard_fast preset uses fused attention
and adaptive clipping. Its numerical backend differs from the older public
maze.pth metadata. No evaluation split, pretrained weights or augmentation.
Sources: https://arxiv.org/html/2611.08977v1#A1.SS2,
https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import time

import numpy as np
import torch

REVISION = "5036bda850a3db12f0db381935d1a4cbbfda9c30"
PRESET = "train/maze_hard_fast"
TRAIN_SHA = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"
SOURCE_SHA = "9bffaa722c0d5f17f20e3a48cb48c64ffc5ece6f0c9f28a20107f130effe6439"
SEEDS = (17, 53, 107)
STEPS, BATCH, INTERVAL = 50000, 64, 5000
# Output of the pinned dataset.build_maze_hard_dataset.convert_subset("train")
# with its default options and the above file. No downloader or CLI dependency.
BUILT = {
    "all__group_indices.npy": "8e1237f248ecff97e22387e835f3845a3cd4c6a4af7a125a57724a0fea1e8b0a",
    "all__inputs.npy": "7a18d70e57ac0770ef392d1976a6c23b51f4acbff763bb1ef7c724a21b41dec4",
    "all__labels.npy": "e9befbd171a2386da9218a940102df9c96a3401a7bd16c7cab107be16c1eeee8",
    "all__puzzle_identifiers.npy": "ab73033e922426e7ab6bc1277db2bf5399476f6e97aed84417e22d9876380837",
    "all__puzzle_indices.npy": "8e1237f248ecff97e22387e835f3845a3cd4c6a4af7a125a57724a0fea1e8b0a",
    "dataset.json": "618667fbd585b1ae319ba2ee38c9b41badf00e9cf6cba020888081279a6fe430",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for buf in iter(lambda: stream.read(1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def source(root):
    patterns = ("pretrain.py", "models/**/*.py", "utils/*.py", "config/cfg_pretrain.yaml",
                "config/dataset/maze_hard.yaml", "config/train/maze_hard*.yaml", "config/arch/ebr.yaml",
                "dataset/common.py", "dataset/puzzle_dataset.py", "dataset/__init__.py",
                "evaluators/maze_path.py", "evaluators/in_loop.py", "evaluators/__init__.py")
    files = sorted(p for pattern in patterns for p in root.glob(pattern))
    text = "".join(f"{sha(p)}  {p.relative_to(root).as_posix()}\n" for p in files)
    require(hashlib.sha256(text.encode()).hexdigest() == SOURCE_SHA, "unexpected EBR source or preset")


def prepare(train, dst):
    from dataset.common import MAZE_CHARSET, write_hrm_split
    require(sha(train) == TRAIN_SHA and MAZE_CHARSET == "# SGo", "unrecognized training file or alphabet")
    dst.mkdir()
    with train.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1000, "training row count")
    lookup = np.zeros(256, np.uint8)
    lookup[list(MAZE_CHARSET.encode())] = np.arange(1,6)
    def encode(key):
        raw = "".join(row[key] for row in rows).encode("ascii")
        return lookup[np.frombuffer(raw, np.uint8)].reshape(1000,900)
    indices = np.arange(1001, dtype=np.int32)
    arrays = dict(inputs=encode("question"), labels=encode("answer"), group_indices=indices,
                  puzzle_indices=indices, puzzle_identifiers=np.zeros(1000, np.int32))
    meta = dict(pad_id=0, ignore_label_id=0, blank_identifier_id=0, vocab_size=6, seq_len=900,
                num_puzzle_identifiers=1, total_groups=1000, mean_puzzle_examples=1.0,
                sets=["all"], total_samples=None)
    write_hrm_split(str(dst), "train", arrays, meta)
    require({p.name: sha(p) for p in (dst/"train").iterdir()} == BUILT, "builder parity")
    return arrays


def configuration(ebr, data, seed, resume=None):
    require(seed in SEEDS, "unregistered fit")
    cfg, _ = ebr.compose_config(PRESET, [f"seed={seed}", "eval_interval_steps=null", "wandb_mode=disabled"])
    cfg.dataset.data_path = str(data)
    cfg.run_name = f"ebr_maze_hard_fast_s{seed}"
    cfg.load_checkpoint = str(resume) if resume else None
    require(cfg.max_steps == STEPS and cfg.global_batch_size == BATCH and cfg.epochs == 60000
            and cfg.train_epochs_per_iter == 2500 and cfg.dataset.vectorized_sampler
            and cfg.seed == seed and cfg.eval_interval_steps is None and cfg.eval_rng == "reseed"
            and cfg.checkpoint_interval_steps == INTERVAL and cfg.attention_self_test == "first_step",
            "unexpected schedule or sampler")
    require((cfg.lr, cfg.lr_warmup_steps, cfg.lr_cooldown_steps, cfg.weight_decay, cfg.ema_rate)
            == (1e-4,500,None,.1,.999) and (cfg.beta1,cfg.beta2) == (.9,.95)
            and cfg.grad_clip_adaptive == 4 and cfg.grad_clip_relative is None
            and not cfg.muon_split_fused, "unexpected optimizer")
    from models.energy import EnergyConfig
    arch = EnergyConfig(seq_len=900, vocab_size=6, **cfg.arch.__pydantic_extra__)
    require((arch.board_height,arch.board_width,arch.hidden_size,arch.num_layers,arch.num_heads)
            == (30,30,256,2,4) and arch.forward_dtype == "bfloat16" and arch.energy_cell_activation == "softplus"
            and arch.attn_backend == arch.attn_nograd_backend == arch.rope_impl == "fused"
            and arch.energy_compile and arch.descent_wrapper_compile and arch.avoid_host_syncs,
            "unexpected architecture")
    require(arch.cycles == 21 and arch.grad_cycles == 7 and arch.randomize_min_cycles == 15
            and (arch.reset_cycles_low,arch.reset_cycles_high) == (7,15)
            and (arch.step_size_low,arch.step_size_high,arch.step_size) == (200,250,250)
            and arch.training_noise_scale == .4 and arch.init_std == 1 and arch.halt_max_steps == 6
            and arch.halt_exploration_prob == .1 and arch.convergence_window == 2
            and (arch.convergence_threshold,arch.convergence_temperature) == (.75,.05)
            and cfg.arch.loss.convergence_loss_weight == .5 and arch.explore_k == 1
            and not arch.noisy_solution_init and arch.late_nearest_ce_steps == 0,
            "unexpected recurrent training recipe")
    return cfg


def loader(ebr, config):
    return ebr.create_dataloader(config,"train",test_set_mode=False,epochs_per_iter=2500,
                                 global_batch_size=BATCH,rank=0, num_replicas=1)


def sampler_check(ebr, cfg, arrays):
    """Match the first two shuffles and resume at a dropped-tail boundary. Use throwaway loaders."""
    train, metadata = loader(ebr,cfg)
    require(metadata.total_samples == metadata.total_groups == 1000 and metadata.seq_len == 900
            and metadata.vocab_size == 6 and train.num_workers == 0, "loader metadata")
    batches = iter(train)
    expected = np.random.Generator(np.random.Philox(seed=cfg.seed+1))
    ids = np.stack([expected.permutation(1000)[:960] for _ in range(2)]).reshape(-1,BATCH)
    for i, index in enumerate(ids):
        name,batch,size = next(batches)
        require(name == "all" and size == BATCH, "batch size")
        for field in ("inputs","labels","puzzle_identifiers"):
            require(np.array_equal(batch[field].numpy(), arrays[field][index]), "sampling mismatch "+field)
        if i == 14:
            copy, _ = loader(ebr,cfg)
            copy.dataset.load_state_dict(train.dataset.state_dict())
            resumed = iter(copy)
        if i > 14:
            _,other,_ = next(resumed)
            require(all(torch.equal(other[k],v) for k,v in batch.items()), "sampler replay")
    return hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()


def gpu_setup(out):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "need one visible GH200")
    torch.cuda.init()
    require("GH200" in torch.cuda.get_device_name(), "expected Isambard GH200")
    # Use the actual loaded driver, bypass the container's stale ldconfig CUDA path.
    driver = next(Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/libcuda.so" in line and Path(line.split()[-1]).is_file())
    (out/"libcuda.so").symlink_to(driver)
    os.environ["TRITON_LIBCUDA_PATH"] = str(out)
    import triton
    return dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, triton=triton.__version__)


def verify_optimizers(state):
    from utils.optim import Muon, AdaptiveGradClip
    muon, adam = state.optimizers
    require(isinstance(muon,Muon) and isinstance(adam,torch.optim.AdamW)
            and isinstance(state.grad_clip, AdaptiveGradClip) and state.grad_clip.z == 4
            and state.grad_clip.window == 200 and state.grad_clip.min_history == 50, "optimizer types")
    m,a = muon.param_groups[0],adam.param_groups[0]
    require(len(muon.param_groups)==len(adam.param_groups)==1 and m["momentum"]==.95
            and m["ns_steps"]==5 and a["betas"]==(.9,.95) and a["eps"]==1e-8
            and a["weight_decay"]==m["weight_decay"]==.1 and state.ema_helper.mu==.999
            and list(state.optimizer_lrs)==[1e-4,1e-4], "optimizer hyperparameters")
    parameters = dict(state.model.named_parameters())
    groups = {id(p) for p in a["params"]}, {id(p) for p in m["params"]}
    require(not groups[0] & groups[1] and groups[0] | groups[1] ==
            {id(p) for p in parameters.values() if p.requires_grad}, "optimizer coverage")
    for name,p in parameters.items():
        use_adam = p.ndim != 2 or any(s in name.lower() for s in ("embed","lm_head","energy_head.output"))
        require(not p.requires_grad or id(p) in groups[0 if use_adam else 1], "wrong optimizer for "+name)
    require(set(state.ema_helper.shadow)=={n for n,p in parameters.items() if p.requires_grad}, "EMA coverage")
    return dict(muon=sum(p.numel() for p in m["params"]),adamw=sum(p.numel() for p in a["params"]))


def resume_record(path, identity):
    """Accept only a checkpoint matching the previous fit receipt."""
    if path is None:
        return None
    folder = path.parent
    status = json.loads((folder/"status.json").read_text())
    old = json.loads((folder/"frozen.json").read_text())
    require(old["identity"]==identity and status["frozen_sha"]==sha(folder/"frozen.json")
            and 0 < status["step"] < STEPS and not status["completed"]
            and sha(path)==status["resume_sha"], "wrong resume source, fit or checkpoint")
    return status


def link_checkpoint(path, out):
    tmp = out/"resume.pt.tmp"
    try:
        os.link(path,tmp)
    except OSError:
        shutil.copyfile(path,tmp)
    tmp.replace(out/"resume.pt")


def export(state, cfg, out):
    from utils.runtime import tree_to_cpu_detached
    require(state.step == STEPS, "only export the registered final step")
    shadow = tree_to_cpu_detached(state.ema_helper.state_dict())
    model = tree_to_cpu_detached(state.model.state_dict())
    require(all(torch.isfinite(v).all() for d in (model,shadow) for v in d.values()), "nonfinite final model")
    payload = dict(step=STEPS, model=model, ema=dict(mu=state.ema_helper.mu,shadow=shadow),config=cfg.model_dump())
    tmp = out/"solver.pth.tmp"
    torch.save(payload,tmp)
    tmp.replace(out/"solver.pth")
    return sha(out/"solver.pth")


def run(args):
    started = time.monotonic()
    out = args.out.absolute()
    out.mkdir(exist_ok=True, parents=True)
    require(not any((out/name).exists() for name in ("frozen.json","arrays","metrics.jsonl",
                                                      "status.json","checkpoints","solver.pth")),
            "new job directory required")
    require(0 < args.seconds <= 31500, "invalid GPU deadline")
    os.environ["EBR_FUSED_ATTN_IMPL"] = "triton"  # upstream scripts/train.sh, no backend substitution
    os.environ["WANDB_MODE"] = "disabled"
    device_info = {} if args.check_only else gpu_setup(out)
    import pretrain as ebr
    import hydra
    import omegaconf
    import pydantic
    require(pydantic.__version__.startswith("2.") and tuple(map(int,torch.__version__.split(".")[:2])) >= (2,6),
            "PyTorch >= 2.6 and pydantic 2 required")
    source(Path(ebr.__file__).resolve().parent)
    info = dict(**device_info, torch=str(torch.__version__), python=platform.python_version(), numpy=np.__version__,
                hydra=hydra.__version__, omegaconf=omegaconf.__version__, pydantic=pydantic.__version__)
    write(out/"environment.json", info)
    print("environment", info, flush=True)
    data = out/"arrays"
    arrays = prepare(args.train, data)
    cfg = configuration(ebr,data,args.seed,args.resume)
    sampled = sampler_check(ebr,cfg,arrays)
    del arrays
    identity = dict(seed=args.seed,train=TRAIN_SHA,split=BUILT,preset=PRESET,revision=REVISION,
                    source=SOURCE_SHA,driver=sha(__file__),sampler=sampled,environment=info)
    old = resume_record(args.resume, identity)
    frozen = dict(identity=identity,config=cfg.model_dump(),seconds=args.seconds,
                  training_only=True,check_only=args.check_only,
                  resume_sha=old["resume_sha"] if old else None,initial_step=old["step"] if old else 0)
    write(out/"frozen.json",frozen)
    frozen_sha = sha(out/"frozen.json")
    print("verified source, preset and training-only sampler", frozen_sha, flush=True)
    if args.check_only:
        return
    require(int(os.getenv("WORLD_SIZE","1")) == 1, "single-GPU only")
    rank,world = ebr.init_distributed()
    require((rank,world)==(0,1), "single-process only")
    device = torch.device("cuda")
    # Match pretrain._train up through resume. All independent sampler audits
    # precede the official reseed. _open_eval_set returns before reading a split.
    ebr.seed_everything(cfg.seed)
    train, metadata = loader(ebr,cfg)
    require(ebr._open_eval_set(cfg) is None, "in-loop evaluation prohibited")
    state = ebr._build_train_state(cfg,metadata,device,rank,world)
    resumed = ebr.load_training_state(cfg,state,train)
    require((resumed is None)==(old is None) and state.total_steps==STEPS and state.steps_per_epoch==15
            and state.step==frozen["initial_step"], "unexpected training progress")
    if resumed:
        require(state.carry is not None and state.grad_clip.count == state.step
                and resumed["rng_fix"] is not None and train.dataset.state_dict()["train_state"] is not None,
                "incomplete resume state")
    optimizer_counts = verify_optimizers(state)
    print("verified optimizers and EMA coverage",optimizer_counts,flush=True)
    cfg.checkpoint_path = str(out/"checkpoints")
    logger = ebr.MetricLogger(str(out),cfg,cfg.run_name,resume=bool(resumed))
    initial = state.step
    fit_start = time.monotonic()
    checkpoints = {}

    def record(event, completed=False, reason=None, final_sha=None):
        write(out/"status.json", dict(seed=cfg.seed, state=event, completed=completed, step=state.step,
              initial_step=initial, total_steps=STEPS, elapsed_s=time.monotonic()-started,
              fit_seconds=time.monotonic()-fit_start, frozen_sha=frozen_sha, optimizer_parameters=optimizer_counts,
              stop_reason=reason, checkpoints=checkpoints, resume_sha=checkpoints.get(str(state.step)),
              solver_sha=final_sha))

    class Guard(ebr.StopSignal):
        def stop_reason(self, device, world):
            why = super().stop_reason(device,world)
            if why is None and time.monotonic()-started >= args.seconds:
                return "wallclock_guard"
            return why

    class AuditedRun(ebr.Run):
        def log_step(self, metrics, start):
            step = self.state.step
            require(math.isfinite(metrics["train/total_loss"]) and
                    math.isfinite(metrics.get("train/grad_norm/total",0)), "nonfinite training metric")
            super().log_step(metrics,start)
            if step == initial+1 or step%100 == 0:
                elapsed = time.monotonic()-fit_start
                speed = (step-initial)/max(elapsed,1e-9)
                progress = dict(step=step, total_steps=STEPS, updates_per_s=speed, fit_seconds=elapsed,
                                eta_minutes=(STEPS-step)/speed/60, elapsed_s=time.monotonic()-started,
                                peak_bytes=torch.cuda.max_memory_allocated(), seed=cfg.seed,
                                loss=metrics["train/total_loss"],lr=metrics["train/lr"],
                                halted_train_exact=metrics.get("train/exact_accuracy"))
                write(out/"progress.json",progress)
                print("progress",json.dumps(progress),flush=True)

        def checkpoint(self):
            # run_id=None gives the upstream filename step_<step>.pth. This
            # contains optimizer, EMA, sampler, all RNGs, clip window and carry.
            super().checkpoint()
            path = out/"checkpoints"/f"step_{self.state.step}.pth"
            link_checkpoint(path,out)
            checkpoints[str(self.state.step)] = sha(path)
            record("checkpointed")

    job = AuditedRun(cfg,state,train,None,None,str(out),logger,device,rank,world)
    guard = Guard()
    handlers = {sig: signal.signal(sig,guard.request_stop) for sig in (signal.SIGTERM,signal.SIGUSR1)}
    record("running")
    try:
        # Keep the entire release loop, including EMA after each update and
        # restoration of the saved RNG after recreating a loader iterator.
        reason = ebr._train_loop(job,guard,rng_fix=(resumed or {}).get("rng_fix"))
        require(state.step in range(initial+1,STEPS+1) and str(state.step) in checkpoints,
                "no resumable progress")
        require(all(str(i) in checkpoints for i in range(INTERVAL,STEPS+1,INTERVAL)
                    if initial < i <= state.step), "missing intermediate checkpoint")
        completed = state.step == STEPS
        final_sha = export(state,cfg,out) if completed else None
        record("completed" if completed else "stopped",completed,reason or "target_reached",final_sha)
        print("completed" if completed else "guarded",state.step,final_sha or reason,flush=True)
    finally:
        logger.finish()
        for sig,previous in handlers.items():
            signal.signal(sig,previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True,choices=SEEDS)
    parser.add_argument("--seconds",type=int,default=31500)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check-only",action="store_true")
    run(parser.parse_args())
