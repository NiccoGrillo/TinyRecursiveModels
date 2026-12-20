"""Frozen native execution, paired training and Isambard acceptance checks."""
from dataclasses import dataclass
import hashlib
import json
import math
import time

import torch

from backbone import energy, fresh, step, checked
from branches import load_base, prime
from budget import visible
from feedback import strict, verify
from history import model_for
from io_utils import digest, save_json, sources
from models.losses import log_stablemax
from pg_cache import DEPTH, SOURCES, RANGES, signature, load_bank, embeddings, source_bank, key
from pg_model import (Generator, ARMS, BATCH, ACTIONS, ROLES, RADIUS, STEPS, PEAK, WARM,
                      EMA, CHECKS, cycle, plan, rate, policy_loss, switches)
from proposal import replay_value


READERS = {
    17: "26c250a7d9687088a15f5f59c911d740f2cce9d564234502f54bf3ce4657897c",
    53: "5ced62c4f9d45b882076a55a6993b0114ad8d1838a97d9f27baabf201ad9774d",
}


def models(data, seed):
    base = load_base(data, seed).cuda().eval()
    with torch.enable_grad():
        prime(base)
    checkpoint = checked(data / "readers" / f"{seed}_private_9600.pt", READERS[seed])
    raw = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (raw["arm"], raw["seed"], raw["step"]) != ("private", seed, 9600):
        raise ValueError("wrong frozen reader")
    reader = model_for("private", seed).requires_grad_(False).eval()
    reader.load_state_dict(raw["ema"], strict=True)
    c = base.config
    torch.manual_seed(seed+53728)
    model = Generator(c.hidden_size, c.vocab_size, (c.board_height, c.board_width)).cuda()
    return base, reader, model


@dataclass
class Result:
    g: torch.Tensor       # [B,K,L]
    e: torch.Tensor       # [B,K]
    op: object
    edges: torch.Tensor
    start: torch.Tensor
    delta: torch.Tensor
    g0: torch.Tensor | None
    e0: torch.Tensor | None
    logp: torch.Tensor | None
    early: list


def generate(base, generator, tokens, source_p, draw, arm, mode="policy",
             paired=False, sample=False):
    """Run the second wave only. The caller supplies immutable source records.

    Set sample=True for the training action and donor dropout. Set paired=True
    to obtain untreated twins for grading. Neither affects future noise. The
    ordinary deployment call needs neither and accepts no target arguments.
    """
    b, k = source_p.shape[:2]
    grade = torch.is_grad_enabled()
    if grade and (not paired or not base.training or mode == "off"):
        raise ValueError("enable gradients only for paired fitting with base.train()")
    if sample and mode != "policy":
        raise ValueError("no intervention during sampled training")
    with torch.no_grad():
        torch.cuda.manual_seed(draw)
        x = embeddings(base, tokens, k)
        z0 = fresh(base, x)
        initial = z0.unflatten(0, (k, b)).transpose(0, 1)
        edges = cycle(torch.rand(b, k, device=x.device).argsort(1))
        roles = torch.randn(b, k, ROLES, device=x.device)
        drop = torch.rand(b, k, device=x.device) if sample else None
        route = torch.rand(b, k, device=x.device) if sample else None
    if mode == "off":
        op, state = None, initial
    else:
        op = generator(x[:b], initial, source_p, edges, roles, arm, mode, drop, route)
        state = op.z
    z = state.transpose(0, 1).flatten(0, 1).contiguous()
    delta = (state.detach().float()-initial.float()).square().mean((-2,-1)).sqrt()
    torch.cuda.manual_seed(draw+7)

    def unpack(t):
        return t.unflatten(0, (k, b)).transpose(0, 1).contiguous()

    def probabilities(state):
        return unpack(log_stablemax(base.decode(state).double(), -1).float())

    early = []
    for t in range(1, DEPTH+1):
        # Replay the inference value exactly. The fused first- and second-
        # derivative kernels can round differently. The local Jacobian is from
        # the graded kernel at this same inference state (conditional_paths).
        with torch.no_grad():
            eps = .4*torch.randn_like(z)
            actual = step(base, z, x, eps)
            if paired:
                z0 = step(base, z0, x, eps)
        if grade:
            derivative = step(base, z, x, eps)
            if not derivative.requires_grad:
                raise RuntimeError("detached descent within graded rollout")
            z = replay_value(actual, derivative)
            if t in (6, 18, 30):
                early.append(probabilities(z))
        else:
            z = actual
    logp = probabilities(z) if grade else None
    with torch.no_grad():
        def finish(state):
            return unpack(base.decode(state).argmax(-1).byte()), unpack(energy(base, state, x))
        g, e = finish(z)
        g0, e0 = finish(z0) if paired else (None, None)
    return Result(g, e, op, edges, state, delta, g0, e0, logp, early)


@torch.no_grad()
def pick(reader, x, grid, energy):
    """Select one of the visible 42-step nominations. Return [B] indices."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        decision = visible(reader, x, grid, energy, grid.shape[1], 42)
    if not torch.isfinite(decision.score).all():
        raise FloatingPointError("invalid private-reader score")
    return decision.choose()


EVENTS = ("layouts", "source_available", "base_available", "available",
          "base_selected", "selected", "rescued", "harmed", "added", "lost",
          "changed_challengers", "challenger_wins", "challenger_losses",
          "challenger_hits", "shadow_hits", "new_from_failed_sources")


@torch.no_grad()
def grade(reader, batch, out, all_plans=True):
    """Counterfactual credit concerns a real deployed answer, not reader scores.

    Retain the four sources for every decision. Replace one worker at a time
    with its same-noise ordinary twin. Recompute duplicate suppression and
    selection independently for every switch. Flags are never used by pick().
    """
    x, y = batch["x"], batch["y"]
    k = out.g.shape[1]
    masks = switches(k, x.device)
    if not all_plans:
        masks = masks[[0, -1]]
    ids = []
    for m in masks:
        g = torch.cat((batch["grid"], torch.where(m[None,:,None], out.g, out.g0)), 1)
        e = torch.cat((batch["energy"], torch.where(m[None], out.e, out.e0)), 1)
        ids.append(pick(reader, x, g, e))
    ids = torch.stack(ids, 0)
    predictions = torch.stack((out.g, out.g0)).transpose(1, 2)
    valid, ordinary = strict(x, y, predictions).transpose(1, 2).unbind(0)
    challengers = torch.where(masks[:, None], valid, ordinary)
    original = batch["valid"]
    eligible = torch.cat((original[None].expand_as(challengers), challengers), dim=2)
    available = eligible.any(2)
    chosen = eligible.gather(2, ids[..., None]).squeeze(2)
    utility = chosen.float()+.5*available.float()+.125*challengers.float().mean(2)
    picked, baseline = chosen[0], chosen[-1]
    any_new, any_old = available[0], available[-1]
    have = original.any(1)
    events = [torch.ones_like(have), have, any_old, any_new, baseline, picked,
              picked & ~baseline, baseline & ~picked, any_new & ~any_old,
              any_old & ~any_new, (out.g != out.g0).any(-1), valid & ~ordinary,
              ordinary & ~valid, valid, ordinary, ~have & any_new]
    return valid, ordinary, utility.T, torch.stack([f.sum() for f in events])


@torch.no_grad()
def targets(batch, out, valid, ordinary):
    """Use one coherent proxy label per trajectory, after all outcomes exist."""
    candidates = torch.cat((batch["y"][:, None], batch["grid"].long()), 1)
    allowed = torch.cat((torch.ones_like(valid[:, :1]), batch["valid"]), 1)
    d = (out.g0[:, :, None] != candidates[:, None]).sum(-1)
    nearest = d.masked_fill(~allowed[:, None], d.size(2)+candidates.size(-1)).argmin(2)
    label = candidates[torch.arange(len(candidates), device=d.device)[:, None], nearest]
    label = torch.where(ordinary[...,None], out.g0.long(), label)
    # Do not train against an alternative already verified as a strict success.
    return torch.where(valid[...,None], out.g.long(), label)


METRICS = ("loss", "endpoint", "ramp", "policy", "entropy", "positive_credit",
           "negative_credit", "postcast_rms", "grad_norm")


def objective(batch, out, hit, ordinary, utility):
    target = targets(batch, out, hit, ordinary)
    def costs(p):
        return -p.gather(-1, target[..., None]).squeeze(-1).sum(-1)
    cost = costs(out.logp)
    soft = 4.*(math.log(cost.size(1))-torch.logsumexp(-cost/4., 1))
    endpoint = (.5*cost.mean(1)+.5*soft).mean()/target.size(-1)
    ramp = sum((t+1)*costs(p).mean() for t, p in enumerate(out.early))/(6*target.size(-1))
    policy, adv = policy_loss(out.op.logits, out.op.action, utility)
    lp = out.op.logits.log_softmax(-1)
    entropy = -(lp.exp()*lp).sum(-1).mean()
    loss = endpoint + .35*ramp + .04*policy - .001*entropy
    metrics = torch.stack((loss, endpoint, ramp, policy, entropy,
        (adv > 0).float().mean(), (adv < 0).float().mean(), out.delta.mean())).detach()
    return loss, metrics


def _batch(bank, ids):
    return {k: v[ids] for k, v in bank.items()}


def _identity(seed, cache):
    return dict(code=sources(), bank=cache.name, ready=digest(cache / "ready.json"),
                source=signature(seed), reader=READERS[seed])


def _positive(g):
    v = float(g.float().norm()) if g is not None else 0.
    if not 0 < v < float("inf"):
        raise FloatingPointError(f"unusable derivative {v}")
    return v


def _summary(counts):
    return dict(zip(EVENTS, counts.cpu().tolist(), strict=True))


@torch.no_grad()
def _parity(base, net, batch, draw, trained):
    """Recreate both possible worlds with independent no-gradient executions."""
    base.eval()
    net.eval()
    args = base, net, batch["x"], batch["p"], draw, "paired"
    replay = generate(*args, sample=True)
    ordinary = generate(*args, mode="off")
    for label, x, y in (("generator", replay.start, trained.start),
                        ("grid", replay.g, trained.g), ("energy", replay.e, trained.e),
                        ("ordinary grid", ordinary.g, trained.g0),
                        ("ordinary energy", ordinary.e, trained.e0)):
        if not torch.equal(x, y):
            raise RuntimeError(f"{label} replay failed: {int((x != y).sum())} entries")
    ref = generate(*args)
    effects = {}
    for mode in ("left", "right", "none", "reverse", "displace"):
        alt = generate(*args, mode=mode)
        changed = (ref.start != alt.start).float().mean()
        if (mode == "reverse") != (float(changed) == 0.):
            raise RuntimeError(f"{mode} start sensitivity failed")
        effects[mode] = dict(start_changed=float(changed), rms=float(alt.delta.mean()),
                             changed_tokens=int((ref.g != alt.g).sum()))
    if not torch.allclose(trained.delta, torch.full_like(trained.delta, RADIUS), atol=.003, rtol=0.):
        raise RuntimeError("initialization budget changed after casting")
    base.train()
    net.train()
    return effects


def audit(data, run, seed, cache):
    verify()
    identity = _identity(seed, cache)
    bank = load_bank(data, cache, seed, partial=True)["train"]
    base, reader, net = models(data, seed)
    check = source_bank(base, bank["x"][:16], key(seed, "train", RANGES["train"][0]))
    if not all(torch.equal(v, bank[n][:16]) for n, v in check.items()):
        raise RuntimeError("cached records differ from direct replay")
    ids = (~bank["valid"].any(1)).nonzero().flatten()[:BATCH]
    if len(ids) != BATCH:
        raise RuntimeError("insufficient failure cases for preflight")
    batch = _batch(bank, ids)
    draw = 182712
    print("verified source replay, auditing endpoint", ids.tolist())
    base.train()
    net.train()
    result = generate(base, net, batch["x"], batch["p"], draw, "paired",
                      paired=True, sample=True)
    result.start.retain_grad()
    endpoint = -result.logp.gather(-1, batch["y"][:, None, :, None].expand(
        -1, SOURCES, -1, 1)).mean()
    endpoint.backward()
    grad = {name: _positive(x.grad) for name, x in (
        ("initial_state", result.start), ("fields", net.fields.weight),
        ("sources", net.observe[0].weight), ("attention", net.blocks[0].qkv[1].weight),
        ("write", net.write.weight))}
    if any(p.grad is not None for p in list(base.parameters())+list(reader.parameters())):
        raise RuntimeError("unfrozen solver or reader")
    print("endpoint gradients", grad)
    parity = _parity(base, net, batch, draw, result)
    print("paired replay", parity)
    del endpoint, result
    torch.cuda.reset_peak_memory_stats()
    times, metrics = [], []
    for i, arm in enumerate((*ARMS, *ARMS)):
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        tick = time.monotonic()
        result = generate(base, net, batch["x"], batch["p"], draw+i, arm,
                          paired=True, sample=True)
        hit, original, utility, events = grade(reader, batch, result)
        loss, stats = objective(batch, result, hit, original, utility)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        _positive(net.route.weight.grad)
        if not torch.isfinite(stats).all():
            raise FloatingPointError("invalid training statistics")
        torch.cuda.synchronize()
        times.append(time.monotonic()-tick)
        metrics.append(dict(arm=arm, grad=float(norm), loss=float(loss.detach()),
                            events=_summary(events), seconds=times[-1]))
        print("checked", metrics[-1])
        del result, loss
    seconds = sum(times[-3:])/3
    report = dict(identity=identity, status="pass", grad=grad, parity=parity, checks=metrics,
                  parameters=sum(p.numel() for p in net.parameters()), seconds=seconds,
                  estimated_hours=seconds*STEPS/3600, peak_bytes=torch.cuda.max_memory_allocated())
    save_json(run / "audit.json", report)
    print("accepted", seconds, report["estimated_hours"], report["peak_bytes"])


@torch.no_grad()
def dev_read(base, net, reader, dev, ema, arm):
    original = {k: p.detach().clone() for k, p in net.named_parameters()}
    net.load_state_dict(ema, strict=True)
    net.eval()
    base.eval()
    counts = []
    for i in range(0, len(dev["x"]), 16):
        b = _batch(dev, slice(i, i+16))
        out = generate(base, net, b["x"], b["p"], 19800000+i, arm, paired=True)
        counts.append(grade(reader, b, out, all_plans=False)[-1])
    net.load_state_dict(original, strict=True)
    net.train()
    base.train()
    return _summary(torch.stack(counts).sum(0))


def train(data, run, seed, cache, audit_path, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    verify()
    identity = _identity(seed, cache)
    audit_file = audit_path / "audit.json"
    accepted = json.loads(audit_file.read_text())
    if accepted["status"] != "pass" or accepted["identity"] != identity:
        raise ValueError("the training package does not match the preflight")
    if json.loads((cache / "done.json").read_text())["files"][0] != json.loads(
            (cache / "ready.json").read_text())["files"][0]:
        raise ValueError("preflight and full cache differ")
    bank = load_bank(data, cache, seed)
    base, reader, net = models(data, seed)
    base.train()
    net.train()
    params = list(net.parameters())
    ema = {k: p.detach().clone() for k, p in net.named_parameters()}
    if set(ema) != set(net.state_dict()):
        raise RuntimeError("EMA must include every model state entry")
    opt = torch.optim.AdamW(params, lr=PEAK, betas=(.9, .95), weight_decay=.01, fused=True)
    config = dict(identity=identity, solver_seed=seed, arm=arm, audit=audit_path.name,
                  audit_sha=digest(audit_file), cache_sha=digest(cache / "done.json"),
                  parameters=sum(p.numel() for p in params), steps=STEPS, batch=BATCH, ema=EMA,
                  peak_lr=PEAK, warmup=WARM, actions=ACTIONS, sources=SOURCES, radius=RADIUS)
    save_json(run / "config.json", config)
    data_train = bank["train"]
    torch.cuda.reset_peak_memory_stats()
    schedule = hashlib.sha256()
    metrics, counters, checks = [], [], {}
    actions = torch.zeros(ACTIONS, device="cuda", dtype=torch.long)
    begin = time.monotonic()
    print("begin", arm, seed, len(data_train["x"]), config["parameters"])
    for t, ids in plan(data_train["valid"], seed):
        draw = 52100000 + 100000*seed + 10*t
        schedule.update(ids.numpy().tobytes()+draw.to_bytes(8, "little"))
        batch = _batch(data_train, ids.cuda())
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(t)
        out = generate(base, net, batch["x"], batch["p"], draw, arm,
                       paired=True, sample=True)
        hit, ordinary, utility, counts = grade(reader, batch, out)
        loss, stats = objective(batch, out, hit, ordinary, utility)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), params, 1.-EMA)
            metrics.append(torch.cat((stats, norm[None])))
            counters.append(counts)
            actions += torch.nn.functional.one_hot(out.op.action, ACTIONS).sum((0, 1))
        del loss, out
        if t in (1, 10, 250) or t % 100 == 0:
            row = dict(step=t, updates=len(metrics), draws=BATCH*t,
                       candidate_descents=BATCH*SOURCES*DEPTH*t, untreated_descents=BATCH*SOURCES*DEPTH*t,
                       graded_replays=BATCH*SOURCES*DEPTH*t, actions=actions.tolist(),
                       events=_summary(torch.stack(counters).sum(0)),
                       **dict(zip(METRICS, torch.stack(metrics).mean(0).tolist(), strict=True)))
            if t in CHECKS:
                row["dev"] = dev_read(base, net, reader, bank["dev"], ema, arm)
                checks[t] = row["dev"]
            row.update(seconds=round(time.monotonic()-begin, 3), peak_bytes=torch.cuda.max_memory_allocated())
            text = json.dumps(row, allow_nan=False)
            with (run / "train.jsonl").open("a") as f:
                print(text, file=f)
            print(text)
            metrics.clear()
            counters.clear()
            actions.zero_()
        if t == 250 or t % 1000 == 0:
            payload = dict(step=t, seed=seed, arm=arm, config=config, ema=ema,
                           schedule_sha=schedule.hexdigest())
            path = run / f"ema_{t}.pt"
            torch.save(payload, run / "saving.tmp")
            (run / "saving.tmp").replace(path)
    done = dict(arm=arm, seed=seed, steps=STEPS, ema_sha=digest(path),
                schedule_sha=schedule.hexdigest(), config=config, development=checks,
                seconds=round(time.monotonic()-begin, 3))
    save_json(run / "done.json", done)
    print("complete", done["ema_sha"])
