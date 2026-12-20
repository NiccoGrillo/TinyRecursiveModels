"""Generate one native FPRM bank and rank its intact, inverse-transformed grids."""
import time

import torch

if __package__:
    from ..reader_challenge.challengers import early
else:
    from challengers import early

BATCH, LANES, SIZE, VOCAB = 16, 8, 900, 6
CLOCKS = (100, 400)
CONTROLS = ("mean", "logmean", "weakest", "q", "residual", "mode", "medoid", "consensus")
ARMS = ("no_energy", "neither", "counts")
SEEDS = (17, 53, 79, 107)
METHODS = ("identity", *CONTROLS, *ARMS)
ROOT, DEV_ROOT = 21310000, 21210000


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def permutations(device):
    """Gather maps from source to view and view to source, in canonical D4 order."""
    grid = torch.arange(SIZE, device=device).reshape(30, 30)
    fwd = torch.stack([torch.rot90(z, k, (0, 1)).reshape(-1)
                       for z in (grid, grid.flip(1)) for k in range(4)])
    return fwd, fwd.argsort(dim=1)


def align(logits, inverse):
    """Preserve logits and every token under the inverse spatial map."""
    y = logits.reshape(-1, LANES, SIZE, VOCAB)
    return y.gather(2, inverse[None, :, :, None].expand_as(y))


def stablemax(logits):
    # The release's losses.log_stablemax uses float64 for the training likelihood.
    z = logits.double()
    s = torch.where(z < 0, (1-z+1e-30).reciprocal(), 1+z)
    return s/s.sum(-1, keepdim=True)


def statistics(inputs, logits, q, residual):
    """Common complete proposals and one scalar per proposal and ranking rule."""
    b = len(inputs)
    require(inputs.shape == (b, SIZE) and logits.shape == (b, LANES, SIZE, VOCAB)
            and q.shape == residual.shape == (b, LANES), "misaligned native bank")
    predicted = logits.argmax(-1)
    prob = stablemax(logits)
    confidence = prob.gather(3, predicted[..., None]).squeeze(3)
    blank = inputs[:, None] == 2
    n = blank.sum(-1)
    def mean(value):
        return value.masked_fill(~blank, 0).sum(-1)/n
    consensus = prob.mean(1).gather(2, predicted.transpose(1, 2)).transpose(1, 2)
    distance = (predicted[:, :, None] != predicted[:, None, :]).sum(-1)
    ranks = {
        "mean": mean(confidence),
        "logmean": mean(confidence.log()),
        "weakest": confidence.masked_fill(~blank, 1).amin(-1),
        "q": q.double(),
        "residual": -residual.double(),
        "mode": (distance == 0).sum(-1),
        "medoid": -distance.sum(-1),
        "consensus": mean(consensus.log()),
    }
    return predicted.byte(), torch.stack([ranks[k].double() for k in CONTROLS], 1)


def control_choices(ranks):
    """Lexicographic (primary, mean, earlier view). Never break ties by ground truth."""
    require(ranks.shape[1:] == (len(CONTROLS), LANES), "wrong control dimensions")
    tie = ranks[:, :1].expand_as(ranks)
    return tie.masked_fill(ranks < ranks.amax(-1, keepdim=True), -torch.inf).argmax(-1)


def read(nets, inputs, grids, placeholder=None):
    """Use the first clock of each unmodified EBR-trained reader on the same grids."""
    if placeholder is None:
        placeholder = torch.zeros(grids.shape[:2], dtype=torch.float32, device=inputs.device)
    choices, scores = [], []
    with torch.autocast(device_type=inputs.device.type, dtype=torch.bfloat16):
        for arm in ARMS:
            records = [early(arm, nets[arm, s], inputs, grids, placeholder) for s in SEEDS]
            scores.append(torch.stack([v for v, _ in records], 1))
            choices.append(torch.stack([c for _, c in records], 1))
    return torch.stack(scores, 1).float(), torch.stack(choices, 1)


def snapshot(net_output, state, inputs, inverse, nets):
    aligned = align(net_output["logits"], inverse)
    q = net_output["q_halt_logits"].reshape(-1, LANES)
    residual = state["residues"].reshape(-1, LANES)
    grid, rules = statistics(inputs, aligned, q, residual)
    picks = control_choices(rules)
    identity = torch.zeros_like(picks[:, :1])
    fixed = torch.cat((identity, picks), 1)[..., None].expand(-1, -1, len(SEEDS))
    scores, choice = read(nets, inputs, grid)
    return dict(grids=grid, controls=rules, readers=scores,
                choice=torch.cat((fixed, choice), 1).byte(),
                damping=state["stepsize"].reshape(-1, LANES).float(),
                finite=torch.isfinite(aligned).flatten(1).all(1))


@torch.inference_mode()
def generate(net, nets, inputs, maps, seed, clocks=CLOCKS, timing=None):
    """Native whole-batch stopping. Only the current read is passed to the selector."""
    b = len(inputs)
    fwd, inverse = maps
    require(inputs.shape == (b, SIZE) and not net.training, "invalid evaluation batch")
    batch = {"inputs": inputs[:, fwd].reshape(b*LANES, SIZE),
             "puzzle_identifiers": torch.zeros(b*LANES, dtype=torch.long, device=inputs.device)}
    torch.manual_seed(seed)
    records, stops, halted = [], [], []
    device = inputs.device
    with torch.device(device), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        carry = net.initial_carry(batch)
        for t in range(1, clocks[-1]+1):
            carry, out = net(carry, batch)
            # The next call would reset halted rows. Never call it after native stopping.
            stop = bool(carry.halted.any())
            if t not in clocks and not stop:
                continue
            state = carry.inner_carry.z_L_state
            require(bool((carry.halted == stop).all()) and bool((carry.steps == t).all()),
                    "native halt or iteration count changed")
            require(state["y"].dtype == state["stepsize"].dtype == torch.bfloat16,
                    "native precision drift")
            expected = (state["residues"].amax() < .1) | (state["stepsize"].amax() < .001)
            require(bool(expected) == stop, "unexpected stop condition")
            if timing is not None:
                torch.cuda.synchronize()
                tick = time.perf_counter()
            with torch.autocast(device_type=device.type, enabled=False):
                row = snapshot(out, state, inputs, inverse, nets)
            if timing is not None:
                torch.cuda.synchronize()
                timing.append(time.perf_counter()-tick)
            copies = len(clocks)-len(records) if stop else 1
            records.extend([row]*copies)
            stops.extend([t]*copies)
            halted.extend([stop]*copies)
            if stop:
                break
    require(len(records) == len(clocks), "missing read")
    bank = {k: torch.stack([row[k] for row in records], 1) for k in records[0]}
    finite = bank.pop("finite").all()
    for k in ("controls", "readers", "damping"):
        finite = finite & torch.isfinite(bank[k]).all()
    require(bool(finite), "nonfinite FPRM or selector output")
    bank["steps"] = torch.tensor(stops, dtype=torch.int16, device=device).expand(b, -1)
    bank["halted"] = torch.tensor(halted, dtype=torch.bool, device=device).expand(b, -1)
    return bank
