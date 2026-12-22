"""Paired training clocks for the original Maze-Hard EBR, without changing its source.

The first 32 slots carry role A, the second 32 role B. Pairing is by row,
never by a predicted answer. A candidate gets private initial state and
step noise. Its partner shares its input, reset status, step size and length.

Full-shape random draws align streams by update and row under the locked
training schedule. Different arms can still finish at different times,
admit different puzzles and expose a different number of training examples.
"""
from types import MethodType

import torch


PAIRS = 32
ROWS = 2*PAIRS


def _twice(values):
    if not torch.is_tensor(values) or values.ndim == 0 or len(values) != ROWS:
        raise ValueError("expected 64 training rows")
    first = values[:PAIRS]
    return torch.cat((first, first), 0)


def pair_batch(batch):
    """Offer two copies of each incoming first-half record, leaving the loader intact."""
    if not {"inputs", "labels"} <= batch.keys():
        raise ValueError("paired inputs and labels required")
    return {key:_twice(values) for key,values in batch.items()}


@torch.no_grad()
def check(carry):
    """Call after each segment, once even the first current_data is initialized."""
    if (carry.halted.shape != (ROWS,) or carry.halted.dtype != torch.bool
            or carry.steps.shape != (ROWS,) or len(carry.inner_carry.z) != ROWS
            or not {"inputs","labels"} <= carry.current_data.keys()):
        raise ValueError("invalid paired carry")
    checks = []
    for value in (carry.halted, carry.steps, *carry.current_data.values()):
        if not torch.is_tensor(value) or value.ndim == 0 or len(value) != ROWS:
            raise ValueError("invalid paired carry rows")
        checks.append((value[:PAIRS] == value[PAIRS:]).all())
    # One device synchronization. The two z tensors are intentionally private.
    if not torch.stack(checks).all():
        raise ValueError("paired carry mismatch in halts, steps or current records")
    return True


@torch.no_grad()
def _reset_carry(self, reset, carry):
    """Sample all 64 fresh states even when the number of admitted rows varies."""
    if not self.training:
        return type(self).reset_carry(self, reset, carry)
    z = carry.z
    if len(z) != ROWS or reset.shape != (ROWS,) or reset.dtype != torch.bool:
        raise ValueError("expected a full reset mask and 64 latent rows")
    fresh = self.fresh_states(tuple(z.shape), z)
    return type(carry)(z=torch.where(reset[:, None, None], fresh, z))


def _segment_plan(self, carry, batch, metrics):
    # The native plan still consumes 64 independent draws for both fields.
    plan = type(self)._segment_plan(self, carry, batch, metrics)
    if not self.training:
        return plan
    plan.step_size = _twice(plan.step_size)
    plan.row_cycles = _twice(plan.row_cycles)
    # Native telemetry was computed before duplication. Only reset rows
    # have a nonzero length; the training reducer divides row sums by 64.
    resets = carry.halted.to(device=plan.row_cycles.device, dtype=torch.float32).sum()
    metrics["reset_cycles_frac"] = resets
    metrics["reset_cycles_mean"] = plan.row_cycles.float().sum()/resets.clamp_min(1.)*ROWS
    return plan


@torch.no_grad()
def _halted(self, steps, convergence):
    """Each pair follows one randomly sampled native halt, redrawn every segment."""
    native = type(self)._halted(self, steps, convergence)
    if not self.training:
        return native
    if native.shape != (ROWS,) or native.dtype != torch.bool:
        raise ValueError("expected one native halt per paired training row")
    # Draw independently of the outputs even at the hard segment cap.
    use_a = torch.rand((PAIRS,), device=native.device) < .5
    stop = torch.where(use_a, native[:PAIRS], native[PAIRS:])
    return torch.cat((stop, stop), 0)


def install(reasoner):
    """Patch one EnergyReasoner instance. No parameters or persistent buffers."""
    inner = reasoner.inner
    cfg = reasoner.config
    # At randomize_min_cycles >= reset_cycles_high all rows execute the same
    # number of noise draws, regardless of which pairs just reset.
    if (cfg.reset_cycles_high > cfg.randomize_min_cycles
            or cfg.explore_k != 1 or cfg.noisy_solution_init
            or cfg.training_noise_scale != .4):
        raise ValueError("unexpected paired descent schedule")
    hooks = ((reasoner, "_segment_plan", _segment_plan),
             (reasoner, "_halted", _halted), (inner, "reset_carry", _reset_carry))
    if any(name in obj.__dict__ or not callable(getattr(type(obj), name, None))
           for obj, name, _ in hooks):
        raise ValueError("unexpected or already installed pairing hooks")
    for obj, name, hook in hooks:
        setattr(obj, name, MethodType(hook, obj))
    return reasoner
