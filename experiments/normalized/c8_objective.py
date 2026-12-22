"""C8 endpoint loss adjustment for the native EBR row-summed objective.

Rows 0..31 are role A. Rows 32..63 are role B on the same layouts, in
the same order. The caller must enforce this pairing on the actual carry.
Input is mean stablemax cross entropy per board, without any halting mask.
Only the endpoint CE changes. The native convergence and interior terms
remain untouched and the trainer still divides the total by 64.
"""
import math
from numbers import Integral

import torch


ROWS = 64
TEMPERATURE = 4. / 900
RAMP_START, RAMP_END = 1000, 5000
MAX_WEIGHT = .5


def _bits(p):
    """Mean binary entropy. xlogy gives zero at saturated probabilities."""
    return -(torch.xlogy(p, p) + torch.xlogy(1-p, 1-p)).mean() / math.log(2.)


def adjustment(board_ce, correct, step, paired):
    """Return a scalar to ADD to native loss and detached EBR metric sums.

    For board losses a,b let m=(a+b)/2 and u=(a-b)/(2T). The normalized
    soft minimum is m - T log cosh(u). Interpolating from m with weight w
    therefore adds -2 w T log cosh(u) to the native two-row sum a+b.
    The two endpoint derivatives sum to 2, each in [1-w,1+w].

    c8_grad_* are mean shares of endpoint CE coefficients, not parameter
    gradient norms. Entropies are in bits. Correctness refers to each
    paired segment endpoint, whether halted or not. Both-miss means
    neither is exact and says nothing about whether the wrong grids match.
    The suffix '_loss' instructs upstream to divide each metric by 64.
    """
    if (board_ce.shape != (ROWS,) or not board_ce.is_floating_point()
            or correct.shape != (ROWS,) or correct.dtype != torch.bool
            or correct.device != board_ce.device):
        raise ValueError("expected 32+32 aligned board losses and boolean correctness flags")
    if (not isinstance(step, Integral) or isinstance(step, bool) or step < 0
            or not isinstance(paired, bool)):
        raise ValueError("expected nonnegative update index and boolean paired flag")
    ramp = max(0., min(1., (step-RAMP_START)/(RAMP_END-RAMP_START)))
    weight = MAX_WEIGHT*ramp if paired else 0.
    ce = board_ce if board_ce.dtype == torch.float64 else board_ce.float()
    a, b = ce.chunk(2)
    u = (a-b) / (2*TEMPERATURE)
    log_cosh = torch.logaddexp(u, -u) - math.log(2.)
    delta = (-2*weight*TEMPERATURE) * log_cosh.sum()

    with torch.no_grad():
        # Keep the hypothetical unblended assignment diagnostic on the
        # uniform arm as well. The actual coefficients there are always 1/2.
        soft_a = torch.sigmoid(-2*u)
        share_a = (1-weight)*.5 + weight*soft_a
        ca, cb = correct.chunk(2)
        means = {
            "weight": ce.new_tensor(weight),
            "grad_a": share_a.mean(),
            "grad_b": (1-share_a).mean(),
            "entropy": _bits(share_a),
            "soft_entropy": _bits(soft_a),
            "correct_a": ca.float().mean(),
            "correct_b": cb.float().mean(),
            "unique_a": (ca & ~cb).float().mean(),
            "unique_b": (~ca & cb).float().mean(),
            "both_miss": (~ca & ~cb).float().mean(),
            "both_hit": (ca & cb).float().mean(),
        }
        metrics = {"c8_"+key+"_loss": value * ROWS for key,value in means.items()}
        metrics["c8_delta_loss"] = delta.detach()
    return delta, metrics
