from fractions import Fraction

import pytest
import torch

from .c5_exposure import check_trace, normalized_share


def test_coefficients_and_window_alignment():
    ids = torch.arange(16).reshape(2, 8)
    miss = torch.zeros_like(ids, dtype=torch.bool)
    other = miss.clone()
    miss[0, 0] = other[0, 0] = other[0, 1] = True
    assert normalized_share(miss, other, "full") == Fraction(17, 2*(17+5+6))
    assert normalized_share(miss, other, "standard") == Fraction(1, 16)
    trace = [dict(step=i, updates=1, rows=8, unique=8*i, max_reuse=1,
                  misses=2-i, both_miss=2-i) for i in (1, 2)]
    check_trace(trace, ids, miss, other)
    with pytest.raises(ValueError, match="trace mismatch"):
        check_trace(trace, ids, miss.flip(0), other.flip(0))
