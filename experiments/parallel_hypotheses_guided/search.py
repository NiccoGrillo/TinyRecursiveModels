"""Value-ordered Sudoku DFS using the registered case-search propagation engine.

Run focused parity and budget checks with
python -m experiments.parallel_hypotheses_guided.search
"""
from operator import index

import numpy as np

from experiments.parallel_hypotheses_casesearch import study as engine


PRIMARY_CAP = 16
CAPS = (8, PRIMARY_CAP, 32, 64)


def _scores(values):
    scores = np.asarray(values, dtype=np.float64)
    if scores.shape != (81, 9):
        raise ValueError("Expected 81 rows of nine scores for Sudoku digits 1 through 9")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Expected finite log scores or negative infinity")
    return scores


def _guided_dfs(state, order, trace):
    if not engine.close(state, trace):
        return None
    if engine.solved(state):
        return state
    if all(mask in engine.DIGITS for mask in state):
        return None
    cell = engine.pivot(state)
    for digit_bit in order[cell]:
        if state[cell] & digit_bit:
            child = state.copy()
            child[cell] = digit_bit
            result = _guided_dfs(child, order, trace)
            if result is not None:
                return result
    return None


def solve(board, log_scores, cap):
    """Return (first legal completion or None, sweeps charged across the entire DFS).

    Givens are integers 1..9; 0 denotes blank. Scores order values only. They
    never affect the MRV variable, legal domain, deductions or stopping rule.
    Equal scores retain ascending digit order. Negative infinity is a ranking
    value and never removes a legal candidate. None selects ordinary serial DFS.
    """
    cap = index(cap)
    if cap < 0:
        raise ValueError("Sweep budget must be nonnegative")
    grid = np.asarray(board)
    if grid.shape not in ((81,), (9, 9)) or grid.dtype.kind not in "iu":
        raise ValueError("Expected 81 integer Sudoku givens")
    grid = grid.reshape(-1)
    if np.any(grid < 0) or np.any(grid > 9):
        raise ValueError("Given digits must be between zero and nine")
    order = None
    if log_scores is not None:
        ranked = np.argsort(-_scores(log_scores), axis=1, kind="stable")
        order = [[engine.DIGITS[d] for d in row] for row in ranked]
    trace = engine.Trace(cap)
    try:
        if order is None:
            found = engine.dfs(engine.candidates(grid), trace)
        else:
            found = _guided_dfs(engine.candidates(grid), order, trace)
    except engine.Exhausted:
        found = None
    if found is None:
        return None, trace.sweeps
    answer = [mask.bit_length() for mask in found]
    assert engine.solved(found) and all(not q or q == a for q,a in zip(grid,answer))
    return answer, trace.sweeps


def portfolio(board, log_a, log_b, cap):
    """Sequential fixed half-budget portfolio; charge every attempted sweep."""
    cap = index(cap)
    if cap < 0 or cap % 2:
        raise ValueError("An even nonnegative cap is required for equal shares")
    answer, spent = solve(board, log_a, cap // 2)
    if answer is not None:
        return answer, spent
    second, extra = solve(board, log_b, cap // 2)
    return second, spent + extra


def compare(board, log_a, log_b, log_serial, cap=PRIMARY_CAP):
    """Evaluate independently billed arms at this cap, without inspecting a target.

    Fused search sums fixed A/B log probabilities, ranking digits by their
    product. The serial rival uses supplied scores from the separately
    work-matched native trajectory; the caller accounts for neural computation.
    """
    a, b, serial = (_scores(v) for v in (log_a, log_b, log_serial))
    return dict(a=solve(board, a, cap), b=solve(board, b, cap),
                fused=solve(board, a+b, cap), portfolio=portfolio(board,a,b,cap),
                unguided=solve(board,None,cap), serial=solve(board,serial,cap))


if __name__ == "__main__":
    import unittest

    class SearchTests(unittest.TestCase):
        def setUp(self):
            self.answer = [((r*3+r//3+c)%9)+1 for r in range(9) for c in range(9)]
            self.puzzle = [d if d not in (1,2) else 0 for d in self.answer]
            self.a = np.full((81,9), -np.inf)
            self.a[np.arange(81),np.array(self.answer)-1] = 0
            self.other = [{1:2,2:1}.get(d,d) for d in self.answer]
            self.b = np.full((81,9), -np.inf)
            self.b[np.arange(81),np.array(self.other)-1] = 0

        def test_unguided_and_uniform_parity_with_historical_serial(self):
            uniform = np.zeros((81,9))
            for cap in range(17):
                answer, status = engine.solve(self.puzzle,"serial",cap)
                expected = (answer,status["sweeps"])
                self.assertEqual(solve(self.puzzle,None,cap),expected)
                self.assertEqual(solve(self.puzzle,uniform,cap),expected)

        def test_prediction_orders_first_legal_completion(self):
            self.assertEqual(solve(self.puzzle,self.a,32)[0],self.answer)
            self.assertEqual(solve(self.puzzle,self.b,32)[0],self.other)
            # Excluding all scores must never prune the logical domain.
            all_last = np.full((81,9), -np.inf)
            self.assertEqual(solve(self.puzzle,all_last,32),solve(self.puzzle,None,32))

        def test_fixed_half_portfolio_and_fusion(self):
            for cap in CAPS:
                actual = compare(self.puzzle,self.a,self.b,self.a,cap)
                first, sa = solve(self.puzzle,self.a,cap//2)
                second, sb = solve(self.puzzle,self.b,cap//2)
                expected = (first,sa) if first is not None else (second,sa+sb)
                self.assertEqual(actual["portfolio"],expected)
                self.assertEqual(actual["fused"], solve(self.puzzle,self.a+self.b,cap))
                self.assertEqual(actual["a"],actual["serial"])
                self.assertTrue(all(used <= cap for _,used in actual.values()))

        def test_contradiction_and_cutoff_charge(self):
            bad = self.answer.copy()
            bad[0] = bad[1]
            self.assertEqual(solve(bad,self.a,8),(None,1))
            self.assertEqual(portfolio(bad,self.a,self.b,8),(None,2))
            self.assertEqual(solve(self.answer,self.a,0),(None,0))
            with self.assertRaises(ValueError):
                solve(self.answer,np.full((81,9),np.nan),8)
            with self.assertRaises(ValueError):
                portfolio(self.puzzle,self.a,self.b,15)

    unittest.main()
