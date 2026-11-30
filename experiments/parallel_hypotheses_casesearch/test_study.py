import unittest

from experiments.parallel_hypotheses_casesearch.study import (
    ARMS, Trace, candidates, close, join, solve, solved, sweep,
)


class SudokuCases(unittest.TestCase):
    answer = [((r*3 + r//3 + c) % 9)+1 for r in range(9) for c in range(9)]

    def test_singles_complete_and_cutoff(self):
        puzzle = self.answer.copy()
        puzzle[34] = 0
        for arm in ARMS:
            pred, trace = solve(puzzle, arm, 2)
            self.assertEqual(pred, self.answer)
            self.assertTrue(trace["root_solved"])
            pred, trace = solve(puzzle, arm, 0)
            self.assertIsNone(pred)
            self.assertTrue(trace["cutoff"])
            self.assertEqual(trace["sweeps"], 0)

    def test_contradiction_charged(self):
        puzzle = self.answer.copy()
        puzzle[0] = puzzle[1]
        for arm in ARMS:
            pred, trace = solve(puzzle, arm, 10)
            self.assertIsNone(pred)
            self.assertFalse(trace["cutoff"])
            self.assertEqual(trace["sweeps"], 1)

    def test_union_of_two_valid_solutions_is_closed(self):
        a = candidates(self.answer)
        b = candidates([digit % 9 + 1 for digit in self.answer])
        self.assertTrue(solved(a) and solved(b))
        merged = join([a,b])
        before = merged.copy()
        self.assertTrue(close(merged, Trace(4)))
        self.assertEqual(before, merged)
        self.assertTrue(all((m & x)==x and (m & y)==y for m,x,y in zip(merged,a,b)))

    def test_partial_propagation_keeps_solution(self):
        puzzle = [d if i % 3 else 0 for i,d in enumerate(self.answer)]
        state = candidates(puzzle)
        self.assertTrue(sweep(state, Trace(1)))
        self.assertTrue(all(mask & (1<<(d-1)) for d,mask in zip(self.answer,state)))
