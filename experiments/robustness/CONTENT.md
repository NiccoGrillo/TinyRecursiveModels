# What does the second digit contribute?

Secondary diagnostic, fixed after seeing the public 32,768-board controls and before reading outcomes on the 16,384 generated boards. This extends the [six primary comparisons](PLAN.md) without changing their decisions or testing threshold. No new training. The same puzzles and random views are reused, so this is not an independent replication.

For each of three matched views, retain the original TRM-MLP checkpoint, input, parent state at round 9, uncertain blank, first child, two child clocks and confidence selector of the two-view policy. Across both views replace each second child with one of two controls.

1. Insert the third-ranked digit at that blank, with the original top two excluded. This preserves a distinct perturbation and challenges the value of the second rank.
2. Continue for two ordinary rounds without inserting any symbol. This keeps the clock and depth and asks whether the second intervention is useful at all.

Each deployment still takes 26 rounds, with a longest chain of 11. Run the alternatives independently and synchronize around each whole policy. Save grids before reading answers. Check both shared parents and first children against the original. Require identical unchanged children to the archived ordinary step 11. Exclude no cases. Analyze all three matched draws within each puzzle using the existing batch bootstrap. Show nominal 95% descriptive intervals. Keep the two cohorts and both controls separate. These follow-ups are exploratory.

Also allow a hypothetical perfect chooser to inspect the target and pick any exact grid among the six candidates in each matched control. Compare actual two-view top-two performance with those upper bounds. An advantage over such a chooser cannot come from ranking alone. As negative checks, remove both first children instead and relax the unchanged control to expose ordinary steps 9, 10 and 11. These upper bounds do not define deployable inference policies and have no independent inference timing. Even a strong result only shows that ranked digit content helps the fixed solver produce a complete answer. No solver receives another branch's reasoning state.

Use the same pinned inputs, job limits and cluster rules. Two one-GH200 jobs, each capped at two hours. Recheck all user jobs before each submission.
