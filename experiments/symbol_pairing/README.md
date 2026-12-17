# Which digits should the next two copies try together?

This experiment uses the full released step 16275 TRM on Sudoku-Extreme. A small reader sees three ordinary predictions and the responses to two earlier guesses. It tries to make the next intervention more useful by pairing the same four digits in different ways. The solver gets every clue from the start. Only the reader is trained here.

The [notebook](../../docs/parallel_hypotheses/notebook.pdf) gives a worked example. The [design](DESIGN.md), [training plan](LEARNING.md), [calibration extension](SHARED.md) and [conditional control](PATHS.md) record the decision rules. See the [reproduction guide](REPRODUCE.md), [verified results](evidence/report.json) and [exploratory diagnostics](evidence/diagnostics.json).

## What one observation means

The training split gives 18,267 histories from 7,279 originals, the calibration split 620 decisions, and 49,152 fresh certified originals give 7,356 decisions after the common history. The primary analysis uses all 7,301 of those with no earlier recorded exact grid. This offline restriction never reaches a policy. Every pair of the four most ambiguous blanks has two alternatives. Try the two leaders in one copy and the two runners in another, or cross the two lists. Each alternative costs four TRM row-steps, two serially. Save the complete answer with the highest confidence, continue the unchanged parent and assess exactness at 4, 12 and 20 further steps including the intervention.

The endpoint averages all three horizons and all six forced site pairs. This measures a change in whole-grid exactness on funded decisions. It does not measure full-population accuracy or a live shared scheduler. We condition on three matched fits (seeds 17, 47, 83), average within original and resample 768 pools of 64 originals with replacement 10,000 times. All 43,806 pairs count, including 24,934 where at least one correct digit is absent. Only 8,241 pairs have different returns. The 896 reserved boards remain sealed.

## Findings on 17 December 2026

Fixed-pair return is the percentage of whole answers correct, averaged as above. Sign accuracy uses the 18,872 pairs for which both true digits are in the lists. Gains are percentage points with paired 95% intervals.

| Reader | Exact | Correct sign | Gain over a coin |
| --- | ---: | ---: | ---: |
| Fair coin | 26.922% | 50.00% | — |
| Mean of the two trials' margin products | 27.196% | 56.28% | +0.273 [0.114, 0.433] |
| Unrestricted parent | 27.055% | 54.29% | +0.132 [−0.012, 0.279] |
| Unrestricted joint | 27.228% | 56.70% | +0.305 [0.160, 0.450] |
| Shared parent | 27.130% | 57.96% | +0.207 [0.052, 0.361] |
| Shared parent with non-query digits permuted locally | 27.283% | 57.86% | +0.361 [0.202, 0.512] |
| Shared separate trial scores | 27.283% | 59.26% | +0.360 [0.205, 0.517] |
| Shared joint | 27.226% | 58.81% | +0.304 [0.154, 0.453] |

**Original decision.** The joint reader beat parent by +0.173 [0.028, 0.319] with +0.153, +0.125 and +0.242 across seeds. Puzzle wins and losses were 888/824, 780/704 and 916/813. Its edge over untrained products was +0.032 [−0.108, 0.171] and over separate scores +0.020 [−0.076, 0.116]. No support for the required joint advantage. On puzzle `9a3a2e2f8be43764`, third and fourth sites, every joint seed missed at all horizons while the parent, separate and simple product policies all solved immediately.

**Calibration extension.** After all 24 original fits selected epoch two or three of 24, we fixed a second family before scoring either on fresh data. Four frozen position matrices are derived from matching-symbol rates on the 7,279 distinct training solutions. This extra use of labels recovers all 810 forbidden pairs exactly in a [training-only audit](evidence/relations.json). No coordinates or rule list enter the reader. Both studies use the same test cohort. The shared joint reader improved sign accuracy by 2.109 points [1.418, 2.797] but changed exact return by −0.002 [−0.159, 0.150] against the original joint and +0.073 [−0.060, 0.202] against the misaligned maps. The structural criterion failed, leaving the [conditional path diagnostic](PATHS.md) unrun. Across the 22,990 disjoint pairs, shared joint beat shared parent by +0.147 [−0.071, 0.357]. Gains over coin on all 7,356 histories were +0.303 and +0.302 for the two joint models.

**Review.** The registered interaction of trials with non-query symbol identity was positive at +0.166 [0.050, 0.283]. Two independent agent reviews reproduced the main explanation by regrouping the same terms. Preserving symbol identity changes the joint reader by +0.012 [−0.066, 0.091]. Scrambling identity actually improves the parent by +0.154 [0.057, 0.252]. Puzzle `52f87691d7f34730`, first and fourth sites, contributes positively even though only the locally permuted parent among the four models solved. The [archive tests](test_archives.py) replay both counterexamples.

**Exploratory breakdown.** The new maps made 398 additional correct pairings on balance, averaged across seeds. Of those net corrections, 357 were on pairs whose grouping had no effect on return. On 33,568 pairs where neither grouping gave an exact release, only four pairs ever differed in later returns. Each action can affect the confidence archive and retirement. It cannot change the continuing parent. The product average beat multiplying the averaged margins by 0.150 points [0.022, 0.278], an exploratory contrast among several comparisons.

**Capability lead.** Allowing the separate reader to choose the sites too scored 28.154% vs 26.398% from repeating the one-site action, +1.756 [1.031, 2.480]. The lead over the first-trial reader was only +0.053 [−0.243, 0.362]. At the joint reader's selected sites the untrained product rule gave 27.938% vs joint 27.935%. Close the joint reader. Keep two-site trials for a fresh fixed-work test with live scheduling. These diagnostic comparisons establish no leaderboard, transfer or end-to-end speed result.

## Cost and scope

The [four table jobs](evidence/fresh-cluster.json), [three original fits](evidence/fit-cluster.json), [three shared fits](evidence/shared-cluster.json), [original scoring](evidence/pred-cluster.json) and [shared scoring](evidence/tied-cluster.json) used 1,053, 888, 929, 29 and 38 GH200-seconds. Total 2,937 seconds or 0.816 GPU-hours beyond the previously generated training bank. Peak four running, five outstanding, longest actual 319 seconds, maximum requested wall time 45 minutes. All twelve exited successfully. Peak allocated tensor memory 2.05 GiB. Generating all actions at width 64 used 2,166,912 TRM row-steps, including padding. Reading 7,356 cached histories in batches up to 192 including feature preparation and host copies took median 149.4 ms unrestricted and 149.0 ms shared. Trial execution and loading were excluded. All training and network evaluation stayed on Isambard.

The [cohort](cohort.json) excludes the [prior 73,728 originals](../released_digits/cohort.json), earlier known IDs and available digit-canonical forms. Geometric duplicates and undocumented overlap with public pretraining remain possible. Exclude these additional 49,152 from future confirmation. Store questions, solutions, private tables and model weights outside Git.
