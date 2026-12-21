"""Plain-language entries and prospective studies for the standalone notebook."""


def glossary():
    """Return fresh records in reading order, with paths relative to the repository."""
    rows = []

    def add(key, name, summary, body, source):
        rows.append(dict(id=key, name=name, category=category, summary=summary, body=body,
                         source="experiments/" + source))

    metrics = "prefix_memory/metrics.py"
    maze = "maze_transfer/GENERATOR.md"
    paper = "submission/paper.tex"
    ranking = "history_control/PLAN.md"
    comparison = "native_comparison/OUTCOMES.md"
    transfer = "family_transfer/PLAN.md"
    controls = "family_transfer/controls.py"
    live = "live_budget/PLAN.md"
    value = "marginal_value/VALUE.md"
    mixture = "source_diversity/PLAN.md"
    repair = "answer_revision/LOCK.md"
    schedule = "revision_budget/PLAN.md"
    initial = "paired_generation/LOCK.md"
    hints = "recovery_generator/LOCK.md"
    sudoku = "branch_controls/PLAN.md"
    ablations = "reader_challenge/PLAN.md"
    frontier = "allocation_frontier/PLAN.md"
    board = "grid_reader/PLAN.md"

    category = "Puzzles and scores"
    add("maze", "Generated Maze", "Mark a shortest route on a 30 × 30 grid.",
        "The generator samples walls and two open endpoints. It keeps puzzles whose shortest route visits at least 110 cells. "
        "Many routes can tie. The reported fresh samples are separate from the official Maze-Hard benchmark.", maze)
    add("sudoku", "Sudoku", "Complete a 9 × 9 grid while preserving the clues.",
        "Each row, column and 3 × 3 box must contain each digit once. The confirmation used newly generated puzzles with one solution. "
        "Half had 26 clues. The other half had 24 clues and required more search by a separate computer program.", sudoku)
    add("panel", "Panel", "One puzzle with the candidates produced for it in one run.",
        "One maze evaluated with two solver fits gives two panels. Four readers can each choose from the same panel. "
        "That creates four decisions about one set of answers. Counting them as four new mazes would overstate the evidence.", ranking)
    add("mixedpanel", "Mixed panel", "A set of proposals containing both correct and incorrect answers.",
        "Only these panels let two readers differ in success on the same candidates. This label describes the quality of the answers. "
        "The separate mixed checkpoint study varies which solver produced them.", ablations)
    add("candidate", "Candidate", "A complete proposed grid that can be scored or returned.",
        "At a reading step the solver chooses its most likely symbol at each position. This gives one candidate. "
        "Several attempts can produce exactly the same grid, and the final choice can still be wrong.", paper)
    add("strict", "Strict success", "Find any shortest route and preserve everything else.",
        "The prediction must pass the shortest-path check. Every cell must also stay as supplied or change from empty to a route mark. "
        "Two different routes of the same minimum length can both pass.", metrics)
    add("shortest", "Shortest-path score", "The original Maze evaluator checks the predicted route.",
        "This score asks whether the proposed path connects the endpoints with minimum length. "
        "The check can overlook edits elsewhere in the grid. Strict scoring separately checks every cell for such changes.", metrics)
    add("exact", "Exact match", "Every cell must equal the supplied solution.",
        "For Maze the generator chooses a reference route by exploring down, left, right and up in that order. "
        "A different shortest route can lose this point. For a uniquely solvable Sudoku, the complete correct board is unique.", paper)
    add("availability", "Availability", "At least one candidate in the panel is correct.",
        "Check each grid after the system has made its choice. If even one passes, a perfect chooser could solve this panel. "
        "The percentage of panels that pass gives the ceiling for a reader restricted to those candidates.", metrics)
    add("selected", "Returned accuracy", "How often the one answer handed back to the user passes.",
        "Score only the chosen grid under the stated rule. If one of eight grids is correct and a different, incorrect grid wins, "
        "the panel counts toward availability and scores zero for the returned answer.", metrics)
    add("overlooked", "Overlooked answer", "The system had a solution and returned an error.",
        "Every failed decision falls into one of two groups. Either all candidates failed or the reader missed a correct one. "
        "Subtract returned accuracy from availability on the same panels to measure the second group.", metrics)
    add("rescue", "Rescue", "A previously failed search gains a solution.",
        "For an editing rescue, all eight original answers fail and a new draft passes. Report separately whether the reader actually returns a solution. "
        "Keeping every original protects availability, though an incorrect draft can still displace a correct choice.", "answer_revision/EVALUATION.md")
    add("unanimous", "Unanimous failure", "All eight attempts give exactly the same wrong grid.",
        "Matching final symbols can hide differences in earlier probabilities. The long private editor recovered one of 191 such panels. "
        "Four identical grids in each of two groups can still be two different answers, so this diagnosis requires checking across groups.", "revision_budget/DIVERSITY.md")

    category = "Solvers and checkpoints"
    add("ebr", "EBR · Energy-Based Reasoner", "A solver that repeatedly adjusts an internal state to lower a learned score.",
        "EBR starts with random numbers for each cell. At every step a neural network scores the state given the maze. "
        "The solver follows a direction that lowers this energy and injects noise. A decoder turns the resulting state into symbols.", "alternative_descent/backbone.py")
    add("released", "Released EBR", "The publicly distributed Maze solver weights.",
        "The public model trained on 1,000 Maze-Hard mazes for 50,000 updates. These weights initialize our two further-trained copies. On the internal replay of 8,192 generated mazes, running the public model for 168 steps "
        "and choosing the lowest energy among eight final grids gave 96.191% strict success.", comparison)
    add("continued", "Continued EBR", "The released solver after 12,000 additional training updates.",
        "Two runs started from the same public weights and used a pool of 32,768 additional mazes. Seeds 17 and 53 produced two saved sets of weights. "
        "We kept these fixed while fitting the readers and editors. Running longer on one puzzle changes a different quantity, inference depth.", "prefix_memory/LOCK.md")
    add("fprm", "FPRM · Fixed-Point Reasoning Model", "A recurrent solver that seeks a state which changes very little on another update.",
        "We ran the released Maze model on eight rotations and reflections and mapped every output back. "
        "The main test used step 400, with a separate reading at 100. This tests how a reader transfers to another solver at these budgets.", transfer)
    add("trm", "TRM · Tiny Recursive Model", "A small neural network reused many times to refine its prediction.",
        "The Sudoku solver carries two internal states between updates. Copying both lets a child try a temporary digit while the parent can continue unchanged. "
        "For our frozen third-party TRM-MLP at step 16,275, one round makes three cycles of seven network calls. The normal 16 rounds therefore cost 336 calls to a shared two-layer module.", "grid_reader/panel.py")
    add("checkpoint", "Checkpoint", "A saved version of a trained model.",
        "Training changes millions of numbers called weights. Reloading one snapshot fixes which version answers the puzzles. "
        "Running the same weights twice with different random starts tests a different source of variation from changing the weights.", mixture)
    add("seed", "Random seed", "A number that identifies a reproducible stream of random choices.",
        "A training seed can change the fitted weights. A generation seed can change the puzzles. A solver seed can change the initial states and noise. "
        "For a fair paired comparison we match the relevant draws and change the component under study.", mixture)
    add("ema", "EMA · Exponential moving average", "A saved average of recent model weights.",
        "After each training update, blend a little of the new weights into the previous average. "
        "The editor keeps 99.5% of the previous average at each step. Evaluation uses the final averaged weights for a single model.", schedule)
    add("supervision", "Supervision", "Information about good answers used to teach a model.",
        "Readers learn from labels saying which proposed grids pass. Editors learn from verified complete answers close to their starting grid. "
        "This requires extra training data and computation. Test choices are saved before the grader sees them alongside the answers.", paper)
    add("frozen", "Frozen weights", "A model keeps the same learned parameters during the comparison.",
        "A frozen solver can still produce different answers on different starts. A frozen reader can rank those answers without further training. "
        "In the transfer study the reader had learned only from EBR outputs before it saw FPRM predictions.", transfer)

    category = "Search and computation"
    add("start", "Start or lane", "One attempt to solve the puzzle from its own initial state.",
        "Several attempts can use the same network with different random inputs. Each develops a sequence of states called a trajectory. "
        "Keeping the same lane numbers across two methods helps match their initial states and subsequent noise.", "live_budget/adaptive.py")
    add("width", "Width", "How many attempts explore the puzzle.",
        "Eight starts mean width eight. Saving a grid from each start three times gives 24 proposed answers while width stays eight. "
        "Here width counts search attempts. Neural networks also use the word for the number of features in a layer.", ranking)
    add("depth", "Depth", "How many solver updates follow one another along a trajectory.",
        "Eight EBR starts at depth 42 cost 336 solver updates in total. Extending all eight to 168 costs 1,344 in total. "
        "The solver can process many starts together. Separate timing reveals how much wall time that saves.", live)
    add("clock", "Reading step or clock", "A point where the solver’s current prediction is recorded.",
        "For the EBR archive the clocks are 42, 84 and 168 solver updates. Later clocks reuse the earlier computation. "
        "The trained reader also gets an indicator of which clock produced each answer.", ranking)
    add("archive", "Answer archive", "Keep earlier complete answers eligible for the final choice.",
        "At full depth the Maze reader can compare eight grids at each of three clocks. A final-only rule sees just the last eight. "
        "Both versions can run the solver for the same 168 steps per start.", comparison)
    add("terminal", "Early, terminal and archive energy", "Choose the lowest-energy answer among grids from specified steps.",
        "Early energy uses the eight grids at step 42. Terminal energy uses the eight at 168. Archive energy considers all 24 at steps 42, 84 and 168. "
        "The terminal and archive policies spend the same number of solver updates.", comparison)
    add("first", "First attempt", "Return the first lane without ranking the others.",
        "The matched baseline replay extracts the first answer from an eight-lane run. "
        "It estimates accuracy for a single attempt. A separate one-lane run would be needed to measure its speed.", comparison)
    add("restart", "Restart", "Spend more work on a new attempt starting from scratch.",
        "After eight attempts of 42 steps, another eight starts cost 336 additional updates. "
        "Extending the original eight to 84 costs the same number. Which choice finds more missing answers depends on the checkpoint.", "live_budget/OUTCOMES.md")
    add("routing", "Adaptive depth", "Decide which puzzles in a batch get extra steps.",
        "Start eight attempts on each of 16 mazes. At step 42 select five mazes to continue through step 168. "
        "The others keep their early answers. This costs 651 solver updates per maze on average, with a longest run of 168.", live)
    add("priority", "Reader or energy priority", "Use an early score to decide who continues.",
        "Reader priority extends the five mazes whose winning reader scores are lowest. Energy priority extends those whose best energies are highest. "
        "Both still use a trained reader to pick the eventual answer.", live)
    add("risk", "Error risk", "Estimate the chance that the early choice is wrong.",
        "A small fitted model uses early scores, energies and grid agreement. It sends the five highest-risk puzzles for more computation. "
        "Even a very likely error can be hard to fix with extra steps.", value)
    add("gain", "Expected gain", "Estimate how much continuing could improve the returned answer.",
        "Estimate the chance of fixing a wrong choice and subtract the chance of spoiling a correct one. "
        "Both terms account for how likely the early choice is to be wrong or right. The five largest predictions receive extra work.", value)
    add("forecast", "Fitting the priority forecasts", "Learn which early signals predict an error, a repair or a regression.",
        "Each reader gets its own probability models trained on 16,384 panels. They combine 20 early measurements of scores, energy and agreement. "
        "If either outcome occurs fewer than 20 times, the model uses a smoothed overall rate for that event.", value)
    add("compact", "Batch compaction", "Continue only the five chosen puzzles together.",
        "Gather the eight states for each chosen maze into a smaller batch of 40 attempts. After the extra steps, put the answers back in order. "
        "Changing the batch shape can change numerical rounding, so a replay of the full batch can give slightly different answers.", frontier)
    add("wide", "Wide search · 16 or 18 starts", "Spend extra work on simultaneous fresh starts.",
        "Keep the original eight random draws, add eight or ten more and run every attempt to step 42. The reader chooses among the resulting grids. "
        "This costs 672 or 756 updates per maze compared with 651 on average for adaptive depth.", frontier)
    add("fixeddepth", "Fixed depth and width", "Give every maze the same number of starts and steps.",
        "Four starts through step 84 and eight starts through step 42 both cost 336 updates. The deeper version also keeps the step-42 answers. "
        "Likewise, eight starts through 84 and sixteen through 42 each cost 672 updates.", live)
    add("oneslot", "One-slot replay", "Ask what would happen if only one maze in each batch could continue.",
        "Give the maze with highest priority its stored full-depth result. Keep the early answers for the other fifteen. "
        "That allocation implies 399 updates per maze on average. Its runtime and the effects of using a smaller batch remain unmeasured.", "allocation_frontier/SLOTS.md")
    add("mixed", "Mixing checkpoints", "Use the public EBR for four attempts and a further-trained copy for the other four.",
        "The baseline uses two separate EBR copies, each trained for 12,000 updates beyond the same 50,000-update public checkpoint. Each makes four attempts. Replace the second copy with the public weights, keeping the eight random starting states and 42 steps per attempt. "
        "Remove duplicate answers within each group and let one reader choose across both. The attempts solve independently.", mixture)
    add("two", "Two continued fits", "Give four starts to each of the two continued checkpoints.",
        "Use weights from seed 17 for one group and seed 53 for the other. Reverse the roles and repeat. "
        "Comparing with the mixed policy asks what the released checkpoint adds beyond using two separately trained versions.", mixture)
    add("split", "Split · same weights", "Run two groups of four using one continued checkpoint.",
        "The groups use different starting states and noise. Each discards repeated answers locally. "
        "This controls for running two smaller groups when testing a change in the weights of the second group.", mixture)
    add("joint", "Joint · eight together", "Run all eight starts in one group with the same continued weights.",
        "One pass processes all lanes together and removes duplicates across all eight outputs. "
        "Comparing joint with split exposes differences in runtime, rounding and duplicate handling. Each lane still evolves independently.", mixture)

    category = "Choosing an answer"
    add("energy", "Energy", "The learned score EBR tries to reduce during a solve.",
        "The simplest selection rule returns the complete grid from the state with lowest energy. "
        "Energy describes an internal state. A low value can still produce a wrong grid when decoded.", comparison)
    add("reader", "Reader or verifier", "A trained network that scores a proposed answer.",
        "The individual Maze reader, labeled Private in training charts, uses 44,260 parameters. It examines the input, one grid, local patterns, counts, time and energy. "
        "The early reader scores eight answers at step 42. The full-depth reader scores all 24 through step 168.", ranking)
    add("noenergy", "Energy-free reader", "A separately trained reader that can score grids without solver energy.",
        "The reader still sees the puzzle, candidate, symbol counts and clock. Duplicate grids keep their first occurrence. "
        "This makes it usable on FPRM solutions and edited drafts, where an EBR energy would have no direct meaning.", "reader_challenge/PLAN.md")
    add("readerfit", "Reader training schedule", "Train for 9,600 updates on 16,384 labeled Maze panels.",
        "Each batch has eight panels with both good and bad answers, two all correct and two all wrong. Every fourth update through step 2,400 uses four starts. "
        "Other updates use eight. The reader learns both to recognize correct grids and to rank them above errors.", ablations)
    add("ownhistory", "Own history reader", "Keep three decoded answers from the same attempt together.",
        "At each cell, follow the symbols chosen at steps 42, 84 and 168. The reader can learn which changes tend to signal a good grid. "
        "The other attempts enter only at final selection.", "history_control/history.py")
    add("votes", "Anonymous votes", "Show the distribution of symbols at each cell and reading step.",
        "If six of eight lanes mark a cell as part of the route, the vote for that symbol is 75%. "
        "The reader can use the vote at each time without knowing which lanes changed their answers.", "answer_archive/reader.py")
    add("ownvotes", "Own history and votes", "Combine one attempt’s record with the group’s anonymous votes.",
        "The reader can track its own three guesses and see how popular each symbol was at each step. "
        "Comparing this with linked histories tests the extra value of following other individual attempts through time.", "history_control/history.py")
    add("linked", "Linked histories · Joint reader", "Keep track of which earlier predictions came from the same attempt.",
        "A record follows one cell in one lane across three reading steps. The linked reader can combine these records across attempts. "
        "A control keeps the lane’s own history and the votes at each step. The comparison tests whether the links add useful information.", ranking)
    add("counts", "Counts only", "Summarize the net change in how often each symbol occurs.",
        "Subtract the input count of each symbol from its count in the answer. A small reader scores these six changes and the reading step. "
        "Two proposals can add the same number of route marks in completely different places.", ablations)
    add("calibrated", "Calibrated energy", "Train a scoring rule on the solver’s energy and reading step.",
        "A small network learns from correct and incorrect answers how to interpret energy at different times. "
        "It combines that prediction with a learned penalty for high energy. The ordinary energy rule simply takes the minimum.", ablations)
    add("combined", "Counts and energy", "Give one small reader both sets of numerical clues.",
        "The input describes the reading step, energy and six changes in symbol counts. The reader also learns a direct weight for each change and an energy penalty. "
        "The locations of the changes are hidden.", ablations)
    add("histogram", "Symbol transitions", "Count which input symbols became which output symbols.",
        "For six symbols there are 36 possible pairs, including unchanged cells. Add those counts to the counts-and-energy reader. "
        "It can tell whether a route mark replaced a blank or a wall, but the counts omit the location.", ablations)
    add("patch", "Local patch reader", "Look at the puzzle and proposed answer in 3 × 3 neighborhoods.",
        "Learn eight local pattern scores at every cell. Summarize each by its average, maximum and minimum across the grid. "
        "A small network combines these 24 values with counts, energy and the reading step.", ablations)
    add("multiscale", "Multiscale reader", "Combine details from different neighborhood sizes.",
        "At each cell the full reader considers its symbol and average symbol frequencies in windows of 3 × 3 and 7 × 7 cells. "
        "Three further layers mix nearby information before the network summarizes the whole grid.", "answer_archive/reader.py")
    add("ablation", "Reader ablation", "Remove an input and measure what a retrained reader can still learn.",
        "These readers train on matching examples and labels for 9,600 updates. Disabling features leaves some weights unable to affect a score. "
        "The connected parameter count excludes those weights. The test only times selection once candidates are ready.", ablations)
    add("nocounts", "Reader without explicit counts", "Retrain the full spatial reader with its count inputs disabled.",
        "The reader keeps energy, the clock and spatial patterns. It can still estimate how frequent a pattern is by averaging its responses. "
        "This comparison tests the value of supplying counts directly.", ablations)
    add("neither", "Spatial features only", "Train the full spatial reader without explicit counts or energy.",
        "The model still sees the puzzle, candidate and reading step. It keeps the first copy of a repeated grid so that energy cannot affect that choice. "
        "This reader also serves as a control in the FPRM transfer test.", ablations)
    add("mode", "Whole-grid mode", "Return the most frequently proposed complete answer.",
        "Count identical grids before removing duplicates. If one grid occurs three times and five others occur once, the first wins. "
        "The baseline replay and FPRM controls break ties by mean confidence and then order. The reader ablation uses lower energy and then order.", ablations)
    add("medoid", "Hamming medoid", "Choose the grid closest to all the others combined.",
        "For two proposals, count the cells where their symbols differ. Add these distances from one proposal to every other one. "
        "The proposal with the smallest total wins. It must be an existing complete answer.", controls)
    add("consensus", "Probability consensus", "Rank intact grids by the support their symbols receive across attempts.",
        "For each blank cell, average each symbol’s predicted probability across attempts. Score each proposed grid by the mean log probability of its symbols under those averages. "
        "The rule returns the highest scoring proposal, preserving the whole grid.", controls)
    add("confidence", "Mean confidence", "Average how strongly the solver favors its chosen symbols.",
        "At each originally blank cell, take the largest predicted symbol probability and average over those cells. "
        "A high value means the network favors its guesses. It can still be certain about a wrong answer.", controls)
    add("logmean", "Mean log confidence", "Make low-confidence cells count more heavily in the ranking.",
        "Take the logarithm of each winning probability on original blanks before averaging. A single very uncertain cell lowers this score sharply. "
        "Return the complete grid with the largest average.", controls)
    add("weakest", "Weakest cell", "Prefer the grid with the strongest minimum confidence.",
        "For each board, find the original blank where the solver is least confident in its chosen symbol. "
        "If one board’s minimum is 60% and another’s is 45%, the first wins even if the second has the higher average.", controls)
    add("entropy", "Predictive entropy", "How spread out the probabilities are among possible symbols.",
        "When almost all probability belongs to one symbol, entropy is low. When several symbols look equally plausible, entropy is higher. "
        "A stable wrong prediction can have low entropy, so confidence alone cannot certify correctness.", "native_comparison/CONFIDENCE.md")
    add("logit", "Logit", "A raw score produced by a neural network.",
        "Each cell can have a score for every possible symbol. The largest score determines the predicted symbol. "
        "A normalization such as StableMax turns the scores into probabilities that sum to one.", controls)
    add("q", "Q halt score", "The solver’s own learned signal for when to stop.",
        "Ranking by Q chooses the candidate with the largest halt logit. This is a fixed comparison using a signal the solver already supplies. "
        "A model that wants to stop can still have an incorrect grid.", transfer)
    add("residual", "Fixed-point residual", "How far the internal state is from satisfying its update equation.",
        "A small residual suggests another model update would have little left to change. One FPRM control chooses the candidate with the smallest residual. "
        "A state can settle around an incorrect answer.", transfer)
    add("identity", "Original view", "Use the answer obtained from the puzzle in its supplied orientation.",
        "FPRM also solves seven equivalent rotations and reflections. Each prediction is mapped back to the original coordinates before comparison. "
        "The original view is useful for tracking how a change of orientation affects agreement with a specific reference.", transfer)
    add("duplicates", "Duplicate handling", "Decide which copy of a repeated grid can win.",
        "Energy-aware readers keep the lowest-energy copy and break ties by first appearance. Energy-free readers keep the first copy. "
        "The four-plus-four policies apply this filter separately to each group before comparing scores.", mixture)

    category = "Editing and sharing"
    add("worker", "Worker", "One application of the same network to a particular attempt.",
        "Four workers can propose four separate drafts while sharing a single set of learned weights. "
        "In the earlier generator studies a worker instead runs a fresh trajectory after seeing information from earlier attempts.", repair)
    add("history", "Prediction history", "The probabilities an attempt assigned to each symbol at several steps.",
        "The editor reads the probabilities at steps 18, 30 and 42. A final grid shows which symbol won. "
        "Earlier readings can reveal whether a runner-up was once favored or whether a confident prediction changed suddenly.", repair)
    add("editor", "Recurrent answer editor", "A small network that can propose a new grid after search.",
        "The editor combines nearby cells and information from the entire grid. Over four rounds it revises the chance of keeping each symbol, using a suggested alternative or writing another symbol. "
        "Only the last draft is decoded. All eight original answers remain eligible.", "answer_revision/revision.py")
    add("private", "Private editor or worker", "A worker can observe its own trajectory and the puzzle.",
        "The private editor receives the same attempt’s history in both input slots. This keeps its size matched to the paired editor. "
        "In the temporary-hint study a private worker instead repeats its own early readings. Neither receives another attempt’s record.", repair)
    add("paired", "Paired editor or worker", "A worker receives records from two different attempts.",
        "The paired editor sees its own history and the next attempt in a random cycle. Where they disagree, the other answer supplies a candidate alternative. "
        "The earlier generators give each fresh worker two prior histories. Separate training makes the one-source control a fair competitor.", repair)
    add("shortfit", "Short editor fit · 8,000 updates", "Train a new 137,768-parameter network from random weights. The solver and reader stay frozen.",
        "Draw eight mazes per update from a pool of 40,960. Failed searches receive extra weight. The 8,000 updates use 64,000 draws. The learning rate rises for 400 updates and then falls smoothly. "
        "The final averaged weights produce four revision rounds per worker at evaluation.", repair)
    add("longfit", "Long editor fit · 16,000 updates", "Compare 16,000 updates against 8,000 with the same editor architecture.",
        "Start again from the same random weights as the short run. Keep EBR frozen. The first 8,000 batches of eight mazes are identical, then another 8,000 batches bring the total to 128,000 draws. Stretch the learning-rate schedule over 16,000 updates. "
        "This tests the whole training recipe. The number of revision rounds per answer stays at four.", schedule)
    add("targets", "Editor training targets", "Teach each draft to approach one complete verified solution.",
        "Compare the anchor grid with the reference and the correct candidates from both solver fits. Choose the grid differing in the fewest cells. "
        "A correct anchor therefore learns to preserve its answer. Other equally valid solutions may be missing from the training pool.", repair)
    add("schedule", "Learning-rate schedule", "Set how far each training update can move the weights.",
        "Both editor fits increase the learning rate to 0.00035 over 400 updates. A smooth cosine curve then reduces it to one tenth of the peak. "
        "The longer fit stretches this decline over more training, so matching early training examples still allows the weights to diverge.", schedule)
    add("editorreplay", "Paired editor with its own record", "Remove the peer after training the two-input editor.",
        "Repeat the worker’s own history in both input slots while keeping the paired weights fixed. This checks how those weights respond to losing the peer. "
        "The private editor gets its own training run with the repeated input.", "answer_revision/revision.py")
    add("unlinked", "Unlinked peer history", "Keep the peer’s final answer and substitute another attempt’s earlier readings.",
        "The editor still sees the same final symbols and probabilities. Only the readings at 18 and 30 come from a different peer. "
        "This tests sensitivity to the sequence of predictions leading to that final answer.", "answer_revision/revision.py")
    add("displaced", "Spatially displaced peer", "Move the second record out of alignment with the puzzle.",
        "Read the grid as a list of 900 positions and rotate that list by 300 places, wrapping at the end. "
        "The symbols and probabilities are preserved at different locations. A loss here can reflect sensitivity to corrupted inputs.", "answer_revision/revision.py")
    add("site", "One-site search", "Try changing just one symbol in a proposed grid.",
        "Each of four anchors can nominate up to 16 different single-cell edits. The frozen reader keeps one draft per anchor. "
        "Variants take alternatives from the anchor’s own history, a peer or all four editable attempts.", "answer_revision/rivals.py")

    category = "Guiding new attempts"
    add("waves", "Two waves of attempts", "Finish four ordinary attempts before starting the next four.",
        "Each wave costs four attempts of 42 steps. The second wave can use the first wave’s records. "
        "Both waves together cost 336 solver updates and require 84 steps in sequence. The reader keeps all eight answers eligible.", initial)
    add("fixed", "Fixed continuation split", "Divide four extra attempts between longer runs and fresh starts.",
        "For example, keep the first four grids, extend two of those trajectories to step 84 and start two others from scratch. "
        "The five controls vary the number extended from zero to four. They all use the same solver weights.", initial)
    add("initial", "Learned initial displacement", "Use earlier attempts to change where a fresh attempt begins.",
        "After four EBR starts, a transformer proposes four patterns of changes to the hidden state of each new worker. It selects one before the first update. "
        "Each new worker then runs 42 ordinary descents. The reader ranks all eight completed answers.", initial)
    add("initialfit", "Starting-state training · 8,000 updates", "Compare each changed start with an ordinary twin during training.",
        "The twin shares the worker’s random draws. Replacing that worker with its twin reveals how the chosen change affected the group’s reward. "
        "Each batch includes two layouts where the first four failed, one with mixed outcomes and one sampled uniformly.", initial)
    add("hints", "Temporary input hints", "Briefly adjust how a new worker sees the puzzle.",
        "After six ordinary steps a worker can leave its input alone or apply one of two learned changes to at most 8% of its cell representations. "
        "The hint lasts from steps 7 through 18. Steps 19 through 42 restore the original input.", hints)
    add("hintfit", "Hint training · 6,000 updates", "Teach the network where to intervene and which action to take.",
        "Run each worker with no hint and with each of two hints under the same noise. Four workers with three choices give 81 possible groups to score during training. "
        "At evaluation the model chooses one action per worker from its early observations.", hints)
    add("utility", "Generator training reward", "Give most credit for getting the returned answer right.",
        "A correct selection earns one point. Add half a point if any candidate is correct and one eighth of the fraction of correct new workers. "
        "The grader supplies these signals during training. The deployed worker must predict useful changes on its own.", hints)
    add("privatehints", "Private hints", "Decide whether to intervene using only the new worker’s own progress.",
        "The worker sees its symbol probabilities at steps 2, 4 and 6 and internal states at 4 and 6. Its own probabilities fill both history slots. "
        "It can choose either hint or leave the solver alone.", hints)
    add("simultaneous", "Eight together and private hints together", "Run all eight attempts concurrently through 42 steps.",
        "One policy leaves every attempt alone. The other lets only the last four use private hints. "
        "The two policies share random draws with each other. Their first four attempts can differ from those in the two-wave study.", "recovery_generator/recovery_eval.py")
    add("generatorreplay", "Generator source replays", "Change the records seen by the trained two-history generator.",
        "First-only and second-only repeat one source twice. Removing both supplies zeros for starting displacements or the worker’s own readings for hints. "
        "The shifted replay moves the second record by 300 positions. Each replay keeps the trained weights fixed.", "recovery_generator/prior.py")
    add("single", "Single-source generator", "Train a new worker with the same earlier history in both source slots.",
        "The initial-displacement and temporary-hint studies both include this control. Each worker receives one earlier attempt’s record twice. "
        "That lets the network learn how to exploit one source before we ask what a second distinct source adds.", initial)
    add("none", "No-source generator", "A learned starting adjustment with both earlier records removed.",
        "The initial-displacement control sees the puzzle, its fresh state and a random role. Both source slots contain zeros. "
        "It still learns how to start a new attempt, which helps isolate the contribution of the earlier histories.", initial)
    add("communication", "Communication between attempts", "One attempt’s record can change what another attempt generates.",
        "To test whether a second history helps, compare equally trained workers with one or two sources. Hold the recipient and noise fixed and remove or misalign the extra record. "
        "Count both rescues and losses before ranking. Independent attempts can improve coverage without exchanging information.", initial)

    category = "Sudoku search"
    add("boardreader", "Sudoku board reader", "Score each proposed 9 × 9 grid using its spatial patterns.",
        "The Maze reader design is adapted to 11 possible symbols and trained anew on Sudoku. Mean uncertainty takes the place of solver energy. "
        "The network also sees the original puzzle, proposed board, symbol counts and parent reading step.", board)
    add("scalar", "Fitted confidence", "Learn how to combine four summaries of a Sudoku prediction.",
        "The model receives the mean and minimum confidence over original blanks, the solver’s halt score and the parent step. "
        "It learns to rank the same nine candidates as the board reader using only these summaries.", board)
    add("sudokufit", "Sudoku reader training · 4,800 updates", "Fit both selectors on the same 32,768 training puzzles.",
        "Each batch contains 64 panels, half with both correct and incorrect boards. The selectors share digit relabelings, correctness labels and learning rates. "
        "Each uses its final averaged weights for seeds 17 and 53. The TRM solver stays fixed.", board)
    add("dependency", "Longest dependency", "Count how many updates have to happen in sequence.",
        "The last uncertainty branch needs 14 parent steps followed by two child steps. That gives a dependency of 16, even though all branches together with the parent cost 26 updates. "
        "The timing run executes the children sequentially.", board)
    add("branch", "Uncertainty branching", "Try two temporary digits at a blank where the solver is torn.",
        "At parent steps 6, 10 and 14, find the blank with the smallest gap between its top two digits. Copy the state twice and give each copy one digit for a step. "
        "Restore the puzzle for one more step. Three parent and six child boards compete after 26 updates.", "grid_reader/panel.py")
    add("margin", "Digit probability gap", "The difference between the two most likely digits at a blank.",
        "A cell with 48% on one digit and 46% on another has a gap of two percentage points. "
        "The uncertainty policy picks the smallest gap among the original blanks. This choice uses predictions alone.", sudoku)
    add("random", "Random blank", "Try the same two leading digits at a uniformly sampled blank.",
        "Keep the branch times and total work fixed. Repeat the policy three times on each puzzle and average its three success indicators. "
        "Each trial selects its own answer. No trial can borrow an answer from another.", sudoku)
    add("serial", "Serial TRM", "Follow a single uninterrupted sequence of Sudoku updates.",
        "Serial 16 reads the last board after 16 updates. Serial 26 spends the same total updates as the branching policy. "
        "The serial archive also considers earlier boards, using confidence to choose among all 26 readings.", sudoku)
    add("alternating", "Alternating guesses", "Try one child at a time, alternating between the two leading digits.",
        "At steps 6, 8, 10, 12 and 14, copy the parent and try one digit at its most uncertain blank. "
        "The child takes two updates. The parent runs to 16, bringing the total to 26.", sudoku)
    add("views", "Two Sudoku views", "Solve the same puzzle in two equivalent forms.",
        "Keep the original puzzle and create another by relabeling digits and rearranging rows or columns in ways that preserve the rules. "
        "Run each for 13 steps, undo the transformation and choose among all 26 readings.", sudoku)
    add("sudokuhybrid", "Sudoku hybrid", "Combine two views with two temporary guesses per view.",
        "Run each view for nine steps. Fork twice at its most uncertain blank and give each child two updates. "
        "Map the two parent grids and four child grids back to the original puzzle. Mean confidence selects one after 26 total updates.", sudoku)

    category = "Reading the evidence"
    add("batch", "Batch", "A group of puzzles processed together on the device.",
        "The Maze timing runs usually group 16 layouts. In adaptive runs only five receive extra work, so one maze’s treatment depends on the others. "
        "Resampling whole batches preserves that relationship when estimating uncertainty.", live)
    add("ms", "Milliseconds per puzzle", "Elapsed time for a batch divided by the number of puzzles.",
        "One millisecond is a thousandth of a second. A batch of 16 that takes 800 milliseconds gives 50 milliseconds per puzzle. "
        "All 16 answers become available together. A single user waiting for the batch experiences the full delay.", live)
    add("gh200", "GH200", "The NVIDIA hardware used for the reported device timings.",
        "The timing studies warm up the model, wait for the GPU to finish each timed run and measure complete policies. "
        "A model doing fewer solver updates can still take longer if it reorganizes the batch or runs several smaller passes.", live)
    add("pp", "Percentage points", "The difference between two percentages on the same scale.",
        "Moving from 97% to 98% gains one percentage point, or ten additional correct answers per thousand attempts. "
        "In that example the error rate falls from 3% to 2%, a one-third relative reduction.", "history_control/OUTCOMES.md")
    add("switches", "Gains and losses", "Count which puzzles change from wrong to right and which go the other way.",
        "Run both methods on the same inputs. Subtract the losses from the gains and divide by all paired decisions to obtain the change in accuracy. "
        "Two methods can tie overall while each solves cases the other misses.", "revision_budget/OUTCOMES.md")
    add("uncertainty", "Uncertainty interval", "A range showing how sensitive a measured difference is to the sampled puzzles.",
        "The studies repeatedly draw whole puzzles or batches with replacement, keeping related decisions together. "
        "The middle 95% of the resulting differences gives a common interval. It describes the tested fits. Retraining new models introduces additional variation.", ranking)
    add("bootstrap", "Paired bootstrap", "Repeat the comparison on many resampled versions of the same cohort.",
        "A puzzle may appear twice in a resample while another is absent. All methods use the same resampled cases. "
        "The protocols typically repeat this 20,000 times and preserve whole batches when the policy depends on neighboring puzzles.", live)
    add("primary", "Primary comparison", "The question and decision rule fixed before inspecting test scores.",
        "A study can require a positive interval and improvement for each solver seed. An average improvement alone then falls short. "
        "If the data leave room for both benefit and harm, the comparison remains unresolved.", ranking)
    add("efficiency", "Efficiency criteria", "Allow a small accuracy loss only when the system saves enough work and time.",
        "Against full depth, the lower 95% limit for the accuracy change must exceed −0.10 percentage points. "
        "The policy must also use at most half the solver updates and process at least 1.5 times as many mazes per second on each solver.", frontier)
    add("adjusted", "Bonferroni adjustment", "Use stricter intervals when making several claims together.",
        "The allocation study tests expected gain against risk, 16 starts and 18 starts. Dividing the 5% error allowance across three comparisons gives 98⅓% intervals. "
        "A superiority claim also requires the primary efficiency test and positive effects for each solver and reader fit.", frontier)
    add("replay", "Retrospective replay", "Ask a new question using already generated candidates.",
        "Saved scores and grids let us compare several selection rules on precisely the same attempts. "
        "A fresh deployment can test whether the effect persists when each method actually runs on new puzzles and pays its own costs.", "native_comparison/MIXTURES.md")
    add("development", "Development data", "Examples used to inspect learning and check implementation.",
        "Some training charts deliberately include many panels where every original answer failed. They reveal whether repairs are possible. "
        "A separate evaluation on fresh puzzles estimates the benefit across the full distribution.", schedule)
    add("cohort", "Evaluation cohort", "The particular set of puzzles used for a comparison.",
        "Results from two experiments can differ because their puzzles, solver noise or readers changed. "
        "For a direct comparison, measure both methods on the same puzzles and preserve the matching when calculating differences.", mixture)
    return rows


def plans():
    """Proposed tests. These decisions describe what future evidence would justify."""
    return [
        dict(id="normalized", priority="Next", study="baseline",
             title="A · Does selecting an answer beat spending the same training time on the solver?",
             why="The three original-data EBR runs now support the same reader comparison. Training a scorer also costs GPU time to collect the candidates it learns from. A strong alternative is to spend that time improving the solver itself.",
             design="Start with the three 50,000-update EBR checkpoints. Compare the frozen solver and its reader against a continuation given the time spent collecting that solver’s ten banks and fitting the deployed reader. Use original training layouts only. Match inference work and report synchronized time.",
             rival="Compare against lowest energy, most frequent grid and a simpler learned spatial scorer on identical panels. Keep the unmodified reproduction separate. Use the same rule for all solver fits.",
             decision="Report exact reference and both shortest-path scores, depth, time, total work, memory and paired gains and losses. Replicate on new layouts before claiming generalization.",
             terms=["maze","ebr","exact","reader","seed"]),
        dict(id="crossmaze", priority="Next", study="transfer",
             title="B · Can one reader rank several solvers on Maze-Hard?",
             why="An EBR reader picked valid FPRM routes on generated mazes, but it often missed the reference. The reader may rely on the solver or orientation.",
             design="Hold the task fixed. Freeze an energy-free reader and apply it to EBR, FPRM and TRM. Then train the same reader separately on each solver’s training outputs. Treat Maze rotations and reflections as a distinct source of variation.",
             rival="Within each solver, let voting, confidence and a locally trained scorer choose from identical grids. Time each deployment and retain the original orientation baseline.",
             decision="Report candidate availability, conditional selection errors, exact and both route scores. Keep claims about frozen transfer distinct from adaptation and report every solver.",
             terms=["maze","ebr","fprm","trm","reader"]),
        dict(id="coherent", priority="Prototype", study="budget",
             title="C · Can the editor combine information across failed attempts?",
             why="The old editor tied its private counterpart. A new editor can retrieve learned evidence from an entire attempt and use it to update several positions.",
             design="Keep original proposals, append revised grids and use a common frozen reader. Compare private, locally averaged and coherent evidence with identical training draws. Shuffle which positions travel together.",
             rival="Match private editing, marginal pooling and ordinary additional reasoning by cost. Check whether real donors improve on equally trained controls.",
             decision="Count new correct grids when none were available. Also report returned successes and losses. A gain in choosing an old answer cannot establish revision.",
             terms=["editor","rescue","reader","maze"]),
        dict(id="c4", priority="One-seed screen", study="budget",
             title="C4 · Learn which other attempt is worth following",
             why="On the enriched development set the first four-history model matched its own guidance-disabled result. The new design asks what would have happened if the same worker had received different advice.",
             design="Begin with one seed. Replay six actions for each worker from a fixed state under identical continuation noise. Recombine the resulting 24 endings into 1,296 possible panels. Learn to predict a change in returned success relative to using the worker’s own history.",
             rival="Give the private and single-donor controls the same number of possible writes. Compare choice against shuffled score assignments, endpoint-only advice and equally costly independent attempts.",
             decision="Require an advantage over private and shuffled routing on a fresh noise draw, then replicate with a second seed. Only claim use of temporal evidence after beating endpoints alone.",
             terms=["editor","rescue","reader","maze"]),
        dict(id="verifyhint", priority="Deferred", study="hints",
             title="Can one earlier attempt reliably guide a new one?",
             why="One earlier history beat the private hint by 0.229 points in an exploratory comparison. "
                 "The effect ranged from 0.067 to 0.391 points across two fits. The single-source model always chose its second hint.",
             design="Before testing on fresh mazes, fix the single-source versus private contrast and repeat training with several new matched seeds. "
                    "Keep the solver, noise, training draws, hint schedule and reader paired. Record whether the spatial edit changes with the source.",
             rival="Include a private model with the same training budget, simultaneous private hints timed in their own deployment, and a trained version with one always-active field. "
                   "Replay the single-source model with its source replaced by its own readings and with the source spatially shifted.",
             decision="Use fresh held-out puzzles and require a positive paired lower limit, consistent gains across new fits, and more available solutions. "
                      "Report speed, exact agreement and regressions. Credit source information only if it also beats the equally trained private rule.",
             terms=["hints", "single", "privatehints", "hintfit", "simultaneous", "communication"]),
        dict(id="forkcontrol", priority="Planned", study="sudoku",
             title="Which part of the 26-round Sudoku method earns its gain?",
             why="On the full public test, two views with branching reached 90.050% versus 89.220% with two longer views. The two procedures allocate their rounds differently. Branching in one view also beat serial depth by 1.526 points.",
             design="Freeze a new set of puzzles before comparing methods. Repeat with independent transformation seeds. Give each view nine rounds, then spend four more on two continuations of two rounds each. Change only how the temporary digit and position are selected. Score every digit and log selection errors separately from missing solutions.",
             rival="Compare against unmodified continuations, random blanks, the highest-confidence guess, two 13-round views, a 26-round serial run and the highest-confidence choice among all 26 serial readings. Keep the same confidence rule for every multi-answer search. Time the entire implementation and disclose where Sudoku symmetries enter.",
             decision="Credit the choice of uncertain blanks only if it beats the same branching procedure with randomly chosen sites on fresh puzzles across seeds. Evaluate the learned version separately from procedures that use Sudoku-specific transformations.",
             terms=["sudoku", "trm", "exact"]),
        dict(id="matchmaze", priority="Planned", study="baseline",
             title="How much survives the official Maze-Hard protocol?",
             why="Our full-depth score measures valid routes on generated mazes with extra training. Most published rows score exact agreement on 1,000 Maze-Hard tests. Several routes can be equally short.",
             design="Freeze the policy before the comparison. Reproduce the released EBR with one and five starts, 16 segments of 21 steps each and lowest-energy selection. Report exact match, any shortest route and the stricter grid-preserving score on identical predictions. Document prior access to the public test set and keep an independent generated replication.",
             rival="At fixed starts, weights and compute, change only how we choose a grid. Separate results for the original 1,000 training mazes from runs using extra generated examples or checker labels. Include an energy baseline with the same extra solver training.",
             decision="Report all three endpoints, extra labels, training cost, reader cost and paired intervals. Limit benchmark claims to the setting actually matched. Use a fresh cohort to test small effects that 1,000 puzzles cannot resolve.",
             terms=["maze", "ebr", "exact", "reader"]),
        dict(id="matchsudoku", priority="Planned", study="sudokureader",
             title="Does selection still help on the full Sudoku-Extreme test?",
             why="The current cohorts contain generated boards or rows from a training file. A frozen solver could have seen some of those rows. The benchmark contains 422,786 test puzzles.",
             design="Lock the solver checkpoint, training IDs, reader, maximum depth, starts and stopping rule before scoring. Use all 422,786 test boards with exact agreement on every digit. Disclose any earlier use of the test split and report a fixed subset separately if needed for diagnostics.",
             rival="Start with the unmodified TRM-MLP at 16 rounds. Compare against confidence selection with the same attempts, solver calls and training labels as the learned reader. Separate runs using a Sudoku verifier or extra fitting data from the small-data comparison.",
             decision="Report paired gains and losses, training examples, latency, network calls and score on the full split. Require an improvement over the best matched selector before claiming transfer.",
             terms=["sudoku", "trm", "exact", "scalar"]),
        dict(id="combine", priority="Planned", study="mixed",
             title="Can editing still help after mixing checkpoints?",
             why="Both approaches recovered many failures with four different guesses. They may be solving the same puzzles.",
             design="Run a 2 × 2 comparison on fresh mazes. Keep four continued starts fixed. Give the other four to the same model or the release. "
                    "With each source choice, switch the long private editor on or off for the first four starts. Use one frozen energy-free reader throughout.",
             rival="Compare against each ingredient alone. Also time the original mixture with its energy-aware reader and extra mixed starts that fit the same time budget.",
             decision="Require higher returned strict accuracy than either ingredient alone on both solver fits, with positive paired lower bounds. "
                      "Report overlapping rescues, displaced choices and measured time. Claim a practical gain only if it survives the time-matched comparison.",
             terms=["mixed", "private", "longfit", "noenergy", "rescue"]),
        dict(id="adaptive", priority="Planned", study="frontier",
             title="Which mazes still need extra steps after editing?",
             why="On the fresh sample, selective depth corrected 681 decisions at nearly full accuracy. Stronger short proposals may already solve some of these mazes.",
             design="Freeze an eight-start solver and editor. Save the early answers, the edited drafts and the later answers on development data. "
                    "Train a new forecast of when the deeper answer will improve on the edited choice. Evaluate the complete policy on new batches of sixteen.",
             rival="Measure editing alone, depth alone, the original risk rule, and full continuation after editing. Charge the real cost of all short passes, scoring and gathering.",
             decision="Report how many depth rescues overlap the editing rescues. Retain the joint design only if its efficiency advantage survives the best separate policy at comparable time. "
                      "Choose the accuracy margin and work budget before drawing the new evaluation.",
             terms=["gain", "risk", "efficiency", "compact", "private", "rescue"]),
        dict(id="historytest", priority="Planned", study="budget",
             title="Does an editor need the earlier predictions?",
             why="Successful edits often introduce a symbol missing from all four final guesses. The editor could infer it from the puzzle and final probabilities alone.",
             design="Train a matched private editor using the final probability vector in all three history slots. Recompute its suggested alternatives from that final vector alone. "
                    "Match the architecture, four rounds, targets, draws and 16,000-update schedule.",
             rival="Compare with the fully trained history editor using steps 18, 30 and 42 on identical starts and the same reader.",
             decision="Credit early information only if it increases both availability and returned strict accuracy on fresh layouts. Report gains and losses for each solver and time the added readings.",
             terms=["history", "private", "longfit", "availability"]),
        dict(id="agreement", priority="Planned", study="editor",
             title="Can a new source break a unanimous wrong answer?",
             why="The long private editor recovered just one of 191 unanimous failures. The release helped on a different sample. The overlap is unknown.",
             design="Keep eight original grids and check equality across all eight. On agreement, compare four private drafts, four released starts and four more continued starts. "
                    "At inference use agreement alone. Identify wrong agreements only after choices are sealed.",
             rival="Keep the original eight unchanged. Also compare with spending the same extra work on randomly selected puzzles.",
             decision="Report new solutions among unanimous failures and damage to unanimous correct answers. Adopt an agreement rule only if it improves returned accuracy across the whole sample at comparable time.",
             terms=["unanimous", "restart", "private", "released", "ms"]),
        dict(id="unique", priority="Planned", study="transfer",
             title="Does the reader transfer when only one route works?",
             why="The FPRM reader often found a valid route different from the reference. Unique routes remove this ambiguity.",
             design="Generate a fresh set of mazes certified to have exactly one shortest route, plus a matched set with several. Match route length and wall density. "
                    "Freeze the energy-free reader and run the same eight views on both sets.",
             rival="Compare with probability consensus, the original view and the other fixed FPRM rules on the same grids.",
             decision="Require a gain over the fixed controls on the unique-route set. Check that strict and exact agree there. Report how often each solver supplies a solution before ranking.",
             terms=["fprm", "consensus", "strict", "exact", "availability"]),
        dict(id="harder", priority="Planned", study="sudoku",
             title="Which Sudoku search survives a harder test?",
             why="The serial solver already exceeded 99% on the confirmation puzzles. A CPU search filter left little room to distinguish neural methods.",
             design="Use development puzzles to choose a generator with enough serial errors for a useful comparison. Freeze it before drawing new, uniquely solvable puzzles. "
                    "Test every puzzle at 26 total updates with one confidence rule.",
             rival="Compare the two-view hybrid against uncertainty branches, two views alone, random blanks and serial reasoning.",
             decision="Require a positive paired lower bound against both ingredients before crediting the hybrid. Report availability, missed boards, exact accuracy and measured time for each difficulty group.",
             terms=["trm", "branch", "sudokuhybrid", "views", "exact"]),
        dict(id="sharing", priority="Conditional", study="editor",
             title="Can a second attempt contribute specific information?",
             why="Paired and private editors tied after longer training. Different recovered puzzles leave open which information, if any, a peer supplies.",
             design="If a paired design first beats private editing on development data, freeze it. On fresh layouts hold the recipient fixed and compare the true peer, a repeated own record and a peer with its cells shifted. "
                    "Inspect the same worker’s draft before selection.",
             rival="Use an equally trained private worker, a control with anonymous symbol votes and independent restarts at comparable time.",
             decision="Require extra valid drafts and better returned answers over the trained controls. Check that the gain depends on the correctly aligned record. Sensitivity to a corrupted input alone is insufficient.",
             terms=["paired", "private", "communication", "worker", "availability"]),
    ]
