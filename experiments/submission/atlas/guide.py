"""What each comparison actually tests, read alongside the scored evidence."""
import json


def contrast(title, test, reference, ask, baseline, treatment, fixed, inference, takeaway, population, learned):
    return dict(title=title, test=test, reference=reference, ask=ask, baseline=baseline, treatment=treatment,
                fixed=fixed, inference=inference, takeaway=takeaway, population=population, learned=learned)


COMPARISONS = {
    "mixed": contrast(
        "Which weights should make the eight attempts?", "4 from a trained copy + 4 from public EBR", "4 each from two further-trained copies",
        "Can the original Maze solver find a route that two further-trained versions both miss?",
        "Start with the public Energy-Based Reasoner (EBR). Train two copies separately for 12,000 more updates each. Copy A makes four attempts and copy B makes four. Each attempt starts from a different random state.",
        "Keep copy A’s first four attempts. For the other four, load the original public weights instead of copy B’s. This is what mixing checkpoints means. The models run separately and never exchange messages.",
        "The same eight random starts, the same noise and the same trained scoring network, called the reader. Repeat with A and B swapped. Each reader makes its own choice.",
        "Each attempt takes 42 solver steps. Remove duplicate answers within each group of four. The reader scores the finished grids and returns one. Eight attempts cost 336 solver steps in either case.",
        "Substituting the public EBR for the second trained copy raised valid-route accuracy from 97.948% to 98.590%. Exact agreement with the stored path fell from 93.764% to 92.668%. Many of the new routes were equally short.",
        "New generated mazes · 2 solver assignments × 4 readers", "No new training. The original weights had 50,000 training updates. Both comparison copies had 12,000 more each."),
    "budget": contrast(
        "Does twice the editor training help?", "16,000 editor updates", "8,000 editor updates",
        "Can a longer training schedule teach the editor to fix more of the solver’s wrong answers?",
        "Freeze the further-trained EBR solver and the reader. Train a separate editor from random weights for 8,000 optimizer updates. One version reads its own attempt. A second version also reads a neighboring attempt. Each version learns to revise a grid in four rounds from predictions saved at steps 18, 30 and 42. We average both versions across two solver fits.",
        "Start each editor over from the same random weights. Train for 16,000 updates with a slower learning-rate decay. The first 8,000 batches match the shorter runs. Neither editor starts from EBR weights or resumes the 8,000-update checkpoint.",
        "Two frozen EBR solvers, the corresponding readers, training pool, supervision, starting guesses and four editing rounds. Average the two versions and two solver fits within each layout before comparing schedules.",
        "Eight starts run 42 steps. Four editors each add a draft without removing any original answer. One fixed reader chooses among twelve. The longer schedule changes training cost only. We did not remeasure runtime here.",
        "After 8,000 updates the editor using its own predictions scored 98.273% and the editor also seeing a peer scored 98.160%. Both reached 98.471% after 16,000 updates. Longer training helped both. A benefit from sharing remains unproven.",
        "New generated mazes · 2 solver fits × 2 editor types per schedule", "Only the 137,768-parameter editor is trained. Compare 8,000 with 16,000 updates from scratch, eight layouts per update."),
    "editor": contrast(
        "Can another attempt improve a draft?", "Editor sees two attempts", "Editor sees one attempt",
        "When editing one answer, does access to a second attempt’s history help?",
        "A private editor receives two copies of its own attempt’s predictions at steps 18, 30 and 42. For each cell it can keep the answer, use a previously likely alternative or propose a different symbol.",
        "A paired editor replaces the duplicate with the next attempt’s history. When the two disagree, the other attempt’s symbol becomes the proposed alternative. The paired editor has the same number of weights as the private one.",
        "Same frozen EBR checkpoint, eight ordinary attempts, training batches, four editing rounds and final reader for each seed. Both editors get 8,000 training updates.",
        "Keep all eight original grids after 42 steps. Edit the first four, then rank all twelve. The extra rows test whether spending more work on independent attempts could explain the improvement.",
        "Giving the editor a second history hurt at this budget. Separately, the editor using its own history recovered 289 failed searches without losing a valid route compared with keeping only eight originals.",
        "New generated mazes · 2 solver, editor and reader combinations", "Two new editors per solver were trained from scratch for 8,000 updates each. The EBR weights stayed fixed."),
    "baseline": contrast(
        "How much does the reader add at full depth?", "Learned reader", "Most frequent grid",
        "With the same 24 candidate answers, can a learned scoring network outperform choosing the most common grid?",
        "Run the further-trained EBR eight times on one maze. Save each run’s answer at steps 42, 84 and 168. Count complete duplicate grids and choose the most frequent. This was the strongest of eight fixed ranking rules here.",
        "Use a separate learned reader to score each proposed grid using the maze, its predicted answer, time, symbol counts and energy. Return the highest-scoring grid. No solver weights change between the two methods.",
        "Same 24 answers and the same 1,344 solver updates. The full table also includes the original EBR weights so you can separate further training from saving earlier answers and learning to choose.",
        "Each of eight starts runs 168 steps. Reading intermediate grids adds candidates without rerunning the solver. Each of four reader fits is evaluated separately. A fixed rule needs only one decision per solver and maze.",
        "The further-trained solver with our reader scored 98.625%. The released solver with its final energy rule reached 96.191%. That broader gap includes multiple changes. The 97.406% most-frequent-grid baseline isolates the benefit of learning to choose.",
        "Reused allocation mazes · identical grids for the two ranking rules", "Two EBR copies received 12,000 more updates. The reader was trained separately for 9,600 updates. This analysis reuses the fitted models."),
    "reader": contrast(
        "Can we choose a solution earlier?", "Reader after 42 steps", "Energy through step 168",
        "Can a trained reader pick a valid route sooner than the solver’s own energy score?",
        "Run eight EBR attempts for 168 steps each. Keep the 24 grids from steps 42, 84 and 168. EBR assigns a number called energy to each state. Return the grid with the lowest energy.",
        "Stop all eight attempts after 42 steps and let a learned reader choose among those eight answers. It has seen correctness labels during training. It has no path checker at inference.",
        "Same two frozen solver fits, same starts and first 42 steps. Both ranking methods choose complete grids. The energy rule sees three times as many candidates.",
        "Eight starts × 42 steps cost 336 solver updates versus 1,344 at full depth. Compare the rows at the same depth to isolate ranking from the change in computation.",
        "The reader selected more valid routes at a quarter of the solver work. Running that same reader to full depth still helped. This result compares early reading with deeper energy selection.",
        "New generated mazes · 2 solver fits × 4 readers", "Train the reader for 9,600 updates from random weights on labeled outputs from frozen EBR solvers. Energy selection needs no separate training."),
    "frontier": contrast(
        "Which mazes need more steps?", "Continue 5 of 16 mazes to step 168", "Continue all 16 mazes to step 168",
        "Can we save half the solver work while losing at most 0.10 percentage points of accuracy?",
        "In each batch of 16 mazes, run eight EBR attempts per maze all the way to 168 steps. A trained reader selects one answer from the grids saved at steps 42, 84 and 168.",
        "At step 42, rank mazes by the predicted chance of fixing an error minus the chance of spoiling a correct answer. Continue all eight attempts on the five most promising mazes. Keep the reader’s early answer for each of the other eleven.",
        "The solver, reader and starting draws are identical. We time actual runs. Two wider controls spend similar work on 16 or 18 short attempts instead. Another control prioritizes the chance of being wrong.",
        "The baseline uses 8 × 168 = 1,344 solver steps per maze. Selecting five averages 8 × 42 + (5/16) × 8 × 126 = 651. Each continued maze still gets 168 steps per attempt.",
        "Selective depth met the prespecified accuracy tolerance and reduced mean runtime by about 42%. It beat both wider searches on accuracy. The simpler rule that prioritizes likely errors remains competitive.",
        "New generated mazes · 512 batches of 16 × 8 deployments", "Reuse the further-trained solver, reader and forecasts fitted on earlier examples. No fitting on these 8,192 mazes."),
    "depth": contrast(
        "Can a low reader score tell us when to continue?", "Continue 5 lowest-scoring mazes", "Continue all 16 mazes",
        "Does the reader’s own confidence identify the mazes that benefit from extra steps?",
        "Run eight EBR attempts to 168 steps for every maze. The same learned reader can choose any of the 24 grids from three saved steps.",
        "At step 42, rank the 16 mazes by the reader’s score for the best early answer. Continue all eight attempts only on the five with the lowest scores.",
        "Same models, same initial draws, same rule for choosing the final grid. This first study uses the raw score to allocate work.",
        "Continue five of sixteen in a smaller batch. Mean solver work falls from 1,344 to 651 steps. The other eleven return their best early grid.",
        "This first routing rule saved time but missed the accuracy tolerance. A low score can signal a hard puzzle even when more steps would do little.",
        "New generated mazes · 512 batches of 16 × 8 deployments", "Reuse frozen EBR and its reader. No separate forecast was trained."),
    "allocation": contrast(
        "Which rule should allocate extra steps?", "Predicted improvement", "Predicted error",
        "Among uncertain early answers, can we identify the ones that more computation will actually fix?",
        "After 42 EBR steps, estimate the risk that the reader’s early choice is wrong. Continue the five mazes at highest risk in each batch of sixteen.",
        "Estimate how likely extra steps are to fix an error or spoil a correct answer. Subtract the second probability from the first and prioritize the five largest differences.",
        "Both rules use the same twenty early measurements, solver states and reader. Each gets exactly five continuation slots.",
        "Run eight starts for each maze. The selected mazes continue to 168 steps. Everyone else stops at 42. Both rules spend an average of 651 solver steps per maze.",
        "Only eight of 65,536 decisions differed in correctness. This test left the advantage of estimating improvement unresolved. A separate fresh study tested the efficiency of selective depth.",
        "New generated mazes · 512 batches of 16 × 8 deployments", "Fit small statistical forecasts on the existing reader training examples. The EBR solver and reader stay fixed."),
    "ablations": contrast(
        "How much spatial information does the reader need?", "Full spatial reader", "Local patch reader",
        "Could a simpler reader spot the same mistakes with only small patches of a proposed route?",
        "The local model looks at 3 × 3 neighborhoods of the input and candidate. It combines summaries of these patterns with energy and symbol counts to assign one score per grid.",
        "The full reader also learns from larger regions and shares a summary across all cells. Compare its choices with those of the local network on exactly the same proposals.",
        "Each reader gets the same labels, examples, candidate order, augmentations and optimizer budget. The networks differ in structure and capacity.",
        "Eight starts run for 42 steps. Each method picks one of the eight finished grids. Timings in the expanded rows cover only scoring, so they cannot measure end-to-end speed.",
        "The larger reader won on average, but one local fit did better. The comparison reuses test data that helped motivate it. Several fixed rules and simplified readers are also shown.",
        "Reused early-reader mazes · 2 solver fits × 4 readers", "Train the alternative readers for 9,600 updates on the original reader data. Reuse the full reader for comparison."),
    "transfer": contrast(
        "Can an EBR reader rank another solver’s answers?", "Transferred EBR reader", "Probability consensus",
        "Can a reader trained on EBR outputs choose correct answers from a different model without retraining?",
        "Use a released Fixed-Point Reasoning Model (FPRM) on eight rotations and reflections of each maze. Restore the original coordinates. The consensus rule scores each proposed grid by how well it agrees with the views’ predicted symbol probabilities.",
        "Give the same grids to a reader trained only on EBR answers. This version was trained without EBR energy because FPRM provides a different kind of score. It can only choose a grid already produced.",
        "Same eight views and 400 updates per view. No FPRM results enter reader fitting. This changes solver family while keeping the puzzle type fixed.",
        "Eight views × 400 fixed-point updates = 3,200 updates per maze. The 100-step comparison is separate. The reader cannot use the 100-step grids when selecting the 400-step answer.",
        "The reader often chose another valid shortest route. It reached 99.838% on the valid-route criterion and 24.673% on the stored reference. A paper measuring exact reference agreement is asking a different question.",
        "New generated mazes · 8 transformed views × 4 readers", "The FPRM weights and four EBR-trained readers stay fixed. Only the reader’s earlier training used EBR answers."),
    "initial": contrast(
        "Can earlier attempts guide new starting states?", "Two earlier histories", "One earlier history",
        "Can a new attempt use two earlier attempts to choose a better starting state than it could with one?",
        "Four EBR attempts run for 42 steps and save predictions at steps 18, 30 and 42. Each of four new workers gets the same record twice from one earlier attempt. A separate transformer chooses one of four changes to its starting state.",
        "Give the worker records from two different earlier attempts. Apply one change of matched size before step one. Run all 42 steps normally after that.",
        "Both versions have the same size, training budget, initial solver states and noise. The no-history model sees empty records. Ordinary controls use the same total steps for different combinations of retries and continuations.",
        "Four attempts finish before the next four begin. That is 336 solver steps in total with 84 steps in sequence. A frozen reader chooses one of the eight final grids.",
        "One and two earlier histories each solved 31,976 of 32,768 decisions. Adding a history rescued 65 decisions and spoiled 65 others. The tie in aggregate hides changes to individual answers.",
        "New generated mazes · 2 fitted systems", "Train three new starting-state networks per solver for 8,000 updates each. Neither the solver nor the reader is updated."),
    "hints": contrast(
        "Should a new attempt use other attempts’ predictions?", "Hints from two earlier attempts", "Hints from its own evidence",
        "Can another attempt’s predictions guide a temporary change to how the solver sees the maze?",
        "After four complete EBR attempts, run four new ones. Each new worker gets six ordinary steps to collect evidence. A trained network uses that worker’s early predictions and state, puzzle embeddings and a random role label to decide whether and where to change its input.",
        "Also supply prediction histories from two of the completed attempts. The worker may leave its input alone or apply a learned change at up to 72 of 900 cells during steps 7–18. Restore the original input at step 19.",
        "Same starts, worker capacity, training opportunity, hint duration and final reader. A separate model repeats one earlier history. Use the private and two-history models for the prespecified test.",
        "Four attempts × 42 steps, then four more × 42. A reader returns one of eight answers. Training explores all 81 combinations of actions across the four workers. Each deployed worker takes just one action.",
        "The two-history advantage was uncertain and changed sign across fits. One earlier history gave the highest score. Its comparison with private hints was chosen after seeing the results, so we need a fresh test.",
        "New generated mazes · 2 fitted systems", "Train three new hint networks per solver for 6,000 updates each. The solver and reader are frozen."),
    "sudoku": contrast(
        "Where should a Sudoku solver try two guesses?", "Smallest probability gap", "Random blank",
        "Does choosing the blank where the two most likely digits are closest help more than guessing at a random blank?",
        "Run the released Tiny Recursive Model (TRM). At steps 6, 10 and 14 choose a random original blank. Copy the solver state twice and try one of the two most likely digits in each copy.",
        "Keep the procedure and choose the blank with the smallest probability gap between its two leading digits. Insert each guess for one update. Restore the original clues for a second update before reading the result.",
        "Same frozen TRM, same two digits per selected site, same confidence rule. The random baseline repeats with three draws per puzzle. We average those outcomes within each puzzle.",
        "The parent uses 14 updates. Six branches use two more each, giving 26 total. Rank three parent boards and six child boards by mean confidence on the original blanks. Return one board with no legality check.",
        "Targeting uncertain cells beat random sites and a 26-step serial solver. A hybrid that also changes the puzzle’s orientation scored higher. The serial solver already exceeded 99% on these generated puzzles.",
        "Generated Sudoku · 8,192 with 26 clues and 8,192 filtered puzzles with 24 clues", "No new training. All methods use the same released TRM-MLP weights at training step 16,275."),
    "sudokureader": contrast(
        "Does a trained reader improve Sudoku selection?", "Reader sees the whole board", "Confidence and stopping signals",
        "If a Sudoku solver has already proposed nine answers, does inspecting the board help more than knowing how confident it was?",
        "Fit a small network on confidence summaries, the solver’s stopping score and the step at which each candidate was read. It gets no view of the individual cells.",
        "Train a spatial reader to see the puzzle and each proposed board, its time, counts and confidence. The reader architecture was adapted from Maze and trained anew on Sudoku.",
        "Same nine candidate boards, correct-answer labels, training draws and optimization schedule. The mean-confidence row shows what a fixed rule can already accomplish.",
        "A frozen TRM runs for 14 steps and branches at 6, 10 and 14, trying two digits for two updates each. The nine candidates cost 26 model updates. Each selector returns a complete board.",
        "Both trained selectors and simple mean confidence found every available correct board. The search produced a solution on 29,526 of 32,768 puzzles. The remaining cases require better proposals.",
        "Sudoku-Extreme training CSV · different rows held out from reader fitting", "Fit both selectors from scratch for 4,800 updates each. Possible exposure of the released TRM to these puzzles is unknown."),
}


def stage(name, origin, data, schedule, link):
    return dict(name=name, origin=origin, data=data, schedule=schedule, link="experiments/"+link)


def training_lineage():
    return dict(
        release=stage("Original EBR solver",
            "The public Energy-Based Reasoner learns a score called energy. It repeatedly adjusts an internal state to lower that score, then decodes the state into a proposed path. A checkpoint is a saved set of model weights.",
            "The EBR authors used 1,000 Maze-Hard training mazes, without augmentation. We use their public moving-average weights. The authors’ test results appear separately under Published baselines.",
            "50,000 training updates, batch 64, up to 6 training segments. The model has roughly 1.8 million parameters. Its training is separate from all additional project training.",
            "alternative_descent/REPRODUCE.md"),
        continued=stage("Two further-trained EBR copies",
            "We initialized two copies from those same public weights. We updated all solver weights separately with random seeds 17 and 53. These ordinary solvers have no communication module. We call them continued EBR.",
            "A shared training pool of 32,768 new 30 × 30 mazes and 1,024 separate development mazes. Shuffling gave 32,298 and 31,932 training layouts actually used in the two runs. No new orientations were added to the labels.",
            "12,000 additional optimizer updates per copy. Each handles 24 states for 42 descents per update. The training loops logged about 76.5 and 78.5 minutes respectively on a GH200. We kept the final moving-average weights.",
            "prefix_memory/LOCK.md"),
        reader=stage("Learned reader for Maze",
            "This separate 44,260-parameter network starts from random weights. It learns to distinguish valid from invalid answers and rank them. The solver stays fixed. The reader sees a maze, one proposed grid, the step, symbol counts and energy.",
            "16,384 additional generated mazes, half from each continued solver. Eight attempts at each of three reading times give 393,216 correctness labels before duplicate removal. There are 512 separate development cases.",
            "9,600 AdamW updates per fit with 12 mazes per batch, four reader seeds (17, 53, 79, 107). We test readers separately. Each deployment returns one answer. A valid-path checker supplies training labels and evaluates the returned answer.",
            "history_control/PLAN.md"),
        noenergy=stage("Reader trained without energy",
            "We trained another reader from scratch on the frozen EBR answers. It uses what the input and proposed grid look like, the symbol counts and the reading step. It does not need the solver’s energy value.",
            "The same 16,384 EBR training mazes, 24 candidate grids per maze, 512 development mazes and extra correctness labels as the learned Maze reader.",
            "9,600 AdamW updates with 12 mazes per batch and four reader fits. Editor tests use the reader matching each solver seed. Transfer to FPRM uses all four separately.",
            "reader_challenge/PLAN.md"),
        forecast=stage("Forecasts for allocating extra steps",
            "For each reader, estimate the risk of a wrong answer at step 42, then how often continuing fixes a mistake or damages a correct answer. The predicted gain is the chance of a repair minus the chance of a regression.",
            "Use the same 16,384 archived training mazes as the reader. Each early decision has twenty features, including confidence, energy and agreement. Compare it with the outcome at full depth.",
            "Fit regularized logistic regressions. Choose among five penalty values with four-fold validation by batch. Refit on eligible examples. Rare events use a smoothed constant. There is no neural-network training schedule here.",
            "marginal_value/VALUE.md"),
        editor=stage("Separate editor · 8,000 updates",
            "This 137,768-parameter network starts from random weights. It learns four rounds of revision from earlier solver probabilities. Each target is the nearest verified complete solution in a pool of candidates and the reference. A correct answer is its own target.",
            "Use 40,960 eligible training mazes from the cached generator data. Draw eight with replacement per update, favoring failures. The 64,000 draws per fit covered 16,494 or 16,196 distinct layouts depending on the seed.",
            "8,000 AdamW updates per fit, including 400 warmup steps to 0.00035 followed by cosine decay. The four fitting loops took 191–196 seconds each, excluding solver and reader training and cache generation.",
            "answer_revision/LOCK.md"),
        longer=stage("New editor fits · 16,000 updates",
            "Initialize from the same random weights as the short runs. The EBR solver and reader remain frozen. Each editor starts at update zero. These are separate runs with a longer learning-rate schedule.",
            "Same pool of 40,960 and identical first 8,000 batches per seed. With 128,000 draws per fit, the two seeds covered 24,366 and 24,256 distinct layouts.",
            "16,000 AdamW updates, same 400-step warmup and peak, with decay stretched to the new horizon. The four fitting loops took 374–394 seconds each. Training time and inference time measure different things.",
            "revision_budget/PLAN.md"),
        initial=stage("Starting-state network",
            "A new two-layer transformer chooses a change to the fresh hidden state. We freeze each EBR copy after its 12,000 additional training updates and pair it with its own frozen reader trained for 9,600 updates. A training-only twin gets identical noise and no intervention, so we can reward useful changes.",
            "49,152 eligible generated training layouts. Four draws per update, including two cases in which all four original attempts failed, one with both right and wrong answers and one sampled uniformly.",
            "8,000 AdamW updates or 32,000 draws per fit. Train three designs per solver. The fitting loops took 2.60–2.68 hours apiece.",
            "paired_generation/LOCK.md"),
        hints=stage("Temporary input network",
            "A separate transformer learns where to modify the input and which of two learned changes to use. It can also abstain. It learns from complete answers and from the effect of its actions on the final reader’s choice.",
            "40,960 eligible generated training layouts. Of four draws, two target cases where all originals failed, one targets a mix of correct and wrong originals and one is unrestricted. The two seeds exposed each variant to 9,278 and 9,029 distinct mazes within 24,000 draws.",
            "6,000 AdamW updates at batch four. A 300-step warmup reaches 0.00035, then cosine decay. Six fits took about 2.82–3.02 hours apiece in the training loop. Only the final moving-average weights were evaluated.",
            "recovery_generator/LOCK.md"),
        fprm=stage("Released FPRM solver",
            "The Fixed-Point Reasoning Model repeatedly updates a state toward a stable answer. We loaded the public Maze checkpoint at step 78,120. No EBR weights go into this solver.",
            "The authors report 1,000 Maze-Hard training mazes without augmentation. Our reader learned from EBR outputs on extra generated mazes. It saw no FPRM examples during fitting.",
            "The paper reports 60,000 epochs. We did no additional solver training. We read eight transformed views at step 400, with a separate diagnostic at 100. We kept the released stopping settings. No run stopped within 400 updates, so these are early readings of the same process.",
            "family_transfer/PLAN.md"),
        trm=stage("Released Sudoku TRM-MLP",
            "The Tiny Recursive Model revises a working state and an answer state. We froze gaoxin492’s third-party TRM-MLP reproduction at step 16,275. Its publisher reports 84.80% on the full test. The original paper’s 87.4% refers to its own model. One solver update runs three cycles, each with six working-state calls and one answer call.",
            "The paper’s small-data recipe uses 1,000 Sudoku-Extreme puzzles augmented 1,000 times each. We cannot verify exactly which original boards were used for this checkpoint. The step number identifies the weights.",
            "The checkpoint configuration specifies global batch 4,608 and seed 0. Its exact training duration and weight averaging are unverified. The paper describes 60,000 epochs at batch 768. We did no further solver training. Our updates count full rounds at inference. The standard 16 rounds correspond to 336 calls to the shared two-layer network.",
            "grid_reader/evidence/jobs/9703656/frozen.json"),
        board=stage("Two trained Sudoku selectors",
            "Both start from random weights. The baseline uses confidence summaries. The spatial network also sees each cell. Both use a correctness label for the whole candidate board.",
            "32,768 Sudoku-Extreme training-file boards for fitting, 4,096 for development and 32,768 other boards for scoring. We excluded earlier IDs and checked digit-renamed equivalents. These are separate from the official test file.",
            "4,800 AdamW updates, batch 64, 200 warmup steps to 0.0008 then cosine decay. Each batch draws 32 boards with both correct and incorrect answers and 32 without that restriction. We use final averaged weights at seeds 17 and 53.",
            "grid_reader/PLAN.md"),
    )

COMPONENTS = {
    "mixed":"release continued reader", "baseline":"release continued reader",
    "reader":"release continued reader", "depth":"release continued reader",
    "allocation":"release continued reader forecast", "frontier":"release continued reader forecast",
    "ablations":"release continued reader", "transfer":"fprm release continued noenergy",
    "editor":"release continued noenergy editor", "budget":"release continued noenergy editor longer",
    "initial":"release continued reader initial", "hints":"release continued reader hints",
    "sudoku":"trm", "sudokureader":"trm board",
}


def annotate(data, root):
    stages=training_lineage()
    data["stages"]=stages
    data["coverage"]={}
    for job in ("9643692","9648455"):
        folder=f"experiments/prefix_memory/evidence/jobs/{job}"
        j=json.loads((root/folder/"done.json").read_text())
        assert j["arm"]=="plain" and j["steps"]==12000
        data["coverage"][str(j["seed"])]=dict(seconds=j["seconds"],exposure=j["layouts"],file=folder+"/done.json")
    assert [r["exposure"] for r in data["coverage"].values()]==[32298,31932]
    extras={
        "Release and data source":"alternative_descent/REPRODUCE.md",
        "Continuation data order":"prefix_memory/protocol.py",
        "Solver copy 17":"prefix_memory/evidence/jobs/9643692/done.json",
        "Solver copy 53":"prefix_memory/evidence/jobs/9648455/done.json",
        "Reader data":"answer_archive/LOCK.md",
        "Generation and route labels":"maze_transfer/GENERATOR.md",
    }
    for s in data["studies"]:
        k=s["id"]
        s["model"]="FPRM" if k=="transfer" else "EBR" if s["task"]=="Maze" else "TRM-MLP"
        s["guide"]=dict(COMPARISONS[k])
        s["stages"]=COMPONENTS[k].split()
        if s["task"]=="Maze":
            if k=="transfer":
                s["backbone"]="Fixed-Point Reasoning Model (FPRM)"
            else:
                s["backbone"]="Energy-Based Reasoner (EBR)"
            s["data_note"]=("We generate 30 × 30 mazes with two open endpoints, a wall probability between 30% and 50%, and a shortest route visiting at least 110 cells. "
                "The official Maze-Hard test has 1,000 different mazes. Our solver and reader pipeline uses additional training data.")
            s["score_note"]=("A correct returned grid marks a shortest path and preserves the rest of the input. Multiple paths can pass. "
                "Exact match is stricter here because it requires the particular path stored by the generator.")
            s["sources"].update({title:"experiments/"+path for title,path in extras.items()})
        else:
            s["backbone"]="Tiny Recursive Model (TRM-MLP)"
            s["data_note"]=("We generated uniquely solvable 9 × 9 puzzles by removing clues from solved boards. Half were filtered for difficulty according to a separate search program. These are different from the official Sudoku-Extreme test split." if k=="sudoku" else
                "We scored a new set of 32,768 uniquely solvable boards from the Sudoku-Extreme training file. They were held out from training the two readers. Their exposure to the public solver is unknown.")
            s["score_note"]="A solved board matches the complete unique solution, including every clue. One wrong digit makes the whole board incorrect."
        for stage_id in s["stages"]:
            entry=stages[stage_id]
            if entry["link"] not in s["sources"].values():
                s["sources"][entry["name"]]=entry["link"]
        if s["model"]=="TRM-MLP":
            s["sources"]["Third-party checkpoint and prior exposure"]="docs/PILOT.md"
        if k in {"budget","editor","initial","hints"}:
            s["sources"]["Layout pool"]="experiments/conditional_paths/LOCK.md"
        if k=="budget":
            s["sources"]["Original editor training"]="experiments/answer_revision/evidence/training.json"
