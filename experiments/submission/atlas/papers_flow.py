"""Published benchmarks. The scores use each paper's own data and scoring rule."""


def _frm(task, peak):
    sudoku = task == "Sudoku"
    score, spread = ("99.2%", "0.3") if sudoku else ("98.0%", "1.8")
    if peak:
        score = "99.5%" if sudoku else "99.9%"
    result = "Peak" if peak else "Three-seed mean"
    return dict(
        id=f"frm-{task.lower()}-{'peak' if peak else 'mean'}",
        model="Flow Reasoning Model (FRM)",
        task=task,
        dataset="Sudoku-Extreme" if sudoku else "Maze-Unique",
        setting=f"{result} · fixed-point forcing",
        score=score,
        metric="Exact grid",
        params="7M" if sudoku else "8M",
        train=("1,000 puzzles per seed, balanced by difficulty and augmented using Sudoku symmetries."
               if sudoku else "1,000 official 30 × 30 mazes. Walls and endpoints stay fixed."),
        schedule=(("100,000 + 100,000 updates, batch 128." if sudoku
                   else "300,000 + 100,000 updates, batch 64.")
                  + " First feed predictions back, then train on states from 16-step runs. Epochs, GPU and time · Not reported."),
        test=("Fixed 1,000-puzzle subset of the official test split." if sudoku
              else "1,000 official test mazes, each with a unique route."),
        inference="The solver refines a noisy grid. Validation sets the number of model calls, including final readout. Calls and candidates at this score · Not reported.",
        caveat=(("Best observed setting." if peak else f"Standard deviation {spread} percentage points across three training seeds.")
                + (" Test subset only. Clues stay fixed." if sudoku else " Maze-Hard uses different puzzles.")),
        source="Flow Reasoning Models: Turning Flows Into Efficient Recurrent Reasoners",
        url="https://arxiv.org/abs/2606.29150",
        locator=("arXiv v3 · " + ("Table 1, §4.1" if peak else "Table 2, §4.3 and Appendix B.2")
                 + " · Table 3 and Appendix A.1–A.4"),
        links={"Score table": f"https://arxiv.org/pdf/2606.29150#page={6 if peak else 8}",
               "Training and splits": "https://arxiv.org/pdf/2606.29150#page=11"},
    )


def _serrm(task, steps, score):
    sudoku = task == "Sudoku"
    cycles = 6 if sudoku else 4
    if sudoku:
        setting = "Shared digit weights" + (" · extended run" if steps == 128 else "")
        caveat = ("The paper uses the full test set for validation. " +
                  ("Extra steps use the same trained model." if steps == 128
                   else "Relabeling digits also relabels the prediction."))
    else:
        setting = "Separate symbol embeddings"
        caveat = "Walls and endpoints have distinct meanings. Enforcing symbol symmetry yielded 0% in Table A7."
    return dict(
        id=f"serrm-{task.lower()}-{steps}",
        model="SE-RRM",
        task=task,
        dataset="Sudoku-Extreme" if sudoku else "Maze-Hard",
        setting=setting,
        score=score,
        metric=("Exact board · fully solved rate" if sudoku else
                "Fully solved rate. Separate shortest-path score · Not reported."),
        params="2M",
        train=("1,000 puzzles with 1,000 augmentations each." if sudoku else "1,000 mazes without augmentation."),
        schedule=(f"10,000 epochs, batch {272 if sudoku else 64}. Each training example runs up to 16 rounds with a {5 if sudoku else 10}% stop chance per round. "
                  "Runtime and hardware · Not reported. Official code assumes one A100."),
        test="422,786 test puzzles, 9 × 9." if sudoku else "1,000 test mazes, 30 × 30.",
        inference=(f"One trajectory, {steps} outer steps. Official code applies the shared block 3 × {cycles} times "
                   f"per step, giving {steps * 3 * cycles:,} inner updates."),
        caveat=caveat,
        source="Symbol-Equivariant Recurrent Reasoning Models",
        url="https://arxiv.org/html/2603.02193v1",
        locator=("§§3, 3.1 · Tables 1, 2 and A2" if sudoku else "§§3, 3.3 · Tables 3, A4 and A7"),
        links={"Official training commands": "https://github.com/ml-jku/SE-RRM#experiments",
               "Official inner loop": "https://github.com/ml-jku/SE-RRM/blob/main/models/recursive_reasoning/trm_equi.py#L282-L294"},
    )


def _looped(task, candidates):
    sudoku = task == "Sudoku"
    steps, inner = (128, 6) if sudoku else (32, 4)
    score, spread = {
        ("Sudoku", 1): ("97.9%", "0.4"), ("Sudoku", 5): ("99.3%", "0.2"),
        ("Maze", 1): ("86.7%", "1.1"), ("Maze", 5): ("86.9%", "1.5"),
    }[task, candidates]
    return dict(
        id=f"looped-flows-{task.lower()}-{candidates}",
        model="Looped flows",
        task=task,
        dataset="Sudoku-Extreme" if sudoku else "Maze-Hard",
        setting="Single trajectory" if candidates == 1 else "Five trajectories · best Q",
        score=score,
        metric="Exact solution accuracy" if sudoku else "Solution accuracy under the TRM protocol",
        params="5.30M" if sudoku else "About 7M",
        train=("1,000 puzzles. Later noisy inputs can reuse predictions." if sudoku else
               "TRM preprocessing. Training count · Not reported."),
        schedule=("Up to 16 steps per training trajectory, batch 768. "
                  + ("Cosine learning rate." if sudoku else "Constant learning rate after warmup.")
                  + " Typical runs took 1–5 hours on a mixed NVIDIA cluster. Epochs and GPU per run · Not reported."),
        test="Test split under the TRM protocol. Table 1 sample count · Not reported.",
        inference=(f"{candidates} × {steps} denoising steps. Each repeats {inner} internal updates and one answer update three times. "
                   + ("Return the final grid." if candidates == 1 else "Choose the highest predicted success score across five grids.")),
        caveat=f"Three seeds, reported spread ±{spread} points. Given cells stay fixed.",
        source="Thinking with Looped Flows",
        url="https://arxiv.org/abs/2609.11801",
        locator="arXiv v1 · Table 1, §5.1 · Algorithm 2, Table 6 and Appendices A, D, E.1",
        links={"Score table": "https://arxiv.org/pdf/2609.11801#page=7",
               "Protocol": "https://arxiv.org/pdf/2609.11801#page=16"},
    )


def papers():
    """Keep distinct training summaries, inference budgets and selection policies separate."""
    return [
        _frm("Sudoku", False), _frm("Sudoku", True),
        _frm("Maze", False), _frm("Maze", True),
        _serrm("Sudoku", 16, "93.73%"), _serrm("Sudoku", 128, "98.84%"),
        _serrm("Maze", 16, "88.8%"),
        _looped("Sudoku", 1), _looped("Sudoku", 5),
        _looped("Maze", 1), _looped("Maze", 5),
    ]
