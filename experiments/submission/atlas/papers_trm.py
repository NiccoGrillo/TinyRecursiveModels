"""Published benchmarks. The linked implementation notes qualify the paper protocols."""
_TRM = "https://github.com/SamsungSAILMontreal/TinyRecursiveModels"
_HRM = "https://github.com/sapientinc/HRM"


def _trm(task, attention, score, params):
    maze = task == "Maze"
    model = "TRM-Att" if attention else "TRM-MLP"
    links = {
        "Official training commands": _TRM + "#experiments",
        "Epoch sampling": _TRM + "/blob/main/puzzle_dataset.py#L207-L228",
        "Training steps": _TRM + "/blob/main/pretrain.py#L219",
        "Test loop": _TRM + "/blob/main/models/recursive_reasoning/trm.py#L188-L198",
        "Stopping rule": _TRM + "/blob/main/models/recursive_reasoning/trm.py#L243-L257",
        "Exact scoring": _TRM + "/blob/main/models/losses.py#L60-L74",
    }
    if maze:
        caveat = ("The official attention command uses 50,000 epochs and four latent updates per "
                  "cycle. The paper gives six. The exact run command for this score is not reported. "
                  "A different shortest route can miss the reference.")
    else:
        caveat = ("The official README uses 50,000 epochs. Its approximate reproduction "
                  "target is separate from the published score. The two variants share the same test set.")
    return dict(
        id=f"{model.lower()}-{task.lower()}", model=model, task=task,
        dataset="Maze-Hard" if maze else "Sudoku-Extreme",
        setting=("Self-attention learns which positions to read." if attention else
                 "A feed-forward network mixes positions on a fixed grid."),
        score=score,
        metric=("Test accuracy. Official code scores an exact match to the labeled route." if maze else
                "Exact accuracy across the entire solved grid."),
        params=params,
        train=("1,000 mazes with eight rotations and reflections per maze." if maze else
               "1,000 puzzles with 1,000 rule-preserving shuffles apiece."),
        schedule=("Paper protocol · 60,000 epochs, AdamW, batch 768. The public loader samples one variant "
                  "per original per epoch. That would give about 78,125 batches (60,000 × 1,000 ÷ 768), "
                  "before dropping partial batches. This is an estimate from the code. " +
                  ("Four L40S GPUs, under 24 hours." if maze else
                   "One L40S GPU, typically under 36 hours.")),
        test=("1,000 held-out 30 × 30 mazes. Shortest path length above 110." if maze else
              "About 423,000 held-out 9 × 9 puzzles."),
        inference=("One evolving answer. The paper specifies 16 rounds, each with three cycles. "
                   "Each cycle reuses one two-layer network for six working-state updates and one "
                   "answer update. That gives 336 network calls at full depth. The code returns one grid."),
        caveat=caveat,
        source="Less is More: Recursive Reasoning with Tiny Networks",
        url="https://arxiv.org/pdf/2510.04871v1#page=8",
        locator=("Table 4 and its parameter footnote, p. 8. Figure 3, §4.5, §5 and "
                 "the training setup on p. 11. The repository links describe the public implementation."),
        links=links,
    )


def _hrm(task):
    maze = task == "Maze"
    return dict(
        id=f"hrm-{task.lower()}", model="HRM", task=task,
        dataset="Maze-Hard" if maze else "Sudoku-Extreme",
        setting="Small-sample training from scratch with a fast module and a slow module.",
        score="74.5%" if maze else "55.0%",
        metric=("Reported Maze accuracy. The paper describes a valid shortest route. "
                "The official code scores agreement with one labeled route." if maze else
                "Puzzle accuracy. The official code checks every labeled cell."),
        params="≈27M",
        train=("1,000 mazes. No augmentation." if maze else
               "1,000 training puzzles. Shuffle row bands and relabel digits."),
        schedule=("Epochs, runtime and hardware · Not reported in the paper. The official README example "
                  "uses 20,000 epochs on eight GPUs, " + ("about one hour." if maze else "about ten minutes.")),
        test=("1,000 held-out 30 × 30 mazes. Shortest path length above 110." if maze else
              "9 × 9 puzzles from a disjoint 10% split. Exact test count in HRM · Not reported. "
              "TRM §5 describes this benchmark as about 423,000 test puzzles."),
        inference=("One run returns one grid. Official code uses 16 rounds of two cycles each. "
                   "A cycle calls the fast module twice and the slow one once. "
                   "That gives 96 calls to four-layer modules in sequence."),
        caveat=("The Figure 1 score is unchanged from v1 to v4. " +
                ("The distinction between exact and shortest-route scoring remains. Avoid treating "
                 "this as a score for accepting any shortest route." if maze else
                 "The near-perfect results in the full-data analysis used 3,831,994 training puzzles.")),
        source="Hierarchical Reasoning Model",
        url="https://arxiv.org/abs/2506.21734v4",
        locator="Figure 1, p. 1. Architecture in §2. Data and evaluation in §§3.1–3.2, pp. 10–12.",
        links={
            "Original v1": "https://arxiv.org/pdf/2506.21734v1#page=1",
            "Revised v4": "https://arxiv.org/html/2506.21734v4",
            "Official training commands": _HRM + "#small-sample-1k",
            "Loop settings": _HRM + "/blob/main/config/arch/hrm_v1.yaml",
            "Test loop": _HRM + "/blob/main/models/hrm/hrm_act_v1.py#L173-L185",
            "Stopping rule": _HRM + "/blob/main/models/hrm/hrm_act_v1.py#L233-L241",
            "Exact scoring": _HRM + "/blob/main/models/losses.py#L56-L70",
            **({} if maze else {"TRM test size": "https://arxiv.org/pdf/2510.04871v1#page=8"}),
        },
    )


def papers():
    """Each Figure 1 HRM result is counted once, including when cited in TRM Table 4."""
    return [
        _trm("Maze", True, "85.3%", "7M"),
        _trm("Maze", False, "0.0%", "19M"),
        _hrm("Maze"),
        _trm("Sudoku", False, "87.4%", "5M"),
        _trm("Sudoku", True, "74.7%", "7M"),
        _hrm("Sudoku"),
    ]
