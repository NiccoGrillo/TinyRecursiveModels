"""Paper results only. The article tables, datasets and scoring rules stay separate."""
_EBR = "Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model"
_FPRM = "Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers"


def _ebr(task, n, segments, score, sd, *, shortest=False, adaptive=False):
    maze = task == "Maze"
    dataset = "Maze-Hard" if maze else "Sudoku-Extreme"
    train = ("1,000 mazes without augmentation. One candidate per training example." if maze else
             "1,000 puzzles with 1,000 transformations each. Training selects between two candidates.")
    schedule = ("50,000 optimizer updates, batch 64, up to six training segments." if maze else
                "60,000 optimizer updates, batch 768, up to four training segments.")
    schedule += " Training uses 7–15 steps at first, then 15–21 per segment. Only the last seven carry gradients."
    schedule += " Three hours per seed including evaluations on one H200. Epoch count not reported."
    test = "1,000 held-out 30 × 30 mazes." if maze else "422,786 held-out 9 × 9 puzzles."
    test += f" Mean across three training seeds. Standard deviation {sd} percentage points."
    selection = ("Score the first attempt." if n == 1 else
                 f"Return the lowest-energy answer among {n} independent attempts.")
    setting = f"{n} start{'s' if n > 1 else ''} · {segments} segments"
    inference = (f"{selection} Each segment makes 21 updates following the learned energy gradient "
                 f"for {segments * 21:,} updates per attempt.")
    early = ""
    if maze:
        table, page = f"D.1 · Pass@{n}", 21
        metric = "Any shortest path" if shortest else "Labeled-path exact match"
        caveat = ("Alternative shortest routes count. The paper does not specify our additional input-preservation check."
                  if shortest else "An equally short path can fail this test. The paper also rescores these same answers by path validity.")
        if not shortest:
            table += " · Table 1 rounds to " + ("87.4%" if n == 1 else "88.3%")
        slug = "path" if shortest else "exact"
    else:
        metric = "Exact match · all 81 digits"
        table, page = f"C.1 · N={n}, column {segments}", 19
        slug = "exact"
        caveat = "The authors generate eight attempts. Only the first counts for this score."
        if n > 1:
            caveat = "Pass@n scores the model’s selected answer. Finding a correct candidate alone earns no credit."
        if segments == 64 and n in (1, 5):
            table += " · Table 1 rounds to " + ("99.4%" if n == 1 else "99.9%")
        if adaptive:
            early = "-adaptive"
            table, page = "C.2 · τ = 0.2, Pass@8", 20
            setting = "8 starts · adaptive stopping"
            inference = (f"{selection} Check the projected gradient every 21 updates. "
                         "Stop below 0.2 or at 64 segments. Mean length was 5.6 segments per attempt.")
            caveat = ("Fixed and adaptive runs both scored 99.92%. Cost fell from 6.60 to 0.61 trillion "
                      "floating-point operations per puzzle. Hardware timing requires a separate measurement.")
    return dict(id=f"ebr-{task.lower()}-{slug}-{n}x{segments}{early}", model="EBR", task=task,
                dataset=dataset, setting=setting, score=score+"%", metric=metric, params="1.8M",
                train=train, schedule=schedule, test=test, inference=inference, caveat=caveat,
                source=_EBR, url="https://arxiv.org/html/2611.08977v1",
                locator=f"Table {table} · §3.3, Appendices A.2–A.4 and C, Tables A.2–A.3",
                links={"Result table": f"https://arxiv.org/pdf/2611.08977#page={page}",
                       "Training tables": "https://arxiv.org/pdf/2611.08977#page=16",
                       "Official code": "https://github.com/wwillchen/ebr"})


def _fprm(task, *, repeat):
    maze = task == "Maze"
    dataset = "Maze-Hard" if maze else "Sudoku-Extreme"
    train = ("1,000 mazes without augmentation." if maze else
             "1,000 base puzzles, each augmented 1,000 times.")
    test = "1,000 held-out 30 × 30 mazes." if maze else "422,786 held-out 9 × 9 puzzles."
    network = "One attempt reuses two layers to update a single internal state."
    if repeat:
        slug, page = "seeds", 27
        score, sd = ("85.9%", "0.9") if maze else ("80.6%", "4.4")
        setting = "Three seeds · faster decay"
        table = "Table 2 · FPRM mean · Appendix H.1"
        schedule = "Three independent fits. Separate epochs, hardware and training times for this table are not reported."
        test += f" Mean across three seeds. Standard deviation {sd} percentage points."
        inference = (f"{network} When progress stalls, multiply step size by 0.99. "
                     "Faster shrinkage can end the run sooner.")
        inference += (" Typical Maze iteration count not reported." if maze else
                      "Reported Sudoku medians range from about 400 to 700 iterations by difficulty.")
        caveat = "The stopping schedule changed. This spread describes the faster setting only."
    else:
        slug, page = "main", 7
        score = "87.0%" if maze else "94.2%"
        setting = "Pass@1 · adaptive stopping"
        hp = 8 if maze else 7
        table = f"Table 1 · FPRM · Appendix I, Table {hp}"
        setup = ("4 × A100 80 GB, Adam-Atan2, batch 768 per official README" if maze else
                 "1 × A100 40 GB, AdamW, batch 768")
        schedule = (f"60,000 epochs, {setup}. Six updates per training window, "
                    f"training iteration cap {24 if maze else 12}. Wall time not reported.")
        decay = "0.996" if maze else "0.997"
        inference = (f"{network} After ten steps without progress, multiply step size by {decay}. "
                     "Stop when relative change drops below 0.1, the step gets too small or 35,000 iterations elapse.")
        caveat = ("35,000 is a ceiling. The paper gives no mean for this run. "
                  "The separate three-seed study changes the stopping schedule.")
    return dict(id=f"fprm-{task.lower()}-{slug}", model="FPRM", task=task, dataset=dataset,
                setting=setting, score=score, params="7M",
                metric="Exact match · labeled path" if maze else "Exact match · all 81 digits",
                train=train, schedule=schedule, test=test, inference=inference, caveat=caveat,
                source=_FPRM, url="https://arxiv.org/html/2606.18206v2",
                locator=f"{table} · §3.1, Algorithms 1–2 and Appendix F",
                links={"Result table": f"https://arxiv.org/pdf/2606.18206#page={page}",
                       "Training details": f"https://arxiv.org/pdf/2606.18206#page={35 if maze else 34}",
                       "Official README": "https://github.com/nilskiKonjIzDunava/fprm#2-train"})


def papers():
    """Each entry is one reported result. A new metric can reuse the same predictions."""
    return [
        _ebr("Maze", 1, 16, "87.37", "1.10"),
        _ebr("Maze", 5, 16, "88.27", "0.32"),
        _ebr("Maze", 1, 16, "94.07", "0.91", shortest=True),
        _ebr("Maze", 5, 16, "94.77", "0.59", shortest=True),
        _ebr("Sudoku", 1, 64, "99.41", "0.12"),
        _ebr("Sudoku", 5, 64, "99.90", "0.06"),
        _ebr("Sudoku", 1, 8, "92.04", "0.43"),
        _ebr("Sudoku", 1, 16, "96.83", "0.35"),
        _ebr("Sudoku", 1, 32, "98.74", "0.21"),
        _ebr("Sudoku", 8, 64, "99.92", "0.05", adaptive=True),
        _fprm("Maze", repeat=False),
        _fprm("Maze", repeat=True),
        _fprm("Sudoku", repeat=False),
        _fprm("Sudoku", repeat=True),
    ]
