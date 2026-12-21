"""Results reported by authors, separate from local measurements."""
from . import papers_trm, papers_ef, papers_flow


def infiloop():
    url="https://arxiv.org/html/2610.11570v1"
    common=dict(model="InfiLoop",source="Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals",url=url)
    sdk=dict(**common,task="Sudoku",dataset="Sudoku-Extreme",params="7M (6.83M in release)",
             metric="Exact solution across all 81 digits.",
             train="1,000 original boards × 1,000 transformed versions. Training uses 12 segments, each with three cycles of six inner calls and one outer call.",
             schedule="AdamW, batch 768. Authors’ release identifies the evaluated weights at step 71,610. Its example training command runs 78,125 steps. Time and GPU count not reported.",
             links={"Authors’ training and inference recipe":"https://github.com/pixeli99/InfiLoop/blob/main/sudoku/README.md",
                    "Released checkpoint":"https://huggingface.co/pengxiang/InfiLoop-Sudoku"})
    return [
        dict(**sdk,id="infiloop-sdk",score="97.9%",setting="Up to 39 depths with a Sudoku checker",
             test="422,786 held-out Sudoku-Extreme puzzles.",
             inference="The authors’ verifier restarts from the initial state for each of 39 depth settings with 12 segments each. Accept the first board that preserves the clues and satisfies rows, columns and boxes. Otherwise keep the last.",
             caveat="The deployed checker knows the rules of Sudoku. It can use multiple independent runs. The authors warn that the public recipe samples training puzzles and augmentations differently and that the standalone evaluation script has yet to be verified on the full test split.",
             locator="Table 1 and §§4.1–4.3. The checkpoint step and stopping procedure come from the authors’ Sudoku README."),
        dict(**sdk,id="infiloop-raw",score="90.9%",setting="Single fixed depth · 1,872 layers",
             test="Fixed subset of Sudoku-Extreme. Figure 3’s matched-depth analysis describes 32,768 puzzles.",
             inference="12 segments × 6 cycles × (12 inner calls + 1 outer call) × 2 layers. Score the final predicted board directly.",
             caveat="A separate depth experiment. Data coverage and inference differ from Table 1, so subtraction cannot isolate the checker’s benefit.",
             locator="§4.4, Figure 3, Appendix D Table 3 and Appendix A, Eq. 6. Authors’ fixed-depth evaluation command."),
        dict(**common,id="infiloop-maze",task="Maze",score="87.4%",params="7M",setting="Complete system",
             dataset="Maze-Hard",metric="Exact sequence agreement with the reference path.",
             train="1,000 unaugmented mazes. Up to 16 training segments, each with three cycles of six inner calls and one outer call.",
             schedule="Peak learning rate 0.0003. The paper does not specify total Maze updates, training time or hardware.",
             test="1,000 held-out 30 × 30 mazes.",
             inference="Table 1 does not specify the number of inference segments, candidates or stopping rule for Maze.",
             caveat="The 16-segment limit describes training. The authors’ 39-depth verification recipe describes Sudoku.",
             locator="Table 1, §§4.1–4.3 and Appendix A.")
    ]


def registry():
    records = papers_trm.papers()+papers_ef.papers()+infiloop()+papers_flow.papers()
    fields = "id model task dataset setting score metric params train schedule test inference caveat source url locator".split()
    if len(set(r["id"] for r in records))!=len(records):
        raise ValueError("Duplicate published comparison ID")
    for r in records:
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in fields):
            raise ValueError(r["id"])
        if r["task"] not in ("Sudoku","Maze") or not r["score"].endswith("%"):
            raise ValueError(r["id"])
        if not all(url.startswith("https://") for url in (r["url"],*r.get("links",{}).values())):
            raise ValueError("Missing or invalid primary source")
    return records
