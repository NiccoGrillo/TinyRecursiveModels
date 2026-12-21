"""Add new studies only after matching the complete set of evaluation receipts."""
from .generation import initial, hints
from .frontier import frontier


def ongoing(root):
    out=[]
    for sid,folder,title,question,change,terms in [
        ("initial","paired_generation","Editing the starting state","Can two earlier attempts guide the initialization of a fresh attempt?","Keep four originals. A transformer reads their probabilities at steps 18, 30 and 42 and changes the starting memories for four new attempts. Compare using two histories, one history or no history.","initial single reader ebr"),
        ("hints","recovery_generator","Temporary hints","Is a temporary adjustment useful while the new attempt can still change course?","Give each new attempt six steps, then let it condition the input for 12 steps or leave it alone. Compare a model with two previous histories against a model that sees only itself.","hints paired private single ebr"),
        ("frontier","allocation_frontier","Depth versus more starts","Who should receive extra steps, and would more short attempts do better?","Use pre-trained forecasts to continue five mazes in each batch of sixteen. Compare with full depth, predicted risk and ordinary width 16 or 18.","gain risk width depth reader")]:
        d=root/"experiments"/folder
        if (d/"evidence/report.json").is_file():
            out.append({"initial":initial,"hints":hints,"frontier":frontier}[sid](root))
        else:
            doc="PLAN.md" if sid=="frontier" else "LOCK.md"
            out.append(dict(id=sid,title=title,date="2026-12-21",task="Maze",metric="strict",n=8192 if sid=="frontier" else 16384,
                primary=[],rows=[],comparisons=[],question=question,change=change,terms=terms.split(),status="Running",
                finding="Evaluation in progress. Waiting for all paired runs before reporting outcomes.",
                training={"initial":"Train the two-source, single-source and no-source variants for 8,000 updates with the solver and reader frozen.",
                          "hints":"Train each of the paired, private and one-source models for 6,000 updates. Give extra weight to failures in the first four attempts.",
                          "frontier":"Reuse the fitted predictors of early errors, rescues and harms. The evaluation fixes the rule for assigning extra work."}[sid],
                protocol="Fresh generated mazes. Keep layouts paired across both solver fits.",
                analysis="Report pending.",caveat="Development results cannot determine the held-out outcome.",
                sources={"Protocol":f"experiments/{folder}/{doc}"}))
    return out
