"""Display accuracy and independently measured costs, with the original decisions."""
import json
from pathlib import Path
from experiments.consequence_reader.plot import Figure, INK, SOFT, GREEN, ORANGE, N
from experiments.recurrent_repair.plot import scatter

HERE = Path(__file__).parent
ORDER = [
    ("paired","Ordinary pair at work 66"),
    ("base","Prior policy, conditional B"),
    ("live","Same clues on current state"),
    ("proxy","Two synthetic views, saved retry"),
    ("guesses","Guesses only, saved retry"),
    ("reverse","Reverse proposal order"),
    ("rotate","Different frozen proposer"),
    ("unbound","Random response assignment"),
    ("crossed","Swapped responses"),
    ("second","Only B’s response"),
    ("late","Combine at the end"),
    ("plain","Two synthetic views, no retry"),
    ("parallel","Always run first B"),
    ("balanced","Balanced groups, conditional B"),
    ("both","Balanced groups, always B"),
]


def comparison(r):
    f = Figure("Does returning to step ten earn the trial it replaces?",719)
    def pct(k):
        return f'{100*sum(r["summary"][k]["final"])/(3*N):.3f}%'
    f.text(26,64,"Saved state "+pct("keep")+"    /    81,920 fresh originals    /    Three matched fits    /    First two rows are primary",color=SOFT)
    f.text(30,104,"Comparison policy",bold=True)
    f.text(370,104,"Solved",anchor="middle",bold=True)
    f.text(607,104,"Saved state minus rival, points",anchor="middle",bold=True)
    f.text(912,104,"Difference and 95% interval",anchor="middle",bold=True)
    f.stripe(116,66,"#e8f4f0")
    for j in range(3,len(ORDER),2):
        f.stripe(116+j*33,33,"#f2f6f8")
    rows = r["final"]
    limit = max(abs(v) for key,_ in ORDER for v in rows["keep/"+key]["ci"])
    scale = next(v for v in (.05,.1,.15,.2,.3,.4,.5,.75,1,1.5,2,3,5,10) if v>=limit)
    def x(v):
        return 607+156*v/scale
    for tick in (-scale,-scale/2,0,scale/2,scale):
        f.line(x(tick),116,x(tick),611,SOFT if tick==0 else "#d7dfe3")
        f.text(x(tick),634,f"{tick:g}",14,"middle",color=SOFT)
    for i,(k,label) in enumerate(ORDER):
        row = rows["keep/"+k]
        y = 138+33*i
        f.text(30,y,label,bold=i<2)
        f.text(370,y,pct(k),anchor="middle")
        color = GREEN if row["positive"] else ORANGE if row["negative"] else SOFT
        l,h = row["ci"]
        f.line(x(l),y-5,x(h),y-5,color,3)
        f.point(x(row["pp"]),y-5,4,color,color)
        f.text(913,y,f'{row["pp"]:+.3f}   [{l:+.3f}, {h:+.3f}]',15,"middle",i<2,color)
    f.text(26,670,"Positive differences favor the saved proposal. Intervals use 10,000 paired resamples of 80 complete waves.",color=SOFT)
    f.text(26,694,"Green requires a positive lower bound and gains in all three fits. Orange applies the same test to a loss.",color=SOFT)
    return f.render()


def performance(r):
    policies = (("base","Previous policy",INK),("paired-101","Ordinary late pair","#6567a0"),
        ("keep-101","Saved state",GREEN),("live-101","Live state",ORANGE),
        ("proxy-101","Synthetic views","#992d68"),("balanced","Balanced pools","#197fb7"))
    data = []
    for k,label,color in policies:
        t = r["timing"][k]
        data.append((t["paid_macs"]/N/1.e9,t["mean_s"],100*t["correct"]/N,label,color))
    image = scatter(data,"Standalone policies on one GH200 per process. Original reader seed 17 and correction seed 101.",
        "Work includes both networks and padding. Times include scheduling, state copies, selection and returning the answer.")
    return image.replace("mean over 48 waves","mean over 80 waves").replace("seed 17</title>","seed 101</title>")


if __name__=="__main__":
    r = json.loads((HERE/"evidence/report.json").read_text())
    for fig in (comparison,performance):
        (HERE/(fig.__name__+".svg")).write_text(fig(r))
