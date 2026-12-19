"""Reproducible, dependency-free graphics from the archived report."""
import json
from pathlib import Path
from html import escape

HERE = Path(__file__).parent
N = 81920
INK = "#14394e"
SOFT = "#506a7b"
GREEN = "#007365"
ORANGE = "#af4c23"
RIVALS = (
    ("frozen","Unchanged second trial"),
    ("guesses","Guesses only"),
    ("proxy","Guesses and two synthetic views"),
    ("first","Only A’s response"),
    ("second","Only B’s response"),
    ("winner","Select one response"),
    ("mean","Average responses"),
    ("range","Higher and lower value per digit"),
    ("unbound","Random assignment during fitting"),
    ("crossed","Swap responses after fitting"),
    ("late","Combine only at the end"),
    ("avoid","Forbid repeats"),
    ("rotate","Different proposer for B"),
    ("serial","Skip B when A suffices"),
)
TIMED = (
    ("frozen","Unchanged second trial",INK),
    ("paired-101","Paired responses",GREEN),
    ("guesses-101","Guesses only","#8857a2"),
    ("rotate","Different proposer for B",ORANGE),
    ("serial","Skip B when A suffices","#2277ac"),
)


class Figure:
    def __init__(self,title,height):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}">',
            f'<title>{escape(title)}</title>',
            f'<rect width="1060" height="{height}" fill="white"/>',
            '<g font-family="Helvetica,Arial,sans-serif">',
        ]
        self.text(26,35,title,22,bold=True)

    def text(self,x,y,label,size=15,anchor="start",bold=False,color=INK):
        weight = 700 if bold else 400
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def line(self,x,y,xx,yy,color="#d8e2e7",width=1):
        self.items.append(f'<path d="M{x:.2f} {y:.2f} L{xx:.2f} {yy:.2f}" stroke="{color}" stroke-width="{width}"/>')

    def point(self,x,y,r,color,fill="none"):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="2.5"/>')

    def stripe(self,y,h,color):
        self.items.append(f'<rect x="22" y="{y}" width="1016" height="{h}" rx="3" fill="{color}"/>')

    def render(self):
        return "\n".join(self.items+["</g></svg>",""])


def differences(report):
    f = Figure("What did the paired responses add to the final solve rate?",700)
    accuracy = 100*sum(report["policies"]["paired"]["final"])/(3*N)
    f.text(26,64,f"Paired reader {accuracy:.3f}%    /    81,920 fresh Sudoku puzzles    /    Average of three fits    /    First three rows are primary",color=SOFT)
    f.text(30,104,"Comparison policy",bold=True)
    f.text(370,104,"Solved",anchor="middle",bold=True)
    f.text(607,104,"Paired reader minus rival, points",anchor="middle",bold=True)
    f.text(912,104,"Difference and 95% interval",anchor="middle",bold=True)
    f.stripe(116,102,"#e8f4f0")
    for j in range(3,len(RIVALS),2):
        f.stripe(116+j*34,34,"#f2f6f8")
    rows = report["comparisons"]
    extreme = max(abs(v) for row in rows.values() for v in row["final"]["ci"])
    scale = next(v for v in (.05,.1,.15,.2,.3,.4,.5,.75,1,1.5,2,3,5,10) if v>=extreme)
    def x(v):
        return 607+156*v/scale
    for tick in (-scale,-scale/2,0,scale/2,scale):
        f.line(x(tick),116,x(tick),592,SOFT if tick==0 else "#d7dfe3")
        f.text(x(tick),614,f"{tick:g}",14,"middle",color=SOFT)
    for i,(k,label) in enumerate(RIVALS):
        row = rows[k]["final"]
        y = 138+34*i
        f.text(30,y,label,bold=i<3)
        f.text(370,y,f'{100*sum(report["policies"][k]["final"])/(3*N):.3f}%',anchor="middle")
        color = GREEN if row["positive"] else ORANGE if row["negative"] else SOFT
        l,r = row["ci"]
        f.line(x(l),y-5,x(r),y-5,color,3)
        f.point(x(row["pp"]),y-5,4,color,color)
        f.text(913,y,f'{row["pp"]:+.3f}   [{l:+.3f}, {r:+.3f}]',15,"middle",i<3,color)
    f.text(26,652,"Positive differences favor the paired reader. Intervals use 10,000 paired resamples of 80 waves.",color=SOFT)
    f.text(26,676,"Green requires a positive lower bound and gains in every fit. Orange applies the same test to a loss.",color=SOFT)
    return f.render()


def performance(report):
    f = Figure("Whole grids solved at measured cost",555)
    f.text(26,63,"Standalone runs on one GH200    /    80 waves of 1,024 puzzles    /    Original reader seed 17 and new reader seed 101",color=SOFT)
    data = []
    for k,label,color in TIMED:
        d = report["timing"][k]
        assert d["waves"]==80
        data.append((d["paid_macs"]/N/1.e9,d["ms"]/1000,d["exact"]*100/N,label,color))

    def limits(axis):
        a,b = min(v[axis] for v in data),max(v[axis] for v in data)
        pad = max(.13*(b-a),.003)
        return a-pad,b+pad

    low,high = limits(2)
    for k,caption in enumerate(("Billion matrix multiply-accumulates per puzzle","Seconds per 1,024 puzzles")):
        x0 = 96+521*k
        left,right = limits(k)
        f.text(x0,98,"Whole grids solved (%)",bold=True)
        for t in range(5):
            p = t/4
            x,y = x0+380*p,305-192*p
            f.line(x0,y,x0+380,y)
            f.line(x,113,x,305)
            f.text(x0-10,y+5,f"{low+(high-low)*p:.3f}",14,"end",color=SOFT)
            f.text(x,329,f"{left+(right-left)*p:.3f}",14,"middle",color=SOFT)
        f.text(x0+190,358,caption,15,"middle",True)
        for i,v in enumerate(data):
            x = x0+380*(v[k]-left)/(right-left)
            y = 305-192*(v[2]-low)/(high-low)
            f.point(x,y,(10,6,9,7,5)[i],v[4])
    for i,(gm,sec,exact,label,color) in enumerate(data):
        x = 26+205*i
        f.point(x+7,403,5,color,color)
        f.text(x+20,408,label,14,bold=True,color=color)
        f.text(x,433,f"{exact:.3f}%   /   {gm:.2f}G   /   {sec:.3f}s",14)
    f.line(26,460,1034,460)
    f.text(26,493,"Work includes all reader calls and padding to 64 rows. Time includes dispatch, guesses, scoring and returning the answer.",color=SOFT)
    f.text(26,518,"The same fitted network supplies both accuracy and cost in each point. Overlapping rings indicate similar measurements.",color=SOFT)
    return f.render()


if __name__=="__main__":
    r = json.loads((HERE/"evidence/report.json").read_text())
    for fig in (differences,performance):
        (HERE/(fig.__name__+".svg")).write_text(fig(r))
