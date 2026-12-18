"""Display per-policy work and latency, including the shared-prefix runs."""
import json
from pathlib import Path

HERE = Path(__file__).parent
SERIES = (
    ("current","Reference","#214965"),
    ("ordinary","+4 ordinary","#747C96"),
    ("next","+1 scheduled pair or block","#a76320"),
    ("exchange","Late repair","#a13f43"),
    ("parent","Late parent-only repair","#8960a1"),
    ("pooled","Learned clues","#00756b"),
)


def points(summary,proof):
    for key,label,color in SERIES:
        if key in ("current","pooled"):
            # These two policies run end to end independently. Plot seed 17 for
            # each learned policy so its accuracy and timing refer to one fit.
            exact = proof["correct"][key][0]
            timing = proof["timing"]["policies"]["current" if key=="current" else "pooled-17"]
        else:
            exact = summary["application"]["answers"][key]["count"][0]
            timing = summary["timing"][key]
        yield timing["paid_macs"]/49152/1.e9,timing["ms_per_wave"]/1000,100*exact/49152,label,color


def figure(summary,proof):
    return scatter(list(points(summary,proof)),
                   "Learned policies use seed 17. Reference and learned clues were timed independently.",
                   "Other times add the measured intervention to the same live prefix. Overlapping rings indicate similar scores.")


def replication(summary):
    names = (("current","Original search","#153d56"),("parent-17","Guide step 10","#9b460e"),
             ("omit-17","Guide 10, skip first pair","#7c609a"),("double-17","Guide steps 6 and 10","#00756b"))
    data = []
    for key,label,color in names:
        t = summary["timing"][key]
        wins = summary["policies"][key.split("-")[0]]["exact"][0]
        data.append((t["paid_macs"]/49152/1.e9,t["ms_per_wave"]/1000,100*wins/49152,label,color))
    return scatter(data,"Replication on 49,152 further originals. The same seed (17) supplies both time and accuracy.",
                   "Each policy ran independently on each wave. Work includes the auxiliary network and padded computation.")


def scatter(data,note,foot):
    canvas = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="475" viewBox="0 0 1000 475">',
              '<title>Final Sudoku accuracy by matrix work and time, seed 17</title>',
              '<rect width="1000" height="475" fill="#ffffff"/>',
              '<g font-family="Helvetica,Arial,sans-serif" fill="#163349" font-size="14">']
    def label(x,y,t,align="middle",size=14):
        canvas.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" font-size="{size}">{t}</text>')
    def line(x,y,u,v):
        canvas.append(f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" stroke="#d3dfe4"/>')
    def axis(k):
        a,b = min(p[k] for p in data),max(p[k] for p in data)
        pad = max((b-a)*.15,.005)
        return a-pad,b+pad
    lo,hi = axis(2)
    for k,title in enumerate(("Billion matrix MACs per puzzle, including padding","Seconds per 1,024 puzzles, mean over 48 waves")):
        x0 = 85+k*488
        left,right = axis(k)
        label(x0+180,28,"Whole grids solved (%)",size=16)
        for q in range(5):
            f = q/4
            x,y = x0+360*f,270-216*f
            line(x0,y,x0+360,y)
            line(x,54,x,270)
            label(x0-10,y+5,f"{lo+(hi-lo)*f:.3f}","end")
            label(x,294,f"{left+(right-left)*f:.3f}")
        label(x0+180,323,title,size=15)
        for j,point in enumerate(data):
            x = x0+360*(point[k]-left)/(right-left)
            y = 270-216*(point[2]-lo)/(hi-lo)
            # Rings keep coinciding policies visible.
            radius = (10,7,5,7,4,6)[j]
            canvas.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="none" stroke="{point[4]}" stroke-width="2.7"/>')
    for j,(_,_,_,name,color) in enumerate(data):
        x,y = (155+394*(j%2),361+30*(j//2)) if len(data)==4 else (112+288*(j%3),361+30*(j//3))
        canvas.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        label(x+12,y+5,name,"start",15)
    label(500,429,note,size=14)
    label(500,451,foot,size=14)
    return "\n".join(canvas+["</g></svg>",""])


def controls(c):
    """Align the paired contrast and its interval with the independent timing."""
    order = [("current","Previous search"),("change","Mean prediction"),("map8","Position statistics"),
             ("single","One guided copy"),("cache","Reuse first estimate"),
             ("repeat","Latest, duplicated"),("power","Latest, two views"),
             ("double","Three snapshots")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="510" viewBox="0 0 1060 510">',
           '<title>What do three snapshots and two copies add on 32,768 puzzles?</title>',
           '<rect width="1060" height="510" fill="#ffffff"/>',
           '<g font-family="Helvetica,Arial,sans-serif" fill="#163349" font-size="15">']
    def text(x,y,value,anchor="middle",weight="400",size=15):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}">{value}</text>')
    def pos(v):
        return round(373+v*136,2)
    text(28,32,"What did two guided copies and three snapshots add?", "start","700",21)
    text(28,60,"32,768 fresh Sudoku puzzles   /   Accuracy averages three fits   /   Timing and matrix work use seed 17","start")
    text(28,103,"Policy","start","700")
    text(273,103,"Solved","middle","700")
    text(530,103,"Three snapshots minus this policy, points","middle","700")
    text(840,103,"Seconds / 1,024","middle","700")
    text(977,103,"GMACs / grid","middle","700")
    for j in range(8):
        if j%2==1:
            color = "#e3f3ef" if j==7 else "#f3f7f8"
            svg.append(f'<rect x="22" y="{112+j*36}" width="1016" height="36" rx="3" fill="{color}"/>')
    for v in (0,.5,1,1.5,2,2.5):
        d = "#9caeb9" if v==0 else "#d7e1e3"
        svg.append(f'<path d="M{pos(v)} 112 V400" stroke="{d}"/>')
        text(pos(v),421,f"{v:g}")
    for j,(k,label) in enumerate(order):
        y = 136+j*36
        b = "700" if k=="double" else "400"
        text(32,y,label,"start",b)
        pct = 100*sum(c["exact"][k])/(3*32768)
        text(273,y,f"{pct:.2f}%","middle",b)
        t = c["timing"].get(k) or c["timing"][k+"-17"]
        text(840,y,format(t["ms_per_wave"]/1000,".3f"),"middle",b)
        text(977,y,format(t["paid_macs"]/32768/1.e9,".2f"),"middle",b)
        if k=="double":
            text(399,y,"Reference for these differences","start",b)
            continue
        v = c["comparisons"]["double/"+k]
        x = pos(v["pp"])
        left,right = map(pos,v["ci"])
        color = "#126f66" if v["positive"] else "#a15715"
        svg.append(f'<path d="M{left} {y-5} H{right}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<circle cx="{x}" cy="{y-5}" r="5" fill="{color}"/>')
        text(right+10,y,f"{v['pp']:+.3f}","start",b,14)
    text(28,459,"Dots show extra whole-grid accuracy in percentage points. Bars are 95% paired intervals over 32 waves.","start")
    text(28,484,"The amber interval crosses zero. Work includes padding and the reader. One GMAC is one billion multiply-accumulates.","start",size=14)
    return "\n".join(svg+["</g></svg>",""])


if __name__=="__main__":
    def load(name):
        return json.loads((HERE/"evidence"/name).read_text())
    (HERE/"performance.svg").write_text(figure(load("report.json"),load("steering.json")))
    (HERE/"replication.svg").write_text(replication(load("replication.json")))
    (HERE/"controls.svg").write_text(controls(load("controls.json")))
