"""Render a deterministic work and time comparison from the verified aggregates."""
from pathlib import Path
import json
from statistics import mean

HERE = Path(__file__).parent
SERIES = (("single","Alternating single","#995026"),
          ("repeat","Repeated pair","#325F91"),("add","Two cells once","#00766C"))


def figure(report):
    data = report["policies"]
    timing = report["timing"]
    points = []
    for key,_,color in SERIES:
        times = [d["median"] for k,d in timing.items() if k.split("-")[0]==key]
        points.append((mean(data[key]["work"]),mean(times),data[key]["percent"],color))
    canvas = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="380" viewBox="0 0 950 380">',
              '<title>Final Sudoku exactness by active TRM work and elapsed GPU time</title>',
              '<rect width="950" height="380" fill="white"/>',
              '<g font-family="Helvetica,Arial,sans-serif" fill="#163349" font-size="14">']
    def label(x,y,t,align="middle",size=14):
        canvas.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" font-size="{size}">{t}</text>')
    def line(x,y,u,v):
        canvas.append(f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" stroke="#d3dfe4"/>')
    def axis(k):
        a,b = min(p[k] for p in points),max(p[k] for p in points)
        margin = max((b-a)*.15,.01)
        return a-margin,b+margin
    lo,hi = axis(2)
    for k,title in enumerate(("Active TRM steps per puzzle","Seconds per 1,024 puzzles")):
        x0 = 85+k*468
        left,right = axis(k)
        label(x0+170,26,"Whole grids solved (%)",size=16)
        for q in range(5):
            f = q/4
            x,y = x0+340*f,259-210*f
            line(x0,y,x0+340,y)
            line(x,49,x,259)
            label(x0-10,y+5,f"{lo+(hi-lo)*f:.3f}","end")
            label(x,283,f"{left+(right-left)*f:.3f}")
        label(x0+170,311,title,size=16)
        for point in points:
            x = x0+340*(point[k]-left)/(right-left)
            y = 259-210*(point[2]-lo)/(hi-lo)
            canvas.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{point[3]}" stroke="white"/>')
    for j,(_,name,color) in enumerate(SERIES):
        x = 172+225*j
        canvas.append(f'<circle cx="{x}" cy="351" r="6" fill="{color}"/>')
        label(x+12,356,name,"start",15)
    return "\n".join(canvas+["</g></svg>",""])


if __name__=="__main__":
    (HERE/"performance.svg").write_text(figure(json.loads((HERE/"evidence/report.json").read_text())))
