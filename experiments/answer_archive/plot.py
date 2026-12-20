"""Generate the deployment curve from budget_report.json using the standard library."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

INK = "#13344a"
MUTED = "#496574"
GRID = "#d5e0e5"
DEPTH = {42:"#98480d",84:"#03766b",168:"#305ab1"}


def chart(report):
    rows = list(report["main"]["rows"].values())
    if len(rows)!=9 or report["main"]["layouts"]!=16384:
        raise ValueError("use the full primary curve")
    methods = ["energy","private"]
    accuracies = [r["strict"][m]["pct"] for r in rows for m in methods]
    durations = [mean(r["timing_ms"][m]) for r in rows for m in methods]
    lower = math.floor(min(accuracies)-.35)
    upper = min(100,math.ceil(max(accuracies)+.35))
    step = max(1,math.ceil((upper-lower)/6))
    lower = upper-step*math.ceil((upper-lower)/step)
    times = [n for i in range(-2,6) for n in (10**i,2*10**i,5*10**i)
             if min(durations)*.9<=n<=max(durations)*1.1]
    result = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="856" viewBox="0 0 1120 856" role="img">',
              '<title>How much does an earlier answer buy?</title>',
              '<desc>Strict shortest route success versus descents and measured milliseconds for the ordinary energy archive and independent learned reader.</desc>',
              '<rect width="1120" height="856" fill="#ffffff"/>',
              '<g font-family="Helvetica,Arial,sans-serif">']
    def label(x,y,t,size=15,color=INK,anchor="start",weight="400"):
        result.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')
    def line(x1,y1,x2,y2,stroke=GRID,width=1):
        result.append(f'<path d="M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}" stroke="{stroke}" stroke-width="{width}" fill="none"/>')
    def dot(x,y,c,depth):
        if depth==42:
            shape = f'circle cx="{x:.1f}" cy="{y:.1f}" r="5.6"'
        elif depth==84:
            shape = f'rect x="{x-5.2:.1f}" y="{y-5.2:.1f}" width="10.4" height="10.4"'
        else:
            shape = f'path d="M{x:.1f},{y-7:.1f} l7,7 l-7,7 l-7,-7 Z"'
        result.append(f'<{shape} fill="{c}" stroke="white" stroke-width="1.3"/>')
    label(42,40,"How much does an earlier answer buy?",28,weight="700")
    label(42,68,"Strict success on 16,384 mazes, averaged across two solver fits. Each line connects two, four and eight starts.",16,MUTED)
    for i,(depth,color) in enumerate(DEPTH.items()):
        xx = 51+244*i
        line(xx,101,xx+40,101,color,3)
        dot(xx+20,101,color,depth)
        label(xx+52,106,f"{depth} steps per start",16,color,weight="600")
    for r,method in enumerate(methods):
        top=172+322*r
        title = "Lowest energy among available answers" if r==0 else "Individual learned reader on those same answers"
        label(42,top-28,title,19,weight="700")
        for col in (0,1):
            left=88+538*col
            w,h=445,200
            ticks=times if col else [84,168,336,672,1344]
            low,high=(min(durations)*.88,max(durations)*1.12) if col else (75,1510)
            def x(value):
                return left+w*math.log(value/low)/math.log(high/low)
            def y(value):
                return top+h*(upper-value)/(upper-lower)
            for v in range(lower,upper+1,step):
                line(left,y(v),left+w,y(v))
                label(left-12,y(v)+5,f"{v}%",14,MUTED,"end")
            for v in ticks:
                line(x(v),top+h,x(v),top+h+5,INK)
                label(x(v),top+h+23,f"{v:g}",14,MUTED,"middle")
            label(left+w/2,top+h+48,"Milliseconds per maze" if col else "Total solver descents",16,INK,"middle","600")
            for depth,color in DEPTH.items():
                points = []
                for item in sorted((p for p in rows if p["depth"]==depth),key=lambda p:p["width"]):
                    cost=mean(item["timing_ms"][method]) if col else item["descents"]
                    points.append((x(cost),y(item["strict"][method]["pct"])))
                for a,b in zip(points,points[1:]):
                    line(*a,*b,color,2.5)
                for pos in points:
                    dot(*pos,color,depth)
    line(42,766,1074,766)
    label(42,793,"Costs use logarithmic axes. Both policies read complete guesses at 42, 84 and 168 steps whenever reached.",15,MUTED)
    label(42,818,"GH200, batch 16. Timings include solver, decoding and selection on development inputs. Test accuracy uses nested starts.",15,MUTED)
    result.append("</g></svg>")
    return "\n".join(result)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    args.dest.write_text(chart(json.loads(args.source.read_text())))
