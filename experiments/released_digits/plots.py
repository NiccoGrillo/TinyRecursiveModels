"""Rebuild the two learning and decision curves from the frozen report."""
import json
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE.parents[1]/"docs/parallel_hypotheses/digits-plot.tex"
LINES = (("joint", "Joint", "ink", "square*"), ("parent", "Parent", "orange!85!black", "triangle*"),
         ("impact", "Magnitude", "teal!85!black", "*"))


def figure(data):
    lines = [r"\begin{center}\small"]
    for fit in (True,False):
        lines.extend([r"\begin{tikzpicture}",
            r"\begin{axis}[width=.48\linewidth,height=5.1cm,enlarge x limits=.08,enlarge y limits=.13,"
            r"tick label style={font=\scriptsize},scaled ticks=false,"
            r"ymajorgrids=true,grid style={black!10},axis line style={black!40},"
            r"xlabel style={font=\scriptsize},ylabel style={font=\scriptsize},",
            r"xlabel={Epoch},ylabel={Calibration error $\times 10^3$},xtick={1,5,10,15,20}]"
            if fit else r"xlabel={Extra step allowance},ylabel={Exact (\%)},xtick={4,12,20}]"])
        for arm,_,color,mark in reversed(LINES):
            if fit:
                pts = enumerate([1000*x for x in data["meta"]["fit"][arm]["curve"]],1)
            else:
                counts = data["policies"][arm]["exact"]
                pts = zip((4,12,20),[100*sum(c)/len(c)/data["n"] for c in zip(*counts)])
            style = f"{color},semithick,mark={mark},mark size=1.2pt"
            coords = " ".join("(%d,%.5f)"%(x,y) for x,y in pts)
            lines.append(r"\addplot["+style+r"] coordinates {"+coords+"};")
        lines.extend([r"\end{axis}",r"\end{tikzpicture}%"])
    lines.append(r"\par\footnotesize")
    for _,label,color,mark in LINES:
        lines.append(r"\tikz[baseline=-.5ex]\draw[%s,thick] plot[mark=%s,mark size=2pt] coordinates {(0,0)}; %s\enspace"%(color,mark,label))
    lines.append(r"\end{center}")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    TARGET.write_text(figure(json.loads((HERE/"evidence/learned-report.json").read_text())))
