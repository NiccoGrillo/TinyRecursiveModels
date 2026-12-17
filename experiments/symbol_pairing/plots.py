"""Generate article figures from verified aggregate results."""
import json
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE.parents[1]/"docs/parallel_hypotheses/symbol-plot.tex"
LINES = (("original","joint","Unrestricted, joint","ink","square*"),
         ("shared","joint","Shared, joint","teal!85!black","triangle*"),
         ("shared","parent","Shared, parent","orange!85!black","*"))


def figure(data):
    lines = [r"\begin{center}\small"]
    for fit in (True,False):
        lines.extend([r"\begin{tikzpicture}",
            r"\begin{axis}[width=.48\linewidth,height=5.1cm,enlarge x limits=.08,enlarge y limits=.13,"
            r"tick label style={font=\scriptsize},scaled ticks=false,"
            r"ymajorgrids=true,grid style={black!10},axis line style={black!40},"
            r"xlabel style={font=\scriptsize},ylabel style={font=\scriptsize},",
            r"xlabel={Epoch},ylabel={Calibration log loss},ymode=log,log ticks with fixed point,"
            r"ytick={0.25,0.5,1,2,4,8,16},xtick={1,4,8,12,16,20,24}]"
            if fit else r"xlabel={Extra step allowance},ylabel={Gain over a coin (pp)},xtick={4,12,20}]"])
        for fam,arm,_,color,mark in LINES:
            if fit:
                key = "train" if fam=="original" else "extension"
                pts = enumerate(data[key][arm]["error"],1)
            else:
                pts = zip((4,12,20),data[fam]["arms"][arm]["by_horizon"])
            style = f"{color},semithick,mark={mark},mark size=1.2pt"
            coords = " ".join("(%d,%.5f)"%(x,y) for x,y in pts)
            lines.append(r"\addplot["+style+r"] coordinates {"+coords+"};")
        lines.extend([r"\end{axis}",r"\end{tikzpicture}%"])
    lines.append(r"\par\footnotesize")
    for _,_,label,color,mark in LINES:
        lines.append(r"\tikz[baseline=-.5ex]\draw[%s,thick] plot[mark=%s,mark size=2pt] coordinates {(0,0)}; %s\enspace"%(color,mark,label))
    lines.append(r"\end{center}")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    TARGET.write_text(figure(json.loads((HERE/"evidence/report.json").read_text())))
