"""Generate the notebook's paired resource plots from verified summary numbers."""
import json
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE.parents[1]/"docs/parallel_hypotheses/deadline-plot.tex"
LINES = (("packed","Paired","ink","square*"),("dense","Single","teal!85!black","triangle*"),
         ("stream","Serial","black!50","diamond*"),("wide","Wide GAR","orange!85!black","*"),
         ("gar","Sequential or pooled GAR","red!75!black","x"))
WORK = {"packed":"pair","dense":"single","stream":"serial","gar":"pooled"}


def series(rows,x,y,color,mark,connect):
    pts = " ".join("(%0.3f,%0.4f)"%(a[x],a[y]) for a in rows)
    spec = "semithick" if connect else "only marks"
    return (r"\addplot[%s,%s,mark=%s,mark size=2.1pt,mark options={solid,fill=%s}] "
            r"coordinates {%s};")%(color,spec,mark,color,pts)


def figure(data):
    lines = [r"\begin{center}\small"]
    for clock in (True,False):
        label = "Deadline per 64 (ms)" if clock else "Charged steps per original"
        lines.extend([r"\begin{tikzpicture}",
            r"\begin{axis}[width=.485\linewidth,height=5.1cm,enlarge x limits=.1,enlarge y limits=.14,"
            r"tick label style={font=\scriptsize},scaled ticks=false,ylabel={Exact (\%)},"
            r"ymajorgrids=true,grid style={black!9},axis line style={black!40},"
            r"xlabel style={font=\scriptsize},ylabel style={font=\scriptsize},"
            r"xticklabel style={/pgf/number format/1000 sep={}},xlabel={"+label+"},",
            r"xtick={800,1200,1600,2000}]" if clock else "]"])
        for arm,_,color,mark in LINES:
            if clock:
                observations = [dict(report["metrics"][arm],deadline=int(d))
                                for d,report in data["clock"].items()]
            elif arm in WORK:
                observations = [data["work"]["metrics"][WORK[arm]]]
            else:
                continue
            lines.append(series(observations,"deadline" if clock else "mean_work","percent",color,mark,clock))
        if not clock:
            lines.append(series([data["work"]["metrics"]["native"]],"mean_work","percent","violet","star",False))
        lines.extend([r"\end{axis}",r"\end{tikzpicture}%"])
    lines.append(r"\par\footnotesize")
    for _,label,color,mark in (*LINES,("native","Native","violet","star")):
        lines.append(r"\tikz[baseline=-.5ex]\draw[%s,thick] plot[mark=%s,mark size=2pt] coordinates {(0,0)}; %s\enspace"%(color,mark,label))
    lines.append(r"\end{center}")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    TARGET.write_text(figure(json.loads((HERE/"evidence/report.json").read_text())))
