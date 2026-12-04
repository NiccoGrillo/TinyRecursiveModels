"""Render the recorded FPRM witness probabilities as a standalone vector PDF."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

DOCUMENT = r"""\documentclass[11pt]{article}
\usepackage{fontspec}
\setmainfont{lmroman10-regular.otf}[BoldFont=lmroman10-bold.otf,ItalicFont=lmroman10-italic.otf,BoldItalicFont=lmroman10-bolditalic.otf]
\usepackage{unicode-math}
\setmathfont{latinmodern-math.otf}
\usepackage[paperwidth=177mm,paperheight=70mm,margin=2mm]{geometry}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{early}{HTML}{B65A2D}
\definecolor{late}{HTML}{186C80}
\pagestyle{empty}
\begin{document}\noindent
\begin{tikzpicture}
\pgfplotsset{every axis/.append style={height=60mm,scale only axis=false,ymin=-0.025,ymax=1.025,
ytick={0,.25,.5,.75,1}, axis lines=left, tick align=outside, ticklabel style={font=\small},
label style={font=\small}, grid=major,grid style={gray!16}, legend style={at={(.04,.08)},anchor=south west,
draw=none,fill=white,fill opacity=.9,text opacity=1,font=\small}, xlabel={FPRM iteration}}}
\begin{axis}[name=whole,width=111mm,xmin=1,xmax=282,xtick={1,50,100,150,200,250},ylabel={StableMax probability}]
\addplot[early,thick,no marks] table[x=t,y=old]{curve.dat};\addlegendentry{Initially favored digit}
\addplot[late,thick,no marks] table[x=t,y=new]{curve.dat};\addlegendentry{Correct digit}
\end{axis}
\begin{axis}[at={(whole.south east)},anchor=south west,xshift=9mm,
width=59mm,xmin=263,xmax=277,xtick={264,267,270,273,276},yticklabels={},xlabel={Late switch, enlarged}]
\addplot[early,thick,no marks] table[x=t,y=old]{curve.dat};
\addplot[late,thick,no marks] table[x=t,y=new]{curve.dat};
\end{axis}
\end{tikzpicture}
\end{document}
"""


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    curves=json.load(gzip.open(Path(__file__).with_name("fprm_witness_curves.json.gz")))
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        lines=["t old new"]
        for t,probs in zip(curves["actual_iterations"],curves["stablemax"]):
            lines.append(f'{t} {probs[curves["original_wrong_candidate"]]:.8g} {probs[curves["correct_candidate"]]:.8g}')
        (tmp/"curve.dat").write_text("\n".join(lines)+"\n")
        (tmp/"figure.tex").write_text(DOCUMENT)
        subprocess.run(["tectonic","--only-cached","figure.tex"],cwd=td,check=True)
        shutil.copyfile(tmp/"figure.pdf",args.out)


if __name__=="__main__":
    main()
