"""Generate the Sudoku accuracy, memory and work table from archived observations."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from .report import ARMS

HERE = Path(__file__).parent
INK, TEAL, CLAY, QUIET, RULE = '#14394e', '#007568', '#a54828', '#51697a', '#d2dee2'


def figure(report):
    page = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="970" '
            'viewBox="0 0 1160 970" role="img" aria-labelledby="title desc">',
            '<title id="title">Two funded retries</title>',
            '<desc id="desc">Sudoku exact solutions and speed for both funding schedules. '
            'The lower panel shows final paired differences by rival.</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Helvetica,Arial,sans-serif" style="font-variant-numeric:tabular-nums">']

    def label(x,y,s,size=18,color=INK,bold=False,anchor='start'):
        page.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                    f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(s))}</text>')

    def line(x1,y1,x2,y2,c=RULE,w=1):
        page.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" '
                    f'stroke="{c}" stroke-width="{w}"/>')

    label(38,39,'SUDOKU-EXTREME     /     81,920 INTERNAL PUZZLES     /     SAME STEP LIMIT',15,TEAL,True)
    label(38,86,'One proposal, two different starting states',32,INK,True)
    label(38,123,'Every policy tries the stored clues at depth 34. Only the next funded trial changes within each schedule.',18,QUIET)
    for x,s in [(38,'Pools'),(180,'Next trial'),(566,'Exact %'),(763,'GMAC / puzzle'),(925,'s / wave'),(1120,'State MiB')]:
        label(x,170,s,16,QUIET,True,'start' if x<400 else 'end')
    line(38,184,1120,184)
    names = dict(normal='Ordinary at 38', saved='Stored clues at 10',
                 delayed='Ordinary at 34', repeat='Stored clues at 38')
    for i, pool in enumerate(('plain','balanced')):
        for j,k in enumerate(ARMS):
            y = 214+41*(4*i+j)
            color = TEAL if k=='saved' else INK
            arm = pool+'/'+k
            a = report['summary'][arm]
            t = report['timing'][arm+'-101']
            label(38,y,('Original' if not i else 'Balanced') if not j else '',18,QUIET)
            label(180,y,names[k],18,color,k=='saved')
            for x,v,n in [(566,a['percent'],3),(763,t['gmacs'],2),(925,t['seconds_per_wave'],3),
                          (1120,t['max_snapshot_bytes']/2**20,1)]:
                label(x,y,f'{v:.{n}f}',18,color,k=='saved','end')
        line(38,y+14,1120,y+14)
    label(38,560,'Saved depth 10 minus each rival',25,INK,True)
    label(38,592,'Percentage points with paired 95% intervals. The first three comparisons use original pools.',17,QUIET)
    contrasts = [('plain',k) for k in ('normal','delayed','repeat')]+[('balanced','normal')]
    pairs = [report['final'][f'{p}/saved-{p}/{k}'] for p,k in contrasts]
    radius = max(.01,max(abs(x) for pair in pairs for x in pair['ci'])*1.12)
    pos = lambda x: 585+200*x/radius
    for v in [-radius*.8,0,radius*.8]:
        x = pos(v)
        line(x,641,x,820,QUIET if not v else RULE)
        label(round(x,1),632,'0' if not v else f'{v:+.3f}',15,QUIET,False,'middle')
    for i, ((p,k),pair) in enumerate(zip(contrasts,pairs)):
        y = 663+i*44
        lo,hi = pair['ci']
        delta = pair['pp']
        color = TEAL if lo>0 else CLAY if hi<0 else QUIET
        line(pos(lo),y,pos(hi),y,color,3)
        page.append(f'<circle cx="{pos(delta):.2f}" cy="{y}" r="6" fill="{color}"/>')
        label(38,y+6,names[k]+(' • balanced pools' if p=='balanced' else ''),18,INK,i==0)
        label(1120,y+6,f'{delta:+.3f}   [{lo:+.3f}, {hi:+.3f}]',18,color,True,'end')
    line(38,844,1120,844)
    label(38,878,'Accuracy averages three fitted proposal networks. Intervals resample intact waves of 1,024 puzzles.',16,QUIET)
    label(38,907,'Speed, matrix work and maximum saved state use fit 101. GH200, 64 active or padded rows per dispatch.',16,QUIET)
    label(38,936,'The numbers 10, 34 and 38 are original solver depths. All copies count against the same total work limit.',16,QUIET)
    page.append('</g></svg>')
    return '\n'.join(page)+'\n'


if __name__ == '__main__':
    data = json.loads((HERE/'evidence'/'report.json').read_text())
    (HERE/'comparison.svg').write_text(figure(data))
