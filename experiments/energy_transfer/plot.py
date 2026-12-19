"""Plot measured accuracy, time and fixed-generator paired changes in a standalone SVG."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from .report import ARMS

HERE = Path(__file__).parent
INK, TEAL, CLAY, QUIET, RULE = '#14394e', '#007568', '#a54828', '#51697a', '#d2dee2'
ROWS = [('release','Released','Own energy'),
        ('native','Continued','Own energy'),
        ('release_by_plain','Released','Continued energy'),
        ('plain_by_release','Continued','Released energy'),
        ('plain_by_other','Continued','Other fit’s energy'),
        ('release_by_confidence','Released','Confidence'),
        ('plain_by_confidence','Continued','Confidence')]
DIFFS = [('native_minus_release','Generator and scorer updated'),
         ('release_by_plain_minus_release','Only scorer updated'),
         ('plain_by_release_minus_release','Only generator updated'),
         ('native_minus_plain_by_release','Scorer on continued states'),
         ('native_minus_plain_by_other','Own vs other continued fit')]


def figure(report, timing):
    page = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="935" '
            'viewBox="0 0 1160 935" role="img" aria-labelledby="title desc">',
            '<title id="title">Does the improvement transfer with the score?</title>',
            '<desc id="desc">Seven policies and five contrasts. Values are percentages, '
            'percentage points and synchronized time per maze.</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Helvetica,Arial,sans-serif" style="font-variant-numeric:tabular-nums">']

    def label(x,y,s,size=18,color=INK,bold=False,anchor='start'):
        page.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                    f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(s))}</text>')

    def line(x1,y1,x2,y2,c=RULE,w=1):
        page.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" '
                    f'stroke="{c}" stroke-width="{w}"/>')

    strict, exact = report['primary'], report['secondary']['exact']
    label(38,39,'MAZE-HARD     /     25,000 NEW LAYOUTS     /     FIVE STARTS OF 168 STEPS',15,TEAL,True)
    label(38,86,'What changes when only the scorer changes?',32,INK,True)
    label(38,121,'Each scorer sees the same five terminal states from a given generator. It can only choose among them.',18,QUIET)
    for x,s in [(38,'Generator'),(220,'Choice'),(610,'Strict %'),(775,'Exact %'),(950,'ms / maze'),(1120,'Weights¹')]:
        label(x,170,s,16,QUIET,True,'start' if x<300 else 'end')
    line(38,184,1120,184)
    for i, (k,generator,choice) in enumerate(ROWS):
        y = 214+41*i
        color = TEAL if i==1 else INK
        times = [timing['confidence_ms'][g] if s is None else timing['energy_ms'][g][s] for g,s in ARMS[k]]
        weights = 2 if any(g!=s and s is not None for g,s in ARMS[k]) else 1
        label(38,y,generator,18,color,i==1)
        label(220,y,choice,18,color,i==1)
        for x,v in [(610,strict['arms'][k]['percent']),(775,exact['arms'][k]['percent']),
                    (950,sum(times)/len(times)),(1120,weights)]:
            label(x,y,str(v) if x==1120 else f'{v:.2f}',18,color,i==1,'end')
        if i in (1,4,6):
            line(38,y+14,1120,y+14)
    label(38,521,'Change in strict shortest routes',25,INK,True)
    label(38,553,'Percentage points with paired 95% intervals. The first three comparisons use the released solver as reference.',17,QUIET)
    pairs = [strict['comparisons'][k] for k,_ in DIFFS]
    radius = max(.1,max(abs(x) for pair in pairs for x in pair['ci95_pp'])*1.12)
    pos = lambda x: 585+200*x/radius
    for v in [-radius*.8,0,radius*.8]:
        x = pos(v)
        line(x,605,x,809,QUIET if v==0 else RULE)
        label(round(x,1),593,'0' if not v else f'{v:+.2f}',15,QUIET,False,'middle')
    for i, ((key,title),pair) in enumerate(zip(DIFFS,pairs)):
        y = 627+i*42
        lo,hi = pair['ci95_pp']
        delta = pair['delta_pp']
        color = TEAL if lo>0 else CLAY if hi<0 else QUIET
        line(pos(lo),y,pos(hi),y,color,3)
        page.append(f'<circle cx="{pos(delta):.2f}" cy="{y}" r="6" fill="{color}"/>')
        label(38,y+6,title,18,INK,i==0)
        label(1120,y+6,f'{delta:+.3f}   [{lo:+.3f}, {hi:+.3f}]',18,color,True,'end')
    line(38,826,1120,826)
    label(38,858,'¹ Distinct sets of weights per deployment. Two continued training seeds are averaged within layout.',16,QUIET)
    label(38,886,'GH200, batch 20. Measurements include generating answers and choosing one. All policies use 840 descents.',16,QUIET)
    label(38,913,'Strict accepts any shortest route preserving all other cells. Exact also requires matching the reference.',16,QUIET)
    page.append('</g></svg>')
    return '\n'.join(page)+'\n'


if __name__ == '__main__':
    data = HERE/'evidence'
    records = json.loads((data/'report.json').read_text())
    times = json.loads((data/'accounting.json').read_text())['timings']
    (HERE/'comparison.svg').write_text(figure(records, times))
