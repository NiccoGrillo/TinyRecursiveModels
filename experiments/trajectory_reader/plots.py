"""Plot measured performance and paired differences without loading any solver."""
from pathlib import Path
import json
from statistics import mean
from xml.sax.saxutils import escape

from ..alternative_descent.plot_cost import Figure, ticks, scale, signed, INK, TEAL, MUTED

HERE = Path(__file__).resolve().parent
NAMES = {
    'time':'Read eight snapshots', 'last':'Read only the last snapshot', 'blind':'Read only the puzzle',
    'mixed':'Judge five of each', 'serial':'Judge ten continued', 'release':'Judge ten released',
    'serial_energy':'Ten continued by energy', 'release_energy':'Ten released by energy',
    'serial_energy5':'Five continued by energy', 'release_energy5':'Five released by energy',
    'original':'Disrupted starts', 'plain':'Ordinary training', 'released':'Release',
}


def figure(height, subject, title, caption):
    f = Figure.__new__(Figure)
    f.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
             f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">',
             f'<title id="title">{escape(title)}</title><desc id="desc">{escape(caption)}</desc>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Helvetica,Arial,sans-serif" style="font-variant-numeric:tabular-nums">']
    f.text(40,36,subject,15,TEAL,bold=True)
    f.text(40,80,title,31,bold=True)
    f.text(40,111,caption,17,MUTED)
    return f


def forest(f,top,labels,contrasts,arm):
    values = [contrasts[arm+'_minus_'+a] for a in labels]
    low = min(0,min(c['ci95_pp'][0] for c in values))
    high = max(0,max(c['ci95_pp'][1] for c in values))
    marks = ticks(low,high)
    at = scale(marks[0],marks[-1],335,754)
    f.band(top-22,33)
    f.text(42,top,'Rival',17,bold=True)
    f.text(545,top,'Exact gain over rival, points',17,anchor='middle',bold=True)
    f.text(924,top,'Estimate and 95% interval',17,anchor='middle',bold=True)
    f.text(1155,top,'Won / lost',17,anchor='end',bold=True)
    end = top+35*len(labels)+18
    for v in marks:
        f.line(at(v),top+11,at(v),end,INK if v==0 else '#d3e2e8',1.3)
        f.text(at(v),end+23,f'{v:g}',15,MUTED,'middle')
    for i,(name,record) in enumerate(zip(labels,values)):
        y = top+37+35*i
        c = TEAL if i<2 else INK
        a,b = record['ci95_pp']
        delta = record['delta_pp']
        f.text(42,y,NAMES[name],17,c,bold=True)
        f.line(at(a),y-6,at(b),y-6,c,2.1)
        for v in (a,b):
            f.line(at(v),y-12,at(v),y,c,1.9)
        f.marker(at(delta),y-6,'diamond',c)
        f.text(924,y,f'{signed(delta)}  [{signed(a)}, {signed(b)}]',17,c,'middle',True)
        f.text(1155,y,f"{record['gains']:,} / {record['losses']:,}",16,c,'end')


def reader(report, cost):
    f = figure(1000,'GENERATED MAZES     /     READER STUDY     /     4,000 PROBLEMS',
               'What does the tenth answer add?',
               'Compare a nine-attempt reader with independent attempts, ranking alone and two matched readers.')
    names = list(NAMES)[:10]
    fields = ['Exact','Strict','Available','Updates','ms / maze','Mazes / s']
    xs = [432,557,687,830,985,1148]
    f.band(138,33)
    f.text(42,160,'Policy',17,bold=True)
    for x,title in zip(xs, fields):
        f.text(x,160,title,17,anchor='end',bold=True)
    for i,n in enumerate(names):
        y = 201+33*i
        col = TEAL if i==0 else INK
        if i in (3,6,8):
            f.line(40,y-22,1157,y-22)
        rates = report['primary']['arms'][n]
        shortest = report['secondary']['strict']['arms'][n]['percent']
        perf = cost['methods'][n]
        f.text(42,y,NAMES[n],17,col,bold=True)
        data = (f"{rates['percent']:.2f}%",f'{shortest:.2f}%',f"{rates['available_percent']:.2f}%",
                f"{perf['descents']:,}",f"{perf['ms_per_maze']:.2f}",f"{perf['throughput']:.2f}")
        for x,label in zip(xs,data):
            f.text(x,y,label,17,col,'end',i==0 or x==432)
    forest(f,559,['mixed','last','blind','serial','release','serial_energy','release_energy'],
           report['primary']['comparisons'],'time')
    f.text(41,893,'The estimate is the eight-snapshot reader minus each rival. Intervals resample puzzles. Wins and losses count repeated runs.',16,MUTED)
    f.text(41,923,'Available means at least one candidate matched the reference. Strict counts any intact shortest route. Updates sum over all starts.',16,MUTED)
    f.text(41,953,'Time is measured separately on training inputs in batches of ten on GH200. It includes decoding and final selection.',16,MUTED)
    f.text(41,981,'The learned policies average two fit seeds and two draw streams. Each energy policy uses a single frozen model and two streams.',16,MUTED)
    return f.render()


def transfer(report):
    f = figure(638,'GENERATED MAZES     /     SERIAL STUDY     /     12,800 PROBLEMS',
               'Does a disrupted start improve the final answer?',
               'Every policy uses five independent 168-step attempts, then selects the one with the lowest terminal energy.')
    f.band(138,33)
    xs = [427,560,705,848,1005,1153]
    f.text(42,160,'Training',17,bold=True)
    for x,label in zip(xs,['Exact','Strict','Available','Missed','First start','ms / maze']):
        f.text(x,160,label,17,anchor='end',bold=True)
    for i,k in enumerate(['original','plain','released']):
        y = 208+44*i
        col = TEAL if i==0 else INK
        f.text(42,y,NAMES[k],18,col,bold=True)
        points = [report['primary']['arms'][k]['percent']]
        points.extend(report['secondary'][m]['arms'][k]['percent']
                      for m in ['strict','exact_available','exact_passed_over','exact_single'])
        ms = mean(r['ms_per_maze'] for r in report['runs'] if r['recipe']==k)
        for x,label in zip(xs,[f'{p:.2f}%' for p in points]+[f'{ms:.2f}']):
            f.text(x,y,label,18,col,'end',i==0 or x==427)
    forest(f,361,['released','plain'],report['primary']['comparisons'],'original')
    f.text(42,519,'Disrupted minus each rival. The matched comparison is confirmatory only if the release comparison passes the first test.',16,MUTED)
    f.text(42,549,'Intervals resample whole layouts. Gains and losses use two fits by two draws. Both fits share the same release reference.',16,MUTED)
    f.text(42,579,'Available counts sets containing an exact answer. Missed counts those where the solver chose a different answer.',16,MUTED)
    f.text(42,609,'Strict allows any intact shortest route. Timing includes decoding and selection on a GH200 with 20 mazes per batch.',16,MUTED)
    return f.render()


if __name__ == '__main__':
    source = lambda root, key: json.loads((root/'evidence'/(key+'.json')).read_text())
    other = HERE.parent/'maze_transfer'
    (other/'serial.svg').write_text(transfer(source(other,'report')))
    (HERE/'performance.svg').write_text(reader(source(HERE,'report'), source(HERE,'cost')))
