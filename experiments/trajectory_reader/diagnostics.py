"""Post-hoc training gap and individual examples, using only saved numerical evidence."""
import json
from pathlib import Path
import numpy as np

from .report import DRAWS, NINE, READERS, SEEDS, policies, read_jobs

HERE = Path(__file__).resolve().parent


def instance(mask):
    return [dict(seed=SEEDS[s], draw=DRAWS[d], row=int(i))
            for s,d,i in np.argwhere(mask)[:3]]


def diagnostic(folder):
    hist = json.loads((folder/'history.json').read_text())
    a,runs,_ = read_jobs(folder/'jobs')
    output = dict(exploratory=True, runs=runs, notes=[
        'Layout counts collapse draw and fit repeats. Observations count them.',
        'Failure to supply means no candidate of this type when all nine lacked one.',
        'Tenth selected uses first maximum. A correct answer tied with an earlier copy loses that tie.',
        'Examples are the first three matching observations in seed, draw, zero-based data row order.',
        'The last 100 training batches contain repeated familiar problems and are only a diagnostic.',
    ])
    for flag in ('exact','strict'):
        y,available,added,chosen = policies(a,flag)
        nine = a[flag][...,NINE]
        all_good = nine.all(-1)
        missing = ~nine.any(-1)[0]
        result = dict(absent_by_draw=missing.sum(-1).tolist(), absent_layouts=int(missing.any(0).sum()),
                      absent_both=int(missing.all(0).sum()), all_correct_by_draw=all_good[0].sum(-1).tolist())
        for name in READERS:
            z = chosen[name]
            harmed = y[name+'_forbidden'] & ~y[name]
            safe = y[name+'_forbidden'] & ~y['nine']
            result[name] = dict(tenth_chosen=int(z.sum()),correct_when_chosen=int((z&added[name]).sum()),
                all_nine_correct_but_lost=int((all_good & ~y[name]).sum()),
                all_nine_correct_but_lost_layouts=int((all_good & ~y[name]).any(axis=(0,1)).sum()),
                first_losses=instance(harmed),first_vote_gains=instance(safe),
                first_losses_all_nine_correct=instance(all_good & ~y[name]),
                supplied=int((missing & added[name]).sum()),
                correct_standalone=int(added[name].sum()))
        output[flag] = result
    # A model that prefers the benchmark reference among tied routes might
    # still select physically invalid paths more often than the EBR energy.
    ex = policies(a,'exact')[0]
    st = policies(a,'strict')[0]
    output['ranking'] = {}
    for model in ('serial','release'):
        ref = model+'_energy'
        gain, loss = ex[model] & ~ex[ref], ~ex[model] & ex[ref]
        output['ranking'][model] = dict(gains=int(gain.sum()),losses=int(loss.sum()),
            gain_other_shortest=int((gain & st[ref]).sum()),
            gain_previously_not_strict=int((gain & ~st[ref]).sum()),
            loss_other_shortest=int((loss & st[model]).sum()),
            loss_now_not_strict=int((loss & ~st[model]).sum()))
    # Reconstruct the two individual cases in the notebook. Use only exposed
    # flags, with a pre-existing fixed reference to draw 71317 and fit 31.
    witnesses = []
    for i in (309,485):
        score = a['time_scores'][0,0,i]
        witnesses.append(dict(row=i, draw=DRAWS[0], fit=SEEDS[0],
            nine_exact=a['exact'][0,0,i,NINE].astype(int).tolist(),
            nine_strict=a['strict'][0,0,i,NINE].astype(int).tolist(),
            nine_only=int(a['nine_scores'][0,0,i].argmax()), vote_only=int(score[:9].argmax()),
            tenth_allowed=int(score.argmax()),scores=score.tolist(),
            tenth_exact=bool(a['time_exact'][0,0,i]), tenth_strict=bool(a['time_strict'][0,0,i])))
    output['witnesses'] = witnesses
    votes = a['time_scores']
    agree = (votes[...,9:]==votes[...,:9]) & a['exact'][...,NINE]
    output['time_exact_tied_existing'] = int((agree.any(-1)&a['time_exact']).sum())
    output['training'] = {}
    for mode in READERS[:3]:
        fits = [v for v in hist['fits'].values() if v['mode']==mode]
        assert len(fits)==2
        n = 1200
        output['training'][mode] = dict(observations=2*n,
            missing=sum(n-round(n*v['last']['available']) for v in fits),
            supplied=sum(round(n*v['last']['rescue']) for v in fits))
    return output


if __name__ == '__main__':
    folder = HERE/'evidence'
    (folder/'diagnostics.json').write_text(json.dumps(diagnostic(folder), indent=2)+'\n')
