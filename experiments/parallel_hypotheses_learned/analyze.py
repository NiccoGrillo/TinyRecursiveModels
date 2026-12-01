"""Predeclared whole-parent bootstrap and causal reading of completed training jobs."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

ARMS=('communicate','disabled','selector','serial')
SEEDS=(17,43,107)


def paired(d,indices):
    x=d.mean(axis=0)
    return dict(mean=float(x.mean()),interval95=np.quantile(x[indices].mean(1),[.025,.975]).tolist(),
                by_seed=d.mean(1).tolist(),gains=(d>0).sum(1).tolist(),losses=(d<0).sum(1).tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path);p.add_argument('task',choices=('sudoku','maze'));p.add_argument('out',type=Path);a=p.parse_args()
    records={};meta={};a.out.mkdir(exist_ok=True,parents=True)
    for k in ARMS:
        root=a.runs/(a.task+'-'+k)
        for f in ('result.json','tuning.json',*(f'seed-{seed}.json' for seed in SEEDS)):
            data=(root/f).read_bytes()
            (a.out/(a.task+'-'+k+'-'+f+'.gz')).write_bytes(gzip.compress(data,mtime=0))
        records[k]=[json.loads((root/f'seed-{s}.json').read_text()) for s in SEEDS]
        meta[k]=json.loads((root/'result.json').read_text())
        meta[k]['allocated_seconds']=int((root/'elapsed').read_text())
    result=dict(meta=meta)
    for split in ('dev','ood'):
        outcomes={k:[s['held'][split]['rows'] for s in ss] for k,ss in records.items()}
        ids=[r['id'] for r in outcomes['communicate'][0]];n=len(ids)
        for arms in outcomes.values():
            for rows in arms:assert [r['id'] for r in rows]==ids
        def arr(rows,fn):return np.array([[fn(r) for r in rr] for rr in rows],dtype=float)
        exact={k:arr(v,lambda r:r['exact']) for k,v in outcomes.items()}
        idx=np.random.default_rng(8117).integers(n,size=(5000,n))
        comm=outcomes['communicate'];aligned=exact['communicate']
        vs={k:paired(aligned-exact[k],idx) for k in ARMS if k!='communicate'}
        changed={k:arr(comm,lambda r:r['interventions'][k]['changed']).sum(1).astype(int).tolist() for k in ('zero','self','donor')}
        intervention={k:paired(aligned-arr(comm,lambda r:r['interventions'][k]['exact']),idx) for k in changed}
        result[split]=dict(n=n,counts={k:x.sum(1).astype(int).tolist() for k,x in exact.items()},paired=vs,
            branch_disagreement={k:arr(v,lambda r:r['distinct']).mean(1).tolist() for k,v in outcomes.items()},
            final_candidate_bank={k:arr(v,lambda r:any(r['branch_exact'])).sum(1).astype(int).tolist() for k,v in outcomes.items()},
            pre_candidate_bank={k:arr(v,lambda r:any(r['pre_exact'])).sum(1).astype(int).tolist() for k,v in outcomes.items()},
            aligned_after_both_pre_wrong=arr(comm,lambda r:r['exact'] and not any(r['pre_exact'])).sum(1).astype(int).tolist(),
            direct_peer_necessary_for_post_rescue=arr(comm,lambda r:r['exact'] and not any(r['pre_exact']) and not r['interventions']['self']['exact']).sum(1).astype(int).tolist(),
            posthoc_sudoku_certificate_any_pre_or_post={k:arr(v,lambda r:any(r['pre_exact']+r['branch_exact'])).sum(1).astype(int).tolist()
                     for k,v in outcomes.items()} if a.task=='sudoku' else None,
            interventions=intervention,intervention_changed=changed,
            pass_gate=all(v['mean']>=.02 and v['interval95'][0]>0 and min(v['by_seed'])>0 for v in vs.values()))
    (a.out/(a.task+'-summary.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(a.task,result['ood']['counts'],result['ood']['pass_gate'])


if __name__=='__main__':main()
