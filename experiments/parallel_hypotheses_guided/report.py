"""Paired all-parent summaries of registered outcomes; one unit per original puzzle."""
import argparse
import gzip
import json
from pathlib import Path
from experiments.decision_stability.clock import paired_binary_interval


def summarize(rows):
    assert len(rows) == len({r['id'] for r in rows}) == 512
    output = dict(parents=len(rows), root_propagation=sum(r['root_solved'] for r in rows),
                  raw={k: sum(r['raw'][k] for r in rows) for k in rows[0]['raw']})
    wrong = [r for r in rows if not (r['raw']['a'] or r['raw']['b'])]
    output['neither_raw_correct'] = len(wrong)
    output['valid_raw_bank'] = len(rows)-len(wrong)
    output['both_wrong_with_exclusive_facts_each'] = sum(all(r['exclusive_correct']) for r in wrong)
    output['both_wrong_with_shared_blank_error'] = sum(r['shared_blank_errors']>0 for r in wrong)
    output['budgets'] = budgets = {}
    for cap in rows[0]['caps']:
        def ex(row,k):
            return row['caps'][cap]['exact'][k]
        arms = rows[0]['caps'][cap]['exact']
        def eligible_branches(k):
            if k in ('a','b','serial'): return (k,)
            if k == 'unguided': return ()
            return ('a','b')
        strict = [r for r in wrong if ex(r,'fused') and not (ex(r,'a') or ex(r,'b'))]
        budgets[cap] = dict(exact={k:sum(ex(r,k) for r in rows) for k in arms},
            sweeps={k:sum(r['caps'][cap]['sweeps'][k] for r in rows) for k in arms},
            certificate_first={k:sum(ex(r,k) or any(r['raw'][t] for t in eligible_branches(k)) for r in rows) for k in arms},
            paired={k:paired_binary_interval([ex(r,'fused') for r in rows],[ex(r,k) for r in rows]) for k in arms if k!='fused'},
            strict=len(strict), strict_and_serial_missed=sum(not ex(r,'serial') for r in strict),
            strict_ids=[r['id'] for r in strict])
    traced=[r['attribution'] for r in rows if r['attribution']]
    output['strict_donor_site_interventions']={k:dict(
        cases=len(traced),scrub_losses=sum(not x[k]['removed_exact'] for x in traced),
        sham_available=sum(x[k]['sham_exact'] is not None for x in traced),
        sham_losses=sum(x[k]['sham_exact'] is False for x in traced)) for k in ['a','b']}
    prim=budgets['16']
    output['gate_passed']=prim['strict']>=10 and all(prim['paired'][k]['lower']>0 for k in ('serial','portfolio','displaced'))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    a=p.parse_args()
    opener=gzip.open if a.result.suffix=='.gz' else open
    with opener(a.result,'rt') as f:
        print(json.dumps(summarize(json.load(f)['rows']),indent=2))
