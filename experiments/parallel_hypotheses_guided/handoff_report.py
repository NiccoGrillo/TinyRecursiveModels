"""Parent-level counterfactuals for the temporary neural input channel."""
import gzip
import json
from pathlib import Path
import sys
from experiments.decision_stability.clock import paired_binary_interval


def summarize(rows):
    assert len(rows)==len({r["id"] for r in rows})==512
    keys=rows[0]['exact']
    wrong=[r for r in rows if r['raw_both_wrong']]
    active=[r for r in rows if all(r['selected'][side]['n'] for side in ('A','B'))]
    strict=[r for r in wrong if r['exact']['joint'] and not (r['exact']['only_A'] or r['exact']['only_B'])]
    def counts(rs):
        return {k:sum(r['exact'][k] for r in rs) for k in keys}
    pairs={k:paired_binary_interval([r['exact']['joint'] for r in rows],[r['exact'][k] for r in rows])
           for k in keys if k!='joint'}
    strict_ids=[r['id'] for r in strict]
    factual=[r for r in strict if all(r['selected'][k]['own_correct'] for k in ('A','B'))]
    gate=len(strict)>=10 and all(pairs[k]['lower']>0 for k in ('empty','placebo'))
    return dict(n=len(rows),raw_both_wrong=len(wrong),both_active=len(active),all=counts(rows),
        both_wrong=counts(wrong),active=counts(active),strict=len(strict),strict_ids=strict_ids,
        strict_with_correct_messages_from_both=len(factual),
        both_wrong_with_exclusive_facts_each=sum(all(r["joint_changes"]["source_"+k]["n"] for k in ("A_only","B_only")) for r in wrong),
        both_wrong_with_shared_blank_error=sum(r["joint_changes"]["source_neither"]["n"]>0 for r in wrong),
        strict_with_shared_blank_error=sum(r["joint_changes"]["source_neither"]["n"]>0 for r in strict),
        strict_with_all_A_and_all_B_wrong=sum(not(r['exact']['all_A'] or r['exact']['all_B']) for r in strict),
        strict_also_missed_serial=sum(not r['exact']['serial28'] for r in strict),
        strict_also_missed_empty=sum(not r['exact']['empty'] for r in strict),
        strict_beyond_cellwise=sum(not(r['exact']['cellwise'] or r['exact']['mean_probability']) for r in strict),
        active_both_wrong=sum(r['raw_both_wrong'] for r in active),
        source_quality={k:{field:sum(r['selected'][k][field] for r in rows)
                           for field in ('n','own_correct','rival_correct')} for k in ('A','B')},
        certificate_first={k:sum(r['certificate_first'][k] is not None for r in rows) for k in rows[0]['certificate_first']},
        paired=pairs,registered_mechanism_gate=gate,registered_performance_gate=gate and pairs['serial28']['lower']>0)


if __name__=='__main__':
    path=Path(sys.argv[1]);opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f:
        print(json.dumps(summarize(json.load(f)['rows']),indent=2))
