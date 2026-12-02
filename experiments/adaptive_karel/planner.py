"""Two-query planning under a uniform prior over executable behaviors."""
from collections import Counter
from itertools import combinations

from experiments.adaptive_clues.feasibility import entropy, groups


def leaf_value(rows):
    return max(Counter(row[-1] for row in rows).values())


def modal(rows):
    counts = Counter(row[-1] for row in rows)
    return max(counts, key=lambda key: (counts[key], -key))


def split_value(rows, query):
    return sum(leaf_value(branch) for branch in groups(rows, query).values())


def plan(rows):
    """Rows contain one reply per probe followed by a sequestered prediction."""
    if not rows or len(rows[0])<3:
        raise ValueError("Need hypotheses and at least two legal probes")
    queries = range(len(rows[0])-1)
    branches = [groups(rows, i) for i in queries]
    fixed_pair = max(
        combinations(queries, 2),
        key=lambda pair: sum(split_value(b, pair[1]) for b in branches[pair[0]].values()),
    )
    fixed_gain = sum(split_value(b, fixed_pair[1]) for b in branches[fixed_pair[0]].values())
    choices = []
    for i, partition in enumerate(branches):
        chosen = {}
        for reply, subset in partition.items():
            j = max((j for j in queries if j!=i),key=lambda j:split_value(subset,j))
            chosen[reply] = j
        success = sum(split_value(b,chosen[reply]) for reply,b in partition.items())
        choices.append((success,i,chosen))
    adaptive = max(choices,key=lambda c:c[0])
    goal = split_value
    def greedy(value):
        first = max(queries,key=lambda q:value(rows,q))
        unused = [j for j in queries if j!=first]
        followup = {reply:max(unused,key=lambda j:value(b,j)) for reply,b in branches[first].items()}
        achieved = sum(split_value(b,followup[reply]) for reply,b in branches[first].items())
        followup[None] = max(unused,key=lambda j:value(rows,j))
        return achieved,first,followup

    _,adaptive_first,adaptive_second = adaptive
    adaptive_second[None] = max((j for j in queries if j!=adaptive_first),key=lambda j:goal(rows,j))
    q0,q1 = fixed_pair
    return {
        "fixed": (fixed_gain,q0,dict.fromkeys([*branches[q0],None],q1)),
        "adaptive": adaptive,
        "greedy": greedy(entropy),
        "goal_greedy": greedy(goal),
    }


def evaluate(rows, rule, actual):
    score, first, followup = rule
    match = groups(rows,first).get(actual[first])
    second = followup.get(actual[first],followup[None])
    prior = rows if match is None else match
    retained = groups(prior,second).get(actual[second])
    survivors = prior if retained is None else retained
    return dict(expected=score/len(rows),exact=modal(survivors)==actual[-1],
                matched_queries=int(match is not None)+int(retained is not None),
                first=first,second=second)


def crossed_replies(rows, rule):
    _,first,followup = rule
    crossed,hurt = 0,0
    for reply,branch in groups(rows,first).items():
        second = followup[reply]
        value = split_value(branch,second)
        for other,alternate in followup.items():
            if other is not None and other != reply:
                crossed += 1
                hurt += split_value(branch,alternate)<value
    return dict(distinct_followups=len({query for reply,query in followup.items() if reply is not None}), crossed=crossed, harmed=hurt)
