"""Exploratory analyses of the frozen choices after opening the first scores."""
import json
import numpy as np
from .report import FILES, Pools, COHERENT, measurements, policy_data


def audit(r):
    ids,y,gap,_,coin,t,masks,moves = policy_data(r)
    main = masks["main"]
    free = main[:,0]
    boot = Pools(ids)
    def difference(a,b):
        d = moves[a]-moves[b]
        return dict(changed=float((d[:,main]!=0).mean()),
                    over=boot.compare(d*gap,main),
                    covered=boot.compare(d*gap,masks["covered"]),
                    missing=boot.compare(d*gap,masks["missing"]),
                    sign=boot.compare(d*t*.5,masks["covered"]))
    coherent = {}
    for k in ("joint","parent","mixture","means","add","marginal"):
        # A tie places no constraint on a putative single sign per position.
        ok = (moves[k][:,free,None,:]*COHERENT[None,None,:,:]>=0).all(-1).any(-1)
        coherent[k] = (1-ok.mean(1)).tolist()
    single = y[None,:,0,:].mean(-1)[:,:,None]
    random_sites = coin.mean(1)[None,:,None]
    choices = {}
    for k in ("joint","parent","add","swap","local"):
        chosen = np.asarray([a["pair"] for a in r["moves"][k]])[:,:,None]
        def pick(value):
            return np.take_along_axis(value,chosen,axis=2)
        orientation = pick(moves[k]*gap)
        chosen_coin = pick(coin[None])
        total = chosen_coin+orientation-single
        contributions = dict(menu=random_sites-single,sites=chosen_coin-random_sites,
                orientation=orientation,combined=total,
                minus_mixture=pick((moves[k]-moves["mixture"])*gap))
        assert np.allclose(sum(contributions[q] for q in ("menu","sites","orientation")),total)
        choices[k] = {q:boot.compare(v,free[:,None]) for q,v in contributions.items()}
    release = np.asarray(r["covered"],bool)[:,4:]
    immediate = y[:,4:,0].astype(bool)
    assert np.all(~immediate[free]|release[free])
    # Can the two orientations differ later even when neither has an exact release?
    misses = main&~(release[:,::2]|release[:,1::2])
    coverage = dict(available=int(release[free].sum()),saved=int(immediate[free].sum()),
                    missed_pairs=int(misses.sum()),late_differences=int((misses&(gap!=0)).sum()))
    return dict(nonfactorizable=coherent,chosen=choices,releases=coverage,
                mixture_vs_means=difference("mixture","means"),
                joint_vs_mixture=difference("joint","mixture"),
                separate_vs_parent=difference("add","parent"),
                joint_vs_parent=difference("joint","parent"))


def explain(a,b):
    """What drives the positive interaction and the discrepancy with sign accuracy?"""
    ids,y,gap,_,coin,t,masks,m = policy_data(b)
    assert all(a[k]==b[k] for k in ("index","target","outcome","shared","prior"))
    main,covered = masks["main"],masks["covered"]
    assert np.all(((y[:,4::2,:]!=y[:,5::2,:]).any(2))==(gap!=0))
    boot = Pools(ids)
    old = policy_data(a)[-1]
    direct = m["joint"]-m["local"]
    parent = m["local_parent"]-m["parent"]
    contrasts = dict(joint_minus_local=direct,local_parent_minus_parent=parent,
                     interaction=direct+parent,local_minus_local_parent=m["local"]-m["local_parent"],
                     add_minus_local_parent=m["add"]-m["local_parent"])
    factorial = {k:{p:boot.compare(v*gap,masks[p]) for p in ("main","shared","disjoint")}
                 for k,v in contrasts.items()}
    difference = m["joint"]-old["joint"]
    labels = difference*t*.5
    def partition(mask):
        z = covered&mask
        return dict(net=float(labels[:,z].sum()/len(labels)),correct=boot.compare(labels,z),
                    return_pp=boot.compare(difference*gap,z))
    parts = dict(all=partition(covered),equal=partition(gap==0),different=partition(gap!=0),
                 helps=partition(t*gap>0),hurts=partition(t*gap<0),
                 overlap=partition(masks["shared"]),disjoint=partition(masks["disjoint"]))
    for p,q in (("equal","different"),("overlap","disjoint")):
        assert np.isclose(parts[p]["net"]+parts[q]["net"],parts["all"]["net"])
    def selected(k):
        j = np.asarray([row["pair"] for row in b["moves"][k]])
        return np.take_along_axis(coin[None]+m[k]*gap,j[:,:,None],axis=2)
    chosen = {k:boot.compare(selected("add")-selected(k),main[:,:1]) for k in
              ("first","second","joint","parent","local_parent")}
    return dict(factorial=factorial,classification=parts,separate_chosen_minus=chosen)


def main():
    a,b = measurements("pred","fit"),measurements("tied","shared")
    result = dict(original=audit(a),shared=audit(b),explanations=explain(a,b))
    (FILES/"diagnostics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
