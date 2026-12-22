"""Rebuild the portable research notebook from local, audited aggregates."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile

from . import brief
from .current import current
from .earlier import earlier
from .terms import glossary, plans
from .training import training
from .official import results, validate_groups
from .robust import read_robust, validate_robust
from .normalized import read_normalized, validate_normalized
from .cooperative import read_c3, validate_c3

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUTPUT=ROOT/"docs/parallel_hypotheses/results.html"
BASE="https://github.com/NiccoGrillo/TinyRecursiveModels/blob/research/parallel-hypotheses/"
PROJECTS={"editor":"answer_revision", "budget":"revision_budget", "baseline":"native_comparison",
          "mixed":"source_diversity", "transfer":"family_transfer", "sudoku":"branch_controls",
          "sudokureader":"grid_reader", "allocation":"marginal_value", "ablations":"reader_challenge",
          "reader":"history_control","depth":"live_budget","hints":"recovery_generator",
          "initial":"paired_generation","frontier":"allocation_frontier"}


RELATED={
    "mixed":"released checkpoint readerfit duplicates",
    "budget":"targets schedule rescue unanimous readerfit",
    "editor":"targets schedule editorreplay unlinked displaced rescue readerfit",
    "baseline":"terminal released readerfit confidence medoid consensus logmean weakest entropy first",
    "reader":"readerfit ownhistory votes ownvotes efficiency",
    "ablations":"readerfit ablation multiscale mixedpanel calibrated combined histogram patch nocounts neither",
    "transfer":"readerfit logmean weakest medoid confidence q residual counts neither",
    "depth":"compact fixeddepth efficiency",
    "allocation":"forecast compact efficiency",
    "frontier":"forecast compact wide oneslot efficiency adjusted",
    "initial":"initialfit waves fixed generatorreplay none utility",
    "hints":"hintfit utility privatehints simultaneous generatorreplay waves fixed",
    "sudokureader":"boardreader scalar sudokufit weakest",
    "sudoku":"dependency",
}


def accounting(root):
    budget=json.loads((root/"experiments/replication/evidence/budget.json").read_text())
    jobs=[]
    for group in budget["groups"]:
        path=root/"experiments"/group/"allocation.psv"
        with path.open() as f:
            for d in csv.DictReader(f,delimiter="|"):
                jobs.append(dict(id=d["JobIDRaw"],name=d["JobName"],state=d["State"].split()[0],
                    seconds=int(d["ElapsedRaw"]),limit=int(d["TimelimitRaw"]),start=d["Start"],end=d["End"],
                    project=group.split("/")[0],source=path.relative_to(root).as_posix()))
    assert len({j["id"] for j in jobs})==len(jobs)==budget["total"]["job_count"]
    assert sum(j["seconds"] for j in jobs)==budget["total"]["elapsed_gpu_seconds"]
    return budget["total"], sorted(jobs,key=lambda x:int(x["id"]),reverse=True)


def validate(data,root=ROOT):
    ids=set()
    terms={t["id"] for t in data["terms"]}
    assert len(terms)==len(data["terms"])
    assert len({p["id"] for p in data["plans"]})==len(data["plans"])
    paths=validate_groups(data["official"]) | validate_robust(data["robust"])
    paths.update(validate_normalized(data["normalized"], root))
    paths.update(validate_c3(data["cooperative"],root))
    for t in data["terms"]:
        paths.add(t["source"])
    for s in data["studies"]:
        assert s["id"] not in ids
        ids.add(s["id"])
        datetime.fromisoformat(s["date"])
        assert set(s["terms"])<=terms, (s["id"],set(s["terms"])-terms)
        paths.update(s["sources"].values())
        assert all(s[k] for k in ("guide","data_note","score_note","model","backbone","stages"))
        assert all(s["guide"][k] for k in ("test","reference","ask","baseline","treatment","fixed",
                                           "inference","takeaway","population","learned"))
        for part in s["stages"]:
            entry=data["stages"][part]
            assert all(entry[k] for k in ("name","origin","data","schedule","link"))
            assert entry["link"] in s["sources"].values()
        rows={r["id"]:r for r in s["rows"]}
        assert len(rows)==len(s["rows"])
        if not rows:
            assert s["status"]=="Running"
            continue
        assert set(s["primary"])<=rows.keys(),s["primary"]
        field=s["metric"]
        assert field in ("strict","exact")
        for r in rows.values():
            assert r["name"] and r["detail"]
            for attr in ("strict","exact","available"):
                v=r.get(attr)
                if v is not None:
                    assert 0<=v<=100, (s["id"],r["id"],attr,v)
            if r.get("available") is not None:
                assert r["available"]+0.001>=r[field],(s["id"],r["id"])
            if r.get("count") is not None and r.get("total"):
                assert abs(100*r["count"]/r["total"]-r[field])<0.001,(s["id"],r["id"],r[field],r["count"],r["total"])
        assert any([c['a'],c['b']]==s['primary'] for c in s['comparisons']), s['id']
        for c in s["comparisons"]:
            x,y=rows[c["a"]],rows[c["b"]]
            delta=x[field]-y[field]
            assert abs(delta-c["delta"])<0.002, (s["id"], c["a"],c["b"],delta,c["delta"])
            if c.get("low") is not None:
                assert c["high"]>=c["low"]
    for p in data["plans"]:
        assert set(p["terms"])<=terms and p["study"] in ids,p
    for sid,charts in data["training"].items():
        assert sid in ids,sid
        for c in charts:
            for line in c["lines"]:
                paths.add(line["source"])
                xs=[p[0] for p in line["points"]]
                assert xs and xs==sorted(set(xs)), (sid,c["title"],line["name"])
                assert all(math.isfinite(x) and math.isfinite(y) for x,y in line["points"])
    for job in data["jobs"]+data.get("prior",[]):
        paths.add(job["source"])
    for path in paths:
        f=Path(path.split("#")[0])
        assert not f.is_absolute() and ".." not in f.parts and (root/f).is_file(),path
    return sorted(paths)


def earlier_runs(root):
    """These receipts predate the decision campaign. Do not mix the two budgets."""
    result=[]
    path=root/"experiments/history_control/evidence"
    for file,jobs in [("allocation.psv","jobs.txt"),("scoring.psv","scoring.txt")]:
        names={r.split()[0]:" ".join(r.split()[3:]) for r in (path/jobs).read_text().splitlines()}
        with (path/file).open() as f:
            for job,state,_,elapsed,_,start,end,limit,_ in csv.reader(f,delimiter="|"):
                result.append(dict(id=job,name=names[job],state=state,seconds=int(elapsed),limit=int(limit),
                    start=start,end=end,project="history_control",source=(path/file).relative_to(root).as_posix()))
    return result


def collect(root=ROOT):
    total,jobs=accounting(root)
    prior=earlier_runs(root)
    studies=current(root)+earlier(root)
    from .ongoing import ongoing
    studies+=ongoing(root)
    for s in studies:
        s["folder"]=PROJECTS[s["id"]]
        s["terms"]=list(dict.fromkeys([*s["terms"],*RELATED.get(s["id"],"").split(),
                s["task"].lower(),s["metric"],"cohort","uncertainty","pp","switches","primary"]))
        for key,term in [("available","availability"),("ms","ms"),("exact","exact")]:
            if term not in s["terms"] and any(r.get(key) is not None for r in s["rows"]):
                s["terms"].append(term)
        groups=[s["folder"]]
        if s["id"] in ("sudoku","ablations"):
            groups=["replication"]
        s["jobs"]=[j["id"] for j in jobs+prior if j["project"] in groups]
        s["sources"]=dict(s["sources"])
    data=dict(studies=studies,training=training(root),terms=glossary(),plans=plans(),
              jobs=jobs,prior=prior,totals=total,base=BASE)
    from .guide import annotate
    from .papers import registry
    annotate(data,root)
    data["published"]=registry()
    data["official"]=results(root)
    data["robust"]=read_robust(root)
    data["normalized"]=read_normalized(root)
    data["cooperative"]=read_c3(root)
    paths=validate(data,root)
    data["hashes"]={p:hashlib.sha256((root/p.split("#")[0]).read_bytes()).hexdigest() for p in paths}
    return data


def render(data,stamp):
    data=dict(data,stamp=stamp)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    html=(HERE/"page.html").read_text()
    for key,body in [("CSS",(HERE/"style.css").read_text()),("APP",(HERE/"app.js").read_text()),("DATA",payload)]:
        token="{{"+key+"}}"
        assert html.count(token)==1,key
        html=html.replace(token,body)
    assert "/Users/" not in html and "/lus/" not in html
    return html


def publish(dest,html):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=dest.parent,delete=False,encoding="utf-8") as f:
        f.write(html)
        temp=Path(f.name)
    temp.chmod(0o644)
    temp.replace(dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    parser.add_argument("--stamp",help="UTC timestamp of the last accounting check, YYYY-MM-DD HH:MM")
    args=parser.parse_args()
    stamp=args.stamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    datetime.strptime(stamp,"%Y-%m-%d %H:%M")
    data=collect()
    html=render(data,stamp)
    front=brief.render(ROOT,stamp)
    dest=args.out.with_name(brief.ARCHIVE)
    if dest==args.out:
        parser.error("Choose an output name distinct from the archive")
    publish(dest,html)
    publish(args.out,front)
    print(f"{args.out.name}  {len(front):,} characters")
    print(f"{dest.name}  {len(data['studies'])} studies, {sum(len(s['rows']) for s in data['studies'])} rows, "
          f"{len(data['terms'])} definitions, {sum(map(len,data['training'].values()))} charts, {len(html):,} characters")


if __name__=="__main__":
    main()
