"""Join the prespecified tests only after each complete, independently replayed run."""
import hashlib
import json
import math

BASE = "experiments/robustness/"
LOCK = "31927fea4fc7a61ad63a0174cef2e418164de6fb574a2d9f531b52ee66ceceef"


def read_robust(root):
    folder=root/BASE
    def read(key):
        return json.loads((folder/"evidence"/(key+".json")).read_text())
    assert hashlib.sha256((folder/"PLAN.md").read_bytes()).hexdigest()==LOCK
    info=read("jobs")
    info["subgroups"]=read("subgroups")
    info["cohort"]=read("cohort")
    info["audit"]=read("audit")
    assert info["audit"]["order"]==info["cohort"]["order"]
    info["sources"]=[BASE+p for p in ("PLAN.md","NORMALIZED.md","CONTENT.md","content.py","analyze_content.py","oracle.py",
                     "evidence/content_stage.sha256","README.md","analyze.py","audit_strata.py","evidence/audit.json","cohort.py","maze_generate.py",
                     "sudoku.py","maze_run.py","sudoku_merge.py","maze_verify.py","subgroups.py",
                     "evidence/jobs.json","evidence/cohort.json","evidence/maze_input.json",
                     "evidence/subgroups.json","evidence/maze_stage.sha256","evidence/sudoku_stage.sha256")]
    for key in ("fresh","official","maze"):
        path=BASE+"evidence/"+key+".json"
        if not (root/path).exists():
            continue
        data=read(key)
        assert data["plan"]==LOCK and data["replayed"]
        info["sources"].append(path)
        if key=="maze":
            assert data["archive_parity"] and data["n_natural"]==3072 and data["n_induced"]==1024
            info[key]={k:data[k] for k in ("job","natural","induced_unique","streams","receipts")}
        else:
            assert data["sample"]==key and data["batch"]==64
            assert data["n"]==(16384 if key=="fresh" else 32768)
            info[key]={k:data[k] for k in ("jobs","n","groups","rows","pairs","warnings")}
            if key=="official":
                info[key]["changed"]=data["changed_vs_public"]
            secondary=BASE+"evidence/content_"+key+".json"
            if (root/secondary).is_file():
                report=read("content_"+key)
                assert report["replayed"] and report["exploratory"]
                assert report["primary_audit"]["analysis_sha256"]==hashlib.sha256((root/path).read_bytes()).hexdigest()
                assert report["plan"]==hashlib.sha256((folder/"CONTENT.md").read_bytes()).hexdigest()
                info[key]["content"]=report
                info["sources"].append(secondary)
    if (folder/"evidence/influence.json").is_file():
        info["influence"]=read("influence")["rows"]
        info["sources"].extend([BASE+"influence.py",BASE+"evidence/influence.json"])
        assert len(info["influence"])==6
    return info


def validate_robust(d):
    assert len(d["jobs"])==len({r["id"] for r in d["jobs"]})==7
    assert all(0<j["limit"]<=600 for j in d["jobs"])
    # The second wave must fit in the original five concurrent slots.
    assert sum(j["state"] in {"RUNNING","PENDING"} for j in d["jobs"])<=5
    assert sum(j["state"]=="COMPLETED" and j["group"]=="official" for j in d["jobs"])==3
    assert sum(g["n"] for g in d["subgroups"]["groups"])==422786
    for key in ("fresh","official","maze"):
        if key not in d:
            continue
        data=d[key]
        jobs=[j for j in d["jobs"] if j["group"]==key]
        assert all(j["state"]=="COMPLETED" and j["exit"]=="0:0" for j in jobs)
        assert sorted(j["id"] for j in jobs)==sorted([data["job"]] if key=="maze" else data["jobs"])
        parts=[data[k] for k in ("natural","induced_unique")] if key=="maze" else [data]
        if "content" in data:
            ext=data["content"]
            assert ext["n"]==data["n"] and len(ext["rows"])==2
            assert any(r["id"]==ext["job"] and r["group"]=="content-"+key and
                       r["state"]=="COMPLETED" and r["exit"]=="0:0" for r in d["jobs"])
            baseline=data["groups"]["hybrid"]["exact"]
            for row in ext["rows"]:
                assert row["total_steps"]==26 and row["depth"]==11 and row["ms"]>0
                assert 0<=row["exact"]<=row["available"]<=100
                for field,estimate in (("exact","actual"),("available","perfect")):
                    diff=row[estimate]
                    assert math.isclose(diff["delta_pp"],baseline-row[field],abs_tol=1e-8)
                    assert math.isclose(diff["delta_pp"],100*(diff["gains"]-diff["losses"])/(3*data["n"]),abs_tol=1e-8)
        primary=0
        for part in parts:
            rows=({r["id"]:r for r in part["rows"]} if key=="maze" else part["groups"])
            assert len(rows)==(7 if key=="maze" else 8)
            for row in rows.values():
                assert 0<=row["exact"]<=100 and row["ms"]>0
                assert row["total_steps"]>=row["depth"]>0
                if key!="maze":
                    assert row["total_steps"]==26 and row["available_pct"]>=row["exact"]
            for pair in part["pairs"]:
                metric=pair["metric"]
                diff=rows[pair["a"]][metric]-rows[pair["b"]][metric]
                assert math.isclose(diff,pair["delta_pp"],abs_tol=1e-8)
                count=2*part["n"] if key=="maze" else pair["trials"]
                assert math.isclose(diff,100*(pair["gains"]-pair["losses"])/count,abs_tol=1e-8)
                if pair["ci_adjusted_pp"] is not None:
                    primary+=1
                    lo,hi=pair["ci_adjusted_pp"]
                    decision="unresolved"
                    if lo is not None and lo>0 and min(pair["by_fit_pp"])>0:
                        decision="supported"
                    elif hi is not None and hi<0:
                        decision="reversed"
                    assert pair["status"]==decision
        assert primary==dict(maze=2,fresh=4,official=0)[key]
    return set(d["sources"])
