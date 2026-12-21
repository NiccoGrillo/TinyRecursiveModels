"""Read the registered reports. All percentages remain unrounded until display."""
import json
from statistics import mean

DATE = "2026-12-21"


def read(root, project, name="report"):
    return json.loads((root / "experiments" / project / "evidence" / (name+".json")).read_text())


def comp(a, b, d, detail="", level=95):
    return dict(a=a, b=b, delta=d["change_pp"], low=d.get("low_pp"), high=d.get("high_pp"),
                wins=d.get("gains"), losses=d.get("losses"), level=d.get("interval_pct", level),
                detail=detail, seeds=d.get("by_seed_pp") or d.get("by_anchor_pp") or d.get("stream_pp"))


def record(project, sid, title, question, change, training, protocol, finding, analysis, caveat,
           status, n, primary, rows, comparisons, terms, docs):
    docs.update({"Results":"OUTCOMES.md", "Scored evidence":"evidence/report.json"})
    return dict(id=sid, date=DATE, title=title, task="Maze", metric="strict", question=question,
                change=change, training=training, protocol=protocol, finding=finding, analysis=analysis,
                caveat=caveat, status=status, n=n, primary=primary, rows=rows,
                comparisons=comparisons, terms=terms.split(),
                sources={k:f"experiments/{project}/{v}" for k,v in docs.items()})


def mix(root):
    folder="source_diversity"
    b=read(root,folder)
    assert b["primary_pass"] and all(b["secondary_pass"].values())
    names={
        "mixed":("Continued + release","Keep four attempts from the continued EBR. Run another four with the earlier released weights."),
        "two":("Two continued models","Use a different 12,000-update checkpoint for the second group. This controls for using two models."),
        "split":("One model, split","Run the same checkpoint in two groups of four. Deduplicate inside each group."),
        "joint":("One model, joint","Eight attempts from one checkpoint in a single batch. Remove duplicate grids jointly.")}
    rows=[]
    for k,(name,detail) in names.items():
        d=b["metrics"]["strict"]["rates"][k]
        x=b["metrics"]["exact"]["rates"][k]
        r=d["selected"]
        tm=[z["timing"]["standalone"][k] for z in b["deployments"].values()]
        rows.append(dict(id=k,name=name,detail=detail,strict=r["pct"], exact=x["selected"]["pct"],
                         available=d["available"]["pct"], ms=mean(t["ms_per_layout"] for t in tm),
                         seeds=r["by_anchor_pct"],count=r["successes"],total=r["trials"],
                         extra={"Correct grid overlooked":d["missed_available"],"Valid only in second group":d["second_half_only"],
                                "Exact reference available":f"{x['available']['pct']:.3f}%",
                                "Reader fits":"17, 53, 79, 107","Peak allocated":f"{max(t['peak_bytes'] for t in tm)/1e9:.2f} GB",
                                "Work":"8 starts × 42 steps","Anchor order":"17, 53"}))
    contrasts=b["metrics"]["strict"]["contrasts"]
    pairs=[comp("mixed",k,contrasts["mixed-"+k]["selected"],
                "Primary · Same eight starts and the same reader. Only the second checkpoint changes." if k=="two" else
                "Secondary · Family of two comparisons, after primary success.") for k in ("two","joint","split")]
    return record(folder,"mixed","Mixing checkpoints","Can a weaker solver contribute routes that two continued models miss?",
        "Assign the first four starts to a continued EBR. Change only the weights for the last four. A learned reader selects a complete grid. The two groups cannot send each other messages.",
        "No new training. The released checkpoint and two continued fits share ancestry. Four existing readers are evaluated separately.",
        "8,192 new generated mazes. Two anchor fits × four readers. Match every starting state and noise draw. Time standalone deployments on a GH200 with batches of 16. Resample whole batches.",
        "Keeping the release for four of eight attempts improved valid routes at similar cost to two continued models.",
        "The first four attempts failed on 585 panels. The released model filled 365 gaps, the other continued fit 254. Of 711 gains, 703 came from finding a valid route the competing search never produced. Two groups cost about 10% more time than processing a single model jointly.",
        "Exact agreement declined by 1.096 points against two continued models. In 1,529 of 1,806 lost exact matches the reader returned a different valid route. This is a result about these checkpoints, with no learned communication.",
        "Supported",b["layouts"],["mixed","two"],rows,pairs,"mixed continued two split joint reader strict exact panel ms",
        {"Protocol":"PLAN.md","Agreement analysis":"RESCUE.md","Implementation":"engine.py","Job receipt":"evidence/allocation.psv"})


def revision(root,long):
    folder="revision_budget" if long else "answer_revision"
    b=read(root,folder)
    a=b["metrics"]["strict"]
    names={"paired":("Paired editor","A worker sees its probability history and the next worker’s history. A disagreement offers the next worker’s symbol as an alternative."),
           "private":("Private editor","A worker reads only its own attempt twice. The strongest competing symbol in its probability history becomes its alternative."),
           "own":("Paired weights, own input","Give the paired model two copies of its own record during evaluation. No refitting."),
           "displace":("Spatially displaced peer","Move the peer’s record to other locations while keeping the fitted model unchanged."),
           "unlinked":("Unlinked peer history","Keep the peer’s final answer and substitute another worker’s earlier readings."),
           "site_paired":("One edit · pair","Try up to 16 one-cell changes using the next worker’s symbols and keep one per worker."),
           "site_private":("One edit · private","Try up to 16 one-cell changes from each worker’s own history. Some proposals alter supplied cells, which the strict metric disallows."),
           "site_all_peers":("One edit · four starts","Allow alternatives from all three other workers. Keep only the best one-cell edit per worker.")}
    rows=[]
    keyorder=(["paired_16000","private_16000","paired_8000","private_8000"] if long else ["paired","private"])+[f"width{k}" for k in range(8,13)]
    if not long:
        keyorder+=["own","unlinked","displace","site_paired","site_private","site_all_peers"]
    for k in keyorder:
        d=a["rates"][k]
        r=d["selected"]
        fields={}
        if k.startswith("width"):
            w=int(k[5:])
            name=f"{w} ordinary starts"
            detail="Retain eight independent starts at 42 steps and return the highest ranked grid."
            if w>8:
                detail=f"Append {w-8} fresh attempt"+("s" if w>9 else "")+" to the identical original eight. Score all eligible grids."
            fields["Solver steps"]=w*42
        else:
            arm=k.split("_")[0] if long else k
            name,detail=names[arm]
            if long:
                name+=" · "+str(int(k.split("_")[1])//1000)+"k"
            fields["Solver steps"]=336
        fields["Overlooked solutions"]=d["overlooked"]["total"] if long else d["overlooked"]
        fields["New panels with a solution"]=d["available"]["count"]-a["rates"]["width8"]["available"]["count"]
        fields["Fit order"]="17, 53"
        if long and not k.startswith("width"):
            m=a["mechanics"][k]
            fields.update({"Multiple cells changed in rescues":m["on_empty"]["multisite"]["selected"]["total"],
                           "Rescues on distinct mazes":m["rescued_on_empty"]["distinct_layouts"],
                           "Originally valid answers displaced":m["displaced"]["total"]})
        if not long and not k.startswith("width"):
            m=b["mechanics"]["methods"][k]
            fields.update({"New valid draft returned":m["selected_on_empty"],"Failed workers changed an answer":m["changed_workers"],
                           "Originally valid answers displaced":m["selected_success_displaced"]})
        timings=[t["standalone"][k] for t in b.get("timing",[]) if k in t["standalone"]]
        if timings:
            fields["Peak extra allocation"]=f"{max(v['peak_extra_bytes'] for v in timings)/1e9:.2f} GB"
        rows.append(dict(id=k,name=name,detail=detail,strict=r["pct"],exact=b["metrics"]["exact"]["rates"][k]["selected"]["pct"],
                         ms=mean(t["ms_per_layout"] for t in timings) if timings else None,count=r["count"],total=2*b["layouts"],
                         seeds=r["by_seed_pct"],available=d["available"]["pct"],extra=fields))
    docs={"Training plan":"PLAN.md" if long else "LOCK.md","Evaluation":"EVALUATION.md","Training data":"evidence/training.json",
          "Endpoint agreement":"DIVERSITY.md","Scoring jobs":"evidence/eval/allocation.psv"}
    if long:
        assert b["primary_pass"]
        for budget in ("16000","8000"):
            parts=[r for r in rows if r["id"].endswith("_"+budget)]
            rows.append(dict(id="mean"+budget,name="Both editors · "+str(int(budget)//1000)+"k",
                    detail="Primary estimate. Average both editors and both solver fits for each layout. Each individual deployment returns its own answer.",
                    **{f:mean(r[f] for r in parts) for f in ("strict","exact","available")},
                    count=sum(r["count"] for r in parts),total=sum(r["total"] for r in parts),
                    seeds=[mean(r["seeds"][i] for r in parts) for i in range(2)],
                    extra={"Trainable weights per editor":"137,768","Solver fits":"17, 53","Schedules":budget+" updates"}))
        pairs=[comp("mean16000","mean8000",b["primary"],"Primary · Each layout contributes the mean of four paired differences.")]
        pairs+= [comp(*key.split("-"),a["selected"][key],"Secondary · Same input and solver draws.") for key in
                 ["private_16000-private_8000","paired_16000-paired_8000","paired_16000-private_16000","paired_8000-private_8000",
                  "private_16000-width8","private_16000-width12","paired_16000-width8","paired_16000-width12"]]
        return record(folder,"budget","Longer editor training","Does a longer training schedule let the editor recover more failed searches?",
            "Keep the solver, four revision rounds and answer reader fixed. Train each editor from scratch for 16,000 updates with a longer cosine schedule. Compare with the original 8,000 updates.",
            "Both budgets start from the same initialization per seed and see the same first 8,000 batches. Each update uses eight layouts. Targets are complete verified solutions. The final exponential moving average is used without checkpoint selection.",
            "16,384 new generated mazes. Two editor types × two solver fits. Average within layout before 20,000 paired resamples. The primary test needs a positive lower bound and both editor and solver averages positive.",
            "More training improved both editors. They tied at 98.471% with and without a peer.",
            "Each longer model recovered 335 of 833 searches with no valid original. They shared 309 recoveries and each had 26 unique ones. All 180 wins and 13 losses versus the shorter schedule came from changes in the answers available to the reader. Among 191 unanimous wrong searches only one was repaired.",
            "The learning rate schedule changed with the training horizon. No new standalone timing was measured. The tie leaves the value of exchanging histories unresolved.",
            "Supported",b["layouts"],["mean16000","mean8000"],rows,pairs,
            "editor private paired shortfit longfit noenergy worker ema panel uncertainty",docs)
    assert not b["primary_pass"]
    supplement=read(root,folder,"private_comparison")["metrics"]["strict"]["private_minus"]
    pairs=[comp(*key.split("-"),a["contrasts"][key],("Primary · Equally trained editors." if key=="paired-private" else "Descriptive · The primary comparison failed."))
           for key in ["paired-private","private-width8","paired-width8","paired-own","paired-displace","paired-unlinked"]]
    pairs.extend(comp("private",k,v["selected"],"Exploratory · Private editor versus more starts or single-cell search.")
                 for k,v in supplement.items() if not k.startswith("packed") and k!="width8")
    return record(folder,"editor","Four rounds of revision","Does a second attempt’s history help repair a wrong answer?",
        "Keep all eight original answers. Give four workers the first four histories at steps 18, 30 and 42. A 137,768-parameter editor updates a draft through four rounds of local convolution and global attention. A private worker sees its own history. A paired worker also sees a peer. A frozen reader chooses one of twelve whole answers.",
        "Use the nearest complete verified training solution, including the reference, as the target. Train each editor for 8,000 updates in batches of eight with the same data order and initialization in each solver fit.",
        "16,384 new generated mazes. Each of two continued EBR fits has its own editor and reader. Resample layouts jointly. Time complete deployments in batches of 16. Wider baselines use simultaneous timing and a shared eight-start prefix for scoring.",
        "The private editor added 289 successes with no strict losses. Supplying another history hurt at this budget.",
        "Private revision cost about 0.54 ms per maze over eight starts. It recovered 289 of 806 failed searches, changing multiple cells in 204. Against the private model the paired version won 15 and lost 65. The reader overlooked no valid option under either editor.",
        "The primary claim was about peer information. Private revision versus wider search is exploratory. One-site methods retain one draft per anchor and can discard correct edits. Some violate input preservation.",
        "Unsupported",b["layouts"],["paired","private"],rows,pairs,
        "editor paired private site shortfit noenergy strict panel availability ms",
        {**docs,"Private comparisons":"PRIVATE.md","Private evidence":"evidence/private_comparison.json"})


def native(root):
    folder="native_comparison"
    b=read(root,folder)
    diag=read(root,folder,"diagnostic")
    methods={"terminal":("Terminal energy","Minimum energy over eight final grids at step 168."),
             "archive":("Archive energy","Minimum energy among all 24 grids saved at 42, 84 and 168."),
             "full":("Full reader","A trained individual reader scores the same 24 grids. Return its highest score."),
             "short":("Early reader","Score the eight attempts only at step 42."),
             "energy42":("Early energy","Pick the lowest energy among the eight grids at 42."),
             "first168":("First attempt","Return just the first final grid from the joint bank. It was not timed on its own."),
             "mode":("Most frequent grid","Pick the most frequent complete grid. Break ties with mean confidence and then earliest slot."),
             "mean":("Mean probability","Rank by mean probability of the emitted symbol on original blanks."),
             "logmean":("Mean log probability","Rank by mean log probability over original blanks."),
             "weakest":("Weakest confidence","Prefer the highest minimum probability on original blanks."),
             "entropy":("Lowest entropy","Prefer low average uncertainty over the symbol distributions."),
             "medoid":("Hamming medoid","Select the existing grid with the fewest total mismatches to all candidates."),
             "consensus":("Probability consensus","Score a grid against probabilities pooled across attempts. Return a complete proposed grid.")}
    rows=[]; pairs=[]
    for fam,lab in (("continued","Continued"),("released","Released")):
        a=b["metrics"]["strict"][fam]
        c=b["confidence"][fam]["archive"]
        def rate(key,metric):
            if key in a["rates"]:
                return b["metrics"][metric][fam]["rates"][key]
            return c[metric]["rates"][key]
        for k,(name,description) in methods.items():
            r=rate(k,"strict")
            bank="terminal" if k=="terminal" else "early" if k in ("short","energy42") else "archive"
            available=a["availability"][bank]["pct"] if k!="first168" else r["pct"]
            t=[v["timing"]["standalone"][k] for v in b["deployments"][fam].values() if k in v["timing"]["standalone"]]
            rows.append(dict(id=fam+"_"+k,name=lab+" · "+name,detail=description,strict=r["pct"],
                             exact=rate(k,"exact")["pct"],available=available,count=r["successes"],total=r["decisions"],
                             ms=mean(z["ms_per_layout"] for z in t) if t else None, seeds=r["stream_pct"],
                             extra={"EBR weights":lab,"Random streams":"17, 53","Eligible grids":1 if k=="first168" else 8 if bank!="archive" else 24,
                                    "Rankings per stream":r["decisions"]//(2*b["layouts"]),"Reader training":"9,600 updates" if k in ("full","short") else "Fixed rule"}))
        for k,d in c["strict"]["reader_minus"].items():
            if k=="energy":continue
            pairs.append(comp(fam+"_full",fam+"_"+k,d,"Descriptive · Same 24 candidate grids."))
        for k in ("full-archive","archive-terminal","full-terminal","short-archive","full-short"):
            left,right=k.split("-")
            pairs.append(comp(fam+"_"+left,fam+"_"+right,a["contrasts"][k],"Retrospective · Same solver and original starts."))
    pairs.insert(0,comp("continued_full","released_terminal",diag["metrics"]["strict"]["common_descent_budget"]["continued_full_minus_released_terminal"],
                        "Overall change · Includes extra training, earlier readings and learned selection."))
    pairs.append(comp("continued_terminal","released_terminal",b["metrics"]["strict"]["continued_minus_released"]["terminal"],"Only the checkpoint changes."))
    return record(folder,"baseline","The 98.625% result","How much of the gain comes from training, saved answers and ranking?",
       "Start from released EBR. Continue training for 12,000 updates, then retain readings at 42, 84 and 168. Compare eight fixed scoring rules and a trained reader on identical proposals.",
       "Two continued fits share the released ancestor. Each of four independently fitted readers learned from correctness labels. A deployment uses one reader.",
       "Replay of 8,192 generated mazes from the earlier allocation study. All 131,072 early and full decisions reproduced. Uncertainty resamples 512 whole batches of 16. The timing column uses only the replay.",
       "The released baseline scored 96.191%. The full system scored 98.625%. Choosing the most frequent grid scored 97.406%.",
       "Terminal energy rose to 96.802% with continued training. Including earlier grids raised energy selection to 96.967%. Over the same 24 grids the reader beat frequency by 1.219 points. Of its 901 remaining errors, 884 had no correct option.",
       "The overall gap combines three changes. This reused cohort supports attribution. The original full-depth run took 171.64 ms per maze. Its separate replay took 177.76 ms.",
       "Exploratory",b["layouts"],["continued_full","continued_mode"],rows,pairs,
       "ebr continued archive energy reader mode depth strict ms",
       {"Replay":"README.md","Fixed rules":"CONFIDENCE.md","Diagnostics":"evidence/diagnostic.json","Timing":"evidence/allocation.psv"})


def current(root):
    return [mix(root),revision(root,True),revision(root,False),native(root)]
