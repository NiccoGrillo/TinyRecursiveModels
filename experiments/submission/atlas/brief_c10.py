"""Direct C10 reference and reader accounting. Never publish a score from job status."""
from datetime import datetime
import json
from statistics import mean

from .brief_c8 import _manifest, _sha


ARMS = ("static","board","codes","slots")
LABELS = dict(original="EBR · eight ordinary starts", slots="Slots · four maze-specific queries",
              static="Static · one fixed query", board="Board · one maze-specific query",
              codes="Codes · four fixed queries", next="EBR seeds 17 + 53", previous="EBR seeds 17 + 107",
              delayed="Delay changes to step 8", guard="Protect by stability", random="Protect at random",
              shuffle="Supply another maze")


def check(ok,reason):
    if not ok:
        raise ValueError("C10 notebook verification failed. "+reason)


def pct(a,b):
    return f"{100*a/b:.2f}%" if b else "—"


def interval(c):
    bounds=c["paired_ci95_pp"]
    tail=(f'95% interval {bounds[0]:+.2f} to {bounds[1]:+.2f}'
          if bounds is not None else 'interval unavailable')
    return f'{c["change_pp"]:+.2f} points ({tail})'


def row(label,n,found,returned,ms):
    check(0<=returned<=found<=n and n>0 and 0<ms<10000,"invalid row")
    return f"""<tr><th scope="row">{label}</th><td>{pct(found,n)}</td><td><b>{pct(returned,n)}</b></td>
      <td>{returned:,} / {found:,} ({pct(returned,found)})</td><td>{found-returned:,}</td><td>{ms:.2f}</td></tr>"""


def table(body):
    return f"""<div class="scroll" tabindex="0" role="region" aria-label="Strict Maze-Hard solutions and retrieval">
      <table class="wide"><thead><tr><th scope="col">Eight attempts</th><th scope="col">Found</th>
      <th scope="col">Returned</th><th scope="col">Retrieved when available</th>
      <th scope="col">Missed</th><th scope="col">ms / maze</th></tr></thead><tbody>{body}</tbody></table></div>"""


def reference(root):
    folder=root/'experiments/normalized/evidence'
    path=folder/'c9_results.json'
    if not path.is_file():
        return ''
    # The C9 section independently verifies the same receipts before rendering.
    d=json.loads(path.read_bytes())
    original=d["by_seed"]["17"]
    timings=[r["timing"]["live"] for r in d["deployment"]["records"] if r["name"]=="17"]
    check(len(timings)==3,"baseline timing")
    rows=[]
    for name,label,policies in (("original","EBR seed 17",("original",)),
                                ("ensemble","EBR 17 + a second solver",("next","previous"))):
        a=original[name]
        check(a["n"]==3000*len(policies),"reference denominator")
        ms=mean(t[k]["ms_per_layout"]["total"] for t in timings for k in policies)
        rows.append(row(label,a["n"],a["correct"]["available"][1],a["correct"]["local"][1],ms))
    return f"""<details class="fold" id="c10-reference"><summary>Which scores should C10 beat?</summary>
      <p>These are earlier <b>C9 control runs</b> on the same 1,000 Maze-Hard test mazes. We isolate the original solver trained with seed 17 because that exact solver supplies C10’s weights. The main C9 table averages across three training seeds.</p>
      {table(''.join(rows))}
      <p>The first row uses the same EBR for all eight starts. Three noise draws per maze give 3,000 decisions. The second keeps the first four starts and uses a separately trained EBR for four more. It pools two pairings, one with seed 53 and one with 107, giving 6,000 decisions. Each decision still has only eight attempts.</p>
      <p>Found counts any strict solution among the eight. Returned counts the one grid that the seed 17 local reader chose. Both divide by all decisions. Retrieval divides returns by opportunities. Times include selection after 8 × 42 steps on a GH200. C10 reruns both controls.</p>
    </details>"""


def verify(folder,raw):
    d=json.loads(raw)
    run=d["deployment"]
    jobs=json.loads((folder/"c10.json").read_text())["jobs"]
    ids={j["id"]:j for j in jobs}
    check(len(ids)==len(jobs),"duplicate jobs")

    def complete(job,arm,tag):
        j=ids[job]
        check(j["verified"] is True and not j.get("error") and j["state"]=="COMPLETED"
              and j["exit"]=="0:0" and j["stage"]=="complete" and j["arm"]==arm
              and j["tag"]==tag and j["code"]==_sha((folder/(tag+".sha256")).read_bytes()),
              "job integrity")
        return j

    ev=complete(run["job"],"score","c10score1")
    check(_sha(raw)==ev["aggregate"] and run["code"]==ev["code"]
          and ev["sealed"]==d["sealed"]==_sha((json.dumps(run,indent=2,allow_nan=False)+"\n").encode())
          and run["fit_code"]==_manifest(folder/"c10score1.sha256")["fit.txt"]
          and ev["parents"]==":".join(x["job"] for x in run["fits"]),"source or receipt")
    for f,arm in zip(run["fits"],ARMS,strict=True):
        j=complete(f["job"],arm,"c10fit1")
        check(f["arm"]==arm and f["steps"]==j["step"]==j["checkpoint_step"]==50000
              and j["seed"]==17 and j["weights"]==f["weights"] and j["ema"]==f["ema"]
              and f["initial"]==j["initial"]==run["fits"][0]["initial"]
              and j["receipts"]==f["source"] and j["code"]==run["fit_code"]
              and j["final_anchor"]==f["anchor"]==run["fits"][0]["anchor"]
              and j["parameters"]==f["parameters"]==dict(native=1773064,extra=46976,total=1820040),
              "generator receipt")
    a3=json.loads((folder/"score.json").read_text())["deployment"]
    check(run["reader"]==a3["fits"][0]["readers"]["local"] and run["reader_source"]==a3["training_sha"]
          and run["reader_job"]==a3["train"] and run["test"]==a3["test"]
          and all(all(x[k]==y[k] for k in ("seed","status","job","solver"))
                  for x,y in zip(run["anchors"],a3["fits"],strict=True)),"solver or reader changed")
    check(d["stage"]=="C10" and d["task"]=="Maze-Hard" and d["layouts"]==1000
          and d["draws"]==3 and d["protected_grades_match"] and d["replay"]["matches"]
          and d["primary"]=="slots_vs_original" and d["endpoint"]=="strict"
          and (run["seed"],run["depth"],run["serial_depth"],run["steps"])==(17,42,84,336)
          and [r["repeat"] for r in run["records"]]==[0,1,2] and "GH200" in run["environment"]["gpu"],
          "comparison or native replay")
    times={}
    for k in LABELS:
        q=d["rates"][k]["strict"]
        local=q["readers"]["local"]
        n,a,b=q["n"],q["available"],local["returned"]
        check(n==3000 and 0<=b<=a<=n and local["missed"]==a-b and
              sum(q["available_by_draw"])==a and sum(local["returned_by_draw"])==b and
              local["retrieval_pct"]==(round(100*b/a,6) if a else None),"reader counts")
        times[k]=mean(r["timing"]["live"][k]["ms_per_layout"]["total"] for r in run["records"])
    return d,times,datetime.fromisoformat(ev["end"]).strftime("%d %b %Y")


def rescues(d):
    """Same first four, then four alternative starts. Both readers see the same grids."""
    baseline = d["rates"]["original"]["strict"]
    n, misses = baseline["n"], baseline["first_four"]["misses"]
    rows = []
    for key in ("original", "slots", "next", "previous"):
        q = d["rates"][key]["strict"]
        first = q["first_four"]
        found = first["rescued"]
        check(first["misses"] == misses and first["available"] == n - misses
              and found == q["available"] - first["available"] and 0 <= found <= misses,
              "protected group")
        cells = []
        for mode in ("local", "constant"):
            reader = q["readers"][mode]
            rescued = reader["first_four_miss_returned"]
            lost = first["available"] - (reader["returned"] - rescued)
            check(0 <= rescued <= found and 0 <= lost <= first["available"]
                  and lost + found - rescued == reader["missed"], "rescue breakdown")
            cells.append(f'<td>{rescued}</td><td>{lost}</td><td>{pct(reader["returned"], n)}</td>')
        rows.append(f'<tr><th scope="row">{LABELS[key]}</th><td>{found}</td>{"".join(cells)}</tr>')
    return f"""<p>On <b>{misses:,} decisions</b> the first four unchanged attempts all failed. A rescue means the last four supplied a valid route. We count how often the reader returned one. A miss here means it failed despite a valid route in the first four on the other {n-misses:,} decisions.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="Rescues and reader energy control">
        <table class="wide"><thead><tr><th rowspan="2" scope="col">Eight attempts</th><th rowspan="2" scope="col">Rescues found</th>
        <th colspan="3" scope="colgroup">Original reader</th><th colspan="3" scope="colgroup">Same reader with constant energy</th></tr>
        <tr>{('<th scope="col">Rescues returned</th><th scope="col">Misses on first four</th><th scope="col">Overall strict</th>')*2}</tr></thead>
        <tbody>{''.join(rows)}</tbody></table></div>
      <p class="caption">Overall strict divides successful returns by all {n:,} decisions. The secondary test fixes every energy at 600 on the same grids. This changes reader inputs and which copy represents duplicate answers. It has no separate live timing.</p>"""


def render(d,times,date):
    def board(keys):
        rows=[]
        for k in keys:
            q=d["rates"][k]["strict"]
            rows.append(row(LABELS[k],q["n"],q["available"],q["readers"]["local"]["returned"],times[k]))
        return table(''.join(rows))

    c=d["contrasts"]["slots_vs_original"]["strict"]
    found=c["available"]
    reader=c["readers"]["local"]
    switched=reader["switches"]
    both=switched["common_available"]
    exact=d["rates"]["slots"]["exact"]
    late=d["diagnostic"]["late"]["21"]["policies"]
    guard=d["diagnostic"]["contrasts"]["guard_vs_random"]["available"]
    pool=d["diagnostic"]["fixed_pool"]["available"]
    return f"""<div class="latest" id="c10-results">
      <div class="eyebrow">Maze-Hard · C10 · seed 17 · {date}</div>
      <h1>Can learned alternatives help the reader solve more mazes?</h1>
      <p class="lead">We kept four of eight attempts untouched. Slots lets the maze and a different learned query guide each of the other four. The baseline uses the original EBR for every attempt with identical starts and noise. The same frozen local reader chooses one grid. Each EBR trained for 50,000 updates on 1,000 Maze-Hard training mazes. Slots adds 50,000 generator updates with EBR frozen.</p>
      {board(("original","slots","next","previous"))}
      <p class="caption">Any shortest route preserving all other cells is strict. Found and returned divide by 3,000 decisions per row, from three draws on the same 1,000 test mazes. The last two rows pair four attempts from each of two separately trained solvers. Every row uses eight attempts of 42 steps, 336 total. Two groups run in sequence for 84 sequential steps. GH200 time includes the reader at batch size 16.</p>
      <p>Against ordinary EBR, Slots found strict solutions on {found['gains']} additional decisions and lost them on {found['losses']}. Availability changed by <b>{interval(found)}</b>. Strict returns changed by <b>{interval(reader['returned'])}</b>. Intervals resample whole mazes for one training seed.</p>
      <details class="fold"><summary>Did the reader use the extra opportunities?</summary>
        <p>It retrieved {switched['newly_available_returned']} of {switched['newly_available']} newly available solutions. The original reader had returned {switched['lost_available_returned']} of {switched['lost_available']} solutions that disappeared. Where both methods offered a solution, the new panel helped the reader {both['gains']} times and hurt it {both['losses']} times.</p>
        {rescues(d)}
        <p>On exact reference match, Slots supplied {exact['available']:,} solutions and returned {exact['readers']['local']['returned']:,} of 3,000.</p>
      </details>
      <details class="fold"><summary>Do the maze and different queries help?</summary>
        <p>Static and Codes replace maze input to the generator with a uniform field. Static and Board repeat one query. The solver always sees the real maze. The last row gives only the generator a different maze.</p>
        {board(("static","board","codes","slots","shuffle"))}
        <p>Grouping four different queries together supplied a strict solution in {pool['current']:,} of {pool['n']:,} decisions. Repeating one query supplied one in {pool['original']:,}. We regrouped the same proposals and kept all draws for each maze together. The difference was {interval(pool)}.</p>
      </details>
      <details class="fold"><summary>Which interventions preserve late solutions?</summary>
        <p>After seven ordinary steps, delayed changes all four extra attempts. The other policies leave one attempt alone and stop modifying a second after step 21, using either the smallest relative movement or random choice.</p>
        {board(("slots","delayed","guard","random"))}
        <p>Protecting by stability changed availability by {interval(guard)} against random. Consider ordinary attempts that were unsolved at step 21 and solved at step 42. A change to such a late success left all eight attempts without a solution on {late['slots']['panels_losing_last_solution']} decisions with Slots, {late['guard']['panels_losing_last_solution']} with stability and {late['random']['panels_losing_last_solution']} with random protection.</p>
      </details>
      <p class="small"><a href="#next">Generator training, inference and run details →</a></p>
    </div>"""


def result(root):
    folder=root/'experiments/normalized/evidence'
    path=folder/'c10_results.json'
    if not path.is_file():
        return ''
    return render(*verify(folder,path.read_bytes()))
