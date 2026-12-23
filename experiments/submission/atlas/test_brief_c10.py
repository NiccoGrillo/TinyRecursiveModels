"""Only verified aggregates enter the front page. No synthetic results are published."""
import json
from pathlib import Path
import shutil

import pytest

from experiments.normalized import c10_score
from experiments.normalized.test_c10_diagnostic import blank
from . import brief_c10 as ui


ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/"experiments/normalized/evidence"


def test_prior_comparison_identifies_control_denominators():
    text=ui.reference(ROOT)
    assert "2,824 / 2,867 (98.50%)" in text
    assert "5,745 / 5,856 (98.10%)" in text
    assert "C9 control runs" in text and "second solver" in text
    assert "6,000 decisions" in text and "3,000 decisions" in text


def test_synthetic_verified_render(tmp_path,monkeypatch):
    folder=tmp_path/"experiments/normalized/evidence"
    folder.mkdir(parents=True)
    for name in ("score.json","c10score1.sha256","c10fit1.sha256"):
        shutil.copyfile(SOURCE/name,folder/name)
    a3=json.loads((folder/"score.json").read_text())["deployment"]
    fit,score=map(lambda s:ui._sha((folder/s).read_bytes()),("c10fit1.sha256","c10score1.sha256"))
    jobs=[]
    fits=[]
    for j,k in enumerate(ui.ARMS):
        common=dict(arm=k,parameters=dict(native=1773064,extra=46976,total=1820040),
                    ema=str(j)*64,initial="a"*64,weights="b"*64)
        jobs.append(dict(id=str(j),tag="c10fit1",state="COMPLETED",exit="0:0",stage="complete",
                         verified=True,code=fit,seed=17,step=50000,checkpoint_step=50000,
                         final_anchor="c"*64,receipts="d"*64,**common))
        fits.append(dict(job=str(j),anchor="c"*64,source="d"*64,steps=50000,**common))
    timing=dict(live={k:dict(ms_per_layout=dict(total=55.2)) for k in ui.LABELS})
    run=dict(job="4",fits=fits,code=score,fit_code=fit,depth=42,serial_depth=84,steps=336,
             seed=17,reader=a3["fits"][0]["readers"]["local"],reader_source=a3["training_sha"],
             reader_job=a3["train"],test=a3["test"],anchors=a3["fits"],environment={"gpu":"GH200"},
             records=[dict(repeat=i,timing=timing) for i in range(3)])
    # Fixture deliberately gives all panels the same grids. A passing replay is
    # injected solely to exercise the downstream signed-report rendering path.
    flags,picks,early,masks,_,_=blank()
    flags[:,:,:500,0,:]=True
    picks[:,:,425:,:]=1
    monkeypatch.setattr(c10_score.c10_stats,"DRAWS",200)
    monkeypatch.setattr(c10_score.c10_stats,"CONDITIONAL_DRAWS",200)
    result=c10_score.analyze(flags,picks,early,masks)
    assert not result["replay"]["matches"]
    result["replay"]["matches"]=True
    sealed=ui._sha((json.dumps(run,indent=2)+"\n").encode())
    raw=json.dumps(dict(**result,deployment=run,sealed=sealed)).encode()
    jobs.append(dict(arm="score",id="4",parents="0:1:2:3",state="COMPLETED",verified=True,
                     exit="0:0",stage="complete",tag="c10score1",code=score,aggregate=ui._sha(raw),
                     sealed=sealed,end="2026-12-24T11:00:00"))
    (folder/"c10.json").write_text(json.dumps(dict(jobs=jobs)))
    assert not ui.result(tmp_path)
    (folder/"c10_results.json").write_bytes(raw)
    html=ui.result(tmp_path)
    assert "1,275 / 1,500 (85.00%)" in html and "55.20" in html
    assert "Protect by stability" in html and "returned" in html
    assert "Rescues found" in html and "Same reader with constant energy" in html
    assert "<td>0</td><td>225</td><td>42.50%</td>" in html
    result["rates"]["slots"]["strict"]["readers"]["constant"]["first_four_miss_returned"]=1
    with pytest.raises(ValueError,match="rescue breakdown"):
        ui.rescues(result)
    (folder/"c10_results.json").write_bytes(raw+b" ")
    with pytest.raises(ValueError,match="receipt"):
        ui.result(tmp_path)
    jobs[0]["verified"]=False
    (folder/"c10.json").write_text(json.dumps(dict(jobs=jobs)))
    (folder/"c10_results.json").write_bytes(raw)
    with pytest.raises(ValueError,match="integrity"):
        ui.result(tmp_path)
