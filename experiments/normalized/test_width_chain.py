"""Exercise training → evaluation identity checks and public snapshots on toy files."""
import pytest
import torch

from . import width_score as w, width_snapshot as status


def manifest(path,names):
    path.write_text("".join(f"{w.sha(path.parent/key)}  {key}\n" for key in names))


@pytest.fixture
def chain(tmp_path,monkeypatch):
    folder=tmp_path/"jobs/124"
    bank=folder/"bank"
    bank.mkdir(parents=True)
    src=tmp_path/"src/wfit1"
    src.mkdir(parents=True)
    (tmp_path/"requests.txt").write_text("124 wfit1 seed17 9772335 540\n")
    for path in (src/"hashes.txt",folder/"code.txt"):
        path.write_text("synthetic\n")
    code=w.sha(folder/"code.txt")
    source=dict(job="9772335",seed=17,solver="model",status="status")
    reader=w.selection.LocalReader()
    weights=dict(seed=17,step=9600,clock="blind",code=code)
    torch.save(dict(**weights,reader=reader.state_dict()),folder/"final.pt")
    done=dict(**weights,sha256=w.sha(folder/"final.pt"),job=folder.name,solver_job=source["job"],
              training_only=True,status=source["status"],reader_job="9774300",train_seconds=16,
              replayed_42_batches=10,parameters=sum(p.numel() for p in reader.parameters()),reserved={})
    w.write(folder/"done.json",done)
    panels=[]
    names=["code.txt","final.pt","done.json"]
    manifest(folder/"trained.sha256",names)
    names.extend(["trained.sha256","bank/sealed.json"])
    for r in range(3):
        file=bank/f"panel-{r}.npz"
        file.write_bytes(bytes([r]))
        panels.append(dict(repeat=r,sha256=w.sha(file)))
        names.append(f"bank/{file.name}")
    probe=dict(matched_initial=True,matched_noise=True,mix1_replay=True,
               canonical_endpoint_replay=True,packed_native_replay=True)
    w.write(bank/"sealed.json",dict(job=folder.name,source=source,probe=probe,
            test=w.wb.benchmark.TEST_SHA,code=code,batch=16,rows=1000,panels=panels,
            widths=w.wb.WIDTHS,depths=w.wb.DEPTHS))
    manifest(folder/"receipts.sha256",names)
    monkeypatch.setattr(status,"ROOT",tmp_path)
    return folder,source,code


def test_import_and_clock_reset(chain,monkeypatch):
    folder,source,code=chain
    reader,receipt=w.reader_from(folder,source,code,"cpu")
    assert not reader.clock.any() and not reader.training
    assert all(not p.requires_grad for p in reader.parameters())
    assert receipt["job"]=="124" and receipt["source"]==source
    def completed(*args,**kwargs):
        return "124|ph-w1-seed17|COMPLETED|721|540|start|end|0:0|\n"
    monkeypatch.setattr(status.subprocess,"check_output",completed)
    row,=status.snapshot()["jobs"]
    assert row["verified"] and row["stage"]=="complete" and row["train_step"]==9600
    assert row["weights"]==receipt["reader"]
    (folder/"bank/panel-1.npz").write_bytes(b"edited")
    row,=status.snapshot()["jobs"]
    assert not row["verified"] and "receipt mismatch" in row["error"]


def test_wrong_anchor_hash_or_clock(chain):
    folder,source,code=chain
    for wrong in (dict(source,seed=53),dict(source,job="9772336"),dict(source,solver="wrong")):
        with pytest.raises(ValueError,match="wrong parent"):
            w.reader_from(folder,wrong,code,"cpu")
    with pytest.raises(ValueError,match="wrong parent"):
        w.reader_from(folder,source,"other code","cpu")
    meta=w.read(folder/"done.json")
    w.write(folder/"done.json",dict(meta,clock="unblinded"))
    with pytest.raises(ValueError,match="wrong parent"):
        w.reader_from(folder,source,code,"cpu")


def test_progress_does_not_conflate_stages(chain,monkeypatch):
    folder,_,_=chain
    def running(*args,**kwargs):
        return "124|ph-w1-seed17|RUNNING|240|540|start|Unknown|0:0|\n"
    monkeypatch.setattr(status.subprocess,"check_output",running)
    w.write(folder/"progress.json",dict(stage="complete",step=9600,total=9600))
    w.write(folder/"bank/progress.json",dict(stage="bank",step=24,total=189,eta_minutes=21))
    row,=status.snapshot()["jobs"]
    assert row["stage"]=="bank" and row["step"]==24 and row["train_step"]==9600
    assert row["eta_minutes"]==21 and not row["verified"]
