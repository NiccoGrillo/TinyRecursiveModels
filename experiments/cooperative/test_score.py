"""Synthetic-only tests of sealing, replay, grading and the C3 decision rule."""
import hashlib
import json

import numpy as np
import pytest

from . import score as s
from .test_fresh import example


def write(path, data):
    path.write_text(json.dumps(data,allow_nan=False))
    return s.digest(path)


def layout(i):
    x, y = example(True)
    # Vary five isolated squares far from the two tied routes.
    x, y = list(x), list(y)
    for bit in range(5):
        if i & (1 << bit):
            x[820+2*bit] = y[820+2*bit] = " "
    return "".join(x), "".join(y)


def model_files(root, seed, code):
    bank, origin = s.cache(seed)
    fits = {}
    for j, arm in enumerate(s.TRAINED):
        job = str(1000+j)
        path = root/"jobs"/str(seed)/job
        path.mkdir(parents=True)
        model = hashlib.sha256(f"{arm}-{seed}".encode()).hexdigest()
        cfg = dict(arm=arm, seed=seed, code=code, steps=6000, reader=s.READERS[seed],
                   cache=bank, origin=origin, batch=4, warm=300, ema=.995, peak=[.00035,.000003])
        write(path/"config.json",cfg)
        write(path/"done.json",dict(seconds=3840.,seed=seed,arm=arm,step=6000,sha256=model))
        fits[arm] = dict(checkpoint=model, job=job, step=6000)
    return dict(fits=fits,source_solver=origin["solver"],reader=s.READERS[seed],source_cache=bank)


def synthetic_arrays(start, end, seed):
    ids = np.arange(start,end)
    n,m = len(ids),len(s.METHODS)
    grid = np.empty((n,m,8,900),np.uint8)
    score = np.zeros((n,m,8),np.float32)
    for i, index in enumerate(ids):
        x,y = layout(int(index))
        grid[i] = np.frombuffer(x.encode().translate(s.TOKENS),np.uint8)
        exact = np.frombuffer(y.encode().translate(s.TOKENS),np.uint8)
        other = exact.copy()
        other[1],other[30] = 5,2
        if index < 4:
            grid[i,:,0] = exact
            score[i,:,0] = 1
        if index < 2:
            score[i,s.METHODS.index("private"),4] = 2
            grid[i,s.METHODS.index("private"),4,1] = 5
        if 4 <= index < 24:
            grid[i,s.METHODS.index("linked"),4] = other if index < 8 else exact
            score[i,s.METHODS.index("linked"),4] = 2
        if 4 <= index < 8:
            grid[i,s.METHODS.index("single"),4] = exact
            score[i,s.METHODS.index("single"),4] = 2
    identical = (grid[:,:,:,None] == grid[:,:,None,:]).all(-1)
    keep = ~np.tril(identical, -1).any(-1)
    choice = np.where(keep,score,-np.inf).argmax(-1).astype(np.uint8)
    return dict(grid=grid,score=score,keep=keep,choice=choice,indices=ids,
                methods=np.array(s.METHODS),support=np.zeros((n,m,2,4),np.uint8),
                rms=np.zeros((n,m,2,4),np.float32),recipient_selected=choice>=4,
                recipient_changed=(grid[:,:,4:] != grid[:,:1,4:]).any(-1),
                draws=np.array([s.fresh.draws(seed,j) for j in range(start//16,end//16)]))


def reseal(path):
    return write(path/"sealed.json",dict(frozen=s.digest(path/"frozen.json"),
                  predictions=s.digest(path/"predictions.npz"),timing=s.digest(path/"timing.json"),
                  inference_only=True,protected_parity=True,replay_parity=True))


@pytest.fixture
def campaign(tmp_path,monkeypatch):
    n = 32
    for mod in (s,s.ev,s.fresh):
        monkeypatch.setattr(mod,"COUNT",n)
    test = tmp_path/"test.csv"
    questions = tmp_path/"questions.bin"
    pairs = [layout(i) for i in range(n)]
    test.write_text("source,question,answer,rating\n"+"".join(
        f",{x},{y},124\n" for x,y in pairs))
    questions.write_bytes("".join(x for x,_ in pairs).encode())
    meta = dict(draws=s.fresh.draw_manifest(),d4_disjoint=True,
                test=dict(rows=n,seed=62092117,sha256=s.digest(test)),
                questions_sha256=s.digest(questions))
    fresh_sha = write(tmp_path/"fresh.json",meta)
    monkeypatch.setattr(s,"REGISTERED",tmp_path/"fresh.json")
    code = s.training_code(s.STAGE)
    inference = {name:h for name,h in code.items() if name.endswith(".py")}
    inference["evaluate.py"] = s.digest(s.HERE/"evaluate.py")
    runs = []
    for seed, shards in ((17,2),(53,1)):
        models = model_files(tmp_path,seed,code)
        for shard in range(shards):
            path = tmp_path/str(90+len(runs))
            path.mkdir()
            start,end = [16*b for b in s.ev.bounds(shard,shards)]
            spec = dict(job=path.name,seed=seed,shard=shard,shards=shards,batch=16,start=start,
                        stop=end,n=end-start,methods=list(s.METHODS),diagnostic=list(s.ev.SENSITIVITY),
                        steps=336,depth=84,source_steps=42,recipient_steps=42,observations=[[2,4,6],[20,22,24]],
                        release=[18,30],code=inference,models=models,cohort=fresh_sha,
                        questions=s.digest(questions),test=s.digest(test),schedule=meta["draws"],
                        gpu="synthetic GH200",torch="synthetic")
            write(path/"frozen.json",spec)
            clocks = {m:dict(seconds=[.64]*((end-start)//16),extra_bytes=[1000]*((end-start)//16),
                             ms=40.) for m in s.METHODS}
            write(path/"timing.json",clocks)
            np.savez_compressed(path/"predictions.npz",**synthetic_arrays(start,end,seed))
            runs.append((path,reseal(path)))
    return tmp_path,fresh_sha,runs


def test_full_replay_no_raw_data_or_model_calls(campaign):
    root,sha,runs = campaign
    result = s.score(root,sha,runs[::-1],training_root=root)
    assert result["primary_pass"] and result["improved_availability_vs_both"]
    assert result["decisions_per_method"] == 64
    assert result["provenance"]["fit_receipts_checked"]
    linked = result["methods"]["linked"]
    assert linked["strict"]["overall"]["selected"] == 48
    assert linked["exact"]["overall"]["selected"] == 40
    assert linked["strict"]["by_fit"]["17"]["rescues"] == 20
    assert linked["strict"]["overall"]["original_four_empty"] == 56
    assert result["methods"]["private"]["strict"]["overall"]["harms_vs_four"] == 4
    assert result["methods"]["private"]["strict"]["overall"]["missed_available"] == 4
    assert linked["timing"]["overall"]["ms_per_layout"] == pytest.approx(40.)
    assert linked["timing"]["by_fit"]["53"]["batches"] == 2
    stat = result["contrasts"]["linked-single"]["strict"]["selected"]
    assert stat["gains"] == 32 and stat["losses"] == 0 and stat["change_pp"] == 50
    assert stat["ci95_pp"][0] > 0
    text = json.dumps(result,sort_keys=True,allow_nan=False)
    assert str(root) not in text and layout(1)[0] not in text


def test_all_seals_and_fits_required_before_reading_any_answer(campaign,monkeypatch):
    root,sha,runs = campaign
    monkeypatch.setattr(s,"labels",lambda *_:pytest.fail("labels opened too early"))
    with pytest.raises(ValueError,match="coverage"):
        s.score(root,sha,runs[:-1])
    with pytest.raises(ValueError,match="repeated shard"):
        s.score(root,sha,runs+[runs[0]])
    with pytest.raises(ValueError,match="changed seal"):
        s.score(root,sha,runs[:-1]+[(runs[-1][0],"0"*64)])
    done = root/"jobs/53/1000/done.json"
    write(done,dict(s.read(done),sha256="0"*64))
    with pytest.raises(ValueError,match="training receipt"):
        s.score(root,sha,runs,training_root=root)
    (runs[-1][0]/"timing.json").write_text("{}")
    with pytest.raises(ValueError,match="hash"):
        s.score(root,sha,runs)


def test_protocol_and_clock_checks_even_after_resealing(campaign):
    root,sha,runs = campaign
    path = runs[0][0]
    stamp = path/"frozen.json"
    spec = s.read(stamp)
    write(stamp,dict(spec,depth=42))
    with pytest.raises(ValueError,match="protocol"):
        s.score(root,sha,[(path,reseal(path))]+runs[1:])
    write(stamp,spec)
    timing = s.read(path/"timing.json")
    timing["linked"]["ms"] += 1
    write(path/"timing.json",timing)
    with pytest.raises(ValueError,match="timing"):
        s.score(root,sha,[(path,reseal(path))]+runs[1:])


def test_prediction_replay_rejects_misalignment_and_illegal_choices():
    p = synthetic_arrays(0,16,17)
    info = dict(start=0,stop=16,seed=17)
    grid = p.pop("grid")
    s.validate_arrays(p,info)
    s.check_grids(grid,p["keep"],p["recipient_changed"])
    for name,value in (("draws",0),("indices",9),("score",np.nan),("choice",7),("support",73)):
        altered = p[name].copy()
        altered.flat[0] = value
        with pytest.raises(ValueError):
            s.validate_arrays({**p,name:altered},info)
    with pytest.raises(ValueError,match="duplicate"):
        s.check_grids(grid,np.ones_like(p["keep"]),p["recipient_changed"])
    with pytest.raises(ValueError,match="recipient changes"):
        s.check_grids(grid,p["keep"],~p["recipient_changed"])
    grid[0,1,1,0] = 2
    with pytest.raises(ValueError,match="protected"):
        s.check_grids(grid,p["keep"],p["recipient_changed"])


def test_clustered_bootstrap_and_sequential_gates():
    left = np.zeros((2,32),bool)
    left[0,:20] = True
    left[1,20:] = True
    zero = s.paired(left,left[::-1])
    assert zero["degenerate"] and zero["ci95_pp"] is None and not zero["positive"]
    # All layouts have the same averaged effect, even though gains differ across seeds.
    constant = s.paired(left,np.zeros_like(left))
    assert constant["change_pp"] == 50 and not constant["positive"]
    n = len(s.METHODS)
    hits = np.zeros((2,32,n,8),bool)
    hits[:,:24,s.METHODS.index("linked"),4] = True
    hits[:,:24,s.METHODS.index("single"),4] = True
    results = s.summarize({k:hits for k in s.METRICS},np.full((2,32,n),4),
                          np.zeros((2,32),int),np.ones((2,2,n,2)))
    assert results["contrasts"]["linked-private"]["strict"]["selected"]["positive"]
    assert not results["primary_pass"] and not results["fixed_sequence"][1]["confirmatory"]
