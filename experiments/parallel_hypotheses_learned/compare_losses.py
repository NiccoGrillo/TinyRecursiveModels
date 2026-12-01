"""Pair fit histories and validate the initialization for the calibration objective audit."""
import argparse
import gzip
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("stable",type=Path)
    a = p.parse_args()
    stable = json.loads(a.stable.read_text())
    out = {}
    for arm,trials in stable.items():
        out[arm] = []
        for rec in trials:
            with gzip.open(a.archive/f"sudoku-{arm}-seed-{rec['seed']}.json.gz","rt") as f:
                soft = json.load(f)
            assert list(rec["rates"]) == list(soft["rates"])
            left = [r for r in soft["history"] if r["step"]<=384]
            right = rec["history"]
            assert [r["step"] for r in left] == [r["step"] for r in right] == [0,96,192,288,384]
            assert left[0]["cal_exact"] == right[0]["cal_exact"]
            if abs(left[0]["cal_ce"]-right[0]["cal_ce"])>1e-5:
                raise ValueError("Initial calibration forward differs across loss runs")
            out[arm].append(dict(seed=rec["seed"],steps=[r["step"] for r in right],
                                 softmax_exact=[r["cal_exact"] for r in left],
                                 stablemax_exact=[r["cal_exact"] for r in right]))
    (a.archive/"loss-control-summary.json").write_text(json.dumps(out,indent=2)+"\n")
    (a.archive/"loss-control.json.gz").write_bytes(gzip.compress(a.stable.read_bytes(),mtime=0))


if __name__ == "__main__":
    main()
