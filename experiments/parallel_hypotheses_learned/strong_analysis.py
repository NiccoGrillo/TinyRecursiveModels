"""Complete the registered strong comparison after running analyze.py on the four arms."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .analyze import ARMS, SEEDS, paired


def summarize(directory):
    summary = json.loads((directory / "sudoku-summary.json").read_text())
    def read(arm, seed):
        with gzip.open(directory / f"sudoku-{arm}-seed-{seed}.json.gz", "rt") as src:
            return json.load(src)
    records = {a:[read(a,s) for s in SEEDS] for a in ARMS}
    comm = records["communicate"]
    summary["training"] = {
        arm: dict(selected_steps=[r["selected_step"] for r in fits],
                  parameters=fits[0]["trainable"], latency_ms=fits[0]["latency_ms"],
                  gradients_nonzero=[sum(v is not None and v>0 for v in r["first_gradients"].values()) for r in fits],
                  gradient_tensors=len(fits[0]["first_gradients"]))
        for arm,fits in records.items()
    }
    for split in ("dev", "ood"):
        result = summary[split]
        ref = comm[0]["native_ten"][split]
        ids = [r["id"] for r in ref]
        native = np.asarray([r["exact"] for r in ref],dtype=float)
        for arm in records.values():
            for fit in arm:
                assert [r["id"] for r in fit["held"][split]["rows"]] == ids
        exact = np.asarray([[r["exact"] for r in fit["held"][split]["rows"]] for fit in comm],dtype=float)
        idx = np.random.default_rng(8117).integers(len(ids),size=(5000,len(ids)))
        result["paired"]["native_ten"] = paired(exact-native,idx)
        result["native_ten_exact"] = int(native.sum())
        # Partition exploratory coverage by a fixed, independently scored baseline.
        # Preserve gains and regressions separately even when their net is zero.
        result["native_disagreements"] = {}
        for arm,fits in records.items():
            answers = np.asarray([[r["exact"] for r in fit["held"][split]["rows"]] for fit in fits])
            result["native_disagreements"][arm] = dict(
                recovered=np.sum(answers & ~native.astype(bool),axis=1).tolist(),
                lost=np.sum(~answers & native.astype(bool),axis=1).tolist())
        result["performance_gate"] = all(v["mean"]>=.02 and v["interval95"][0]>0 and min(v["by_seed"])>0
                                          for v in result["paired"].values())
        result["peer_use_gate"] = all(result["interventions"][i]["interval95"][0]>0 for i in ("self","donor"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    (directory/"strong-summary.json").write_text(json.dumps(summarize(directory),indent=2)+"\n")
