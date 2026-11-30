"""Fresh, frozen-policy comparison with a train-only answer-reset readout."""
import argparse
import json
from pathlib import Path

import torch

from . import study as s


def main():
    parser = argparse.ArgumentParser()
    for key in ("weights", "config", "data", "training", "heads", "run"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert s.sha(args.weights) == s.WEIGHT_SHA
    assert s.sha(args.heads) == "29aa82e8979668cc8aa28295ea87c21ae85c56f4f5b3253cea32d80c2261dc14"
    train, train_ids = s.records(args.training, s.WORLD / "training-manifest.json")
    dev, ids = s.records(args.data, s.WORLD / "new-manifest.json")
    assert len(dev) == 128 and set(train_ids).isdisjoint(ids)
    adapter = s.load_adapter(args.weights, args.config, device)
    x, xt = s.inputs_only(dev), s.inputs_only(train)
    bank, pivot, _ = s.extract(adapter, x, device, 8)
    repaired, check, _ = s.extract(adapter, x, device, 8, reset_only=True)
    assert torch.equal(check, pivot)
    fit, _, _ = s.extract(adapter, xt, device, 8, reset_only=True)
    fit = {k: v.clone() for k, v in fit.items()}
    labels = s.oracle_worlds(train)
    changed = labels[:, 0] != labels[:, 1]
    queries = {"initial_pivot": pivot}
    saved = torch.load(args.heads, map_location="cpu", weights_only=True)
    for seed in s.SEEDS:
        for arm in s.HEADS:
            head = s.Scorer()
            head.load_state_dict(saved[f"{arm}-{seed}"])
            with torch.no_grad():
                queries[f"{arm}-{seed}"] = s.score_choice(head, s.head_input(bank, arm), x == 1)
        torch.manual_seed(seed)
        head = s.Scorer()
        state = dict(head=head, arm="hypothesis", seed=seed, step=0, curve=[], seconds=0.,
                     opt=torch.optim.AdamW(head.parameters(), lr=.003),
                     rng=torch.Generator().manual_seed(seed + 9841))
        s.advance(state, fit, xt == 1, changed, 256)
        with torch.no_grad():
            queries[f"reset-{seed}"] = s.score_choice(head, repaired["hypothesis"], x == 1)
    (args.run / "queries.json").write_text(json.dumps({k: v.tolist() for k, v in queries.items()}))
    truth = s.oracle_worlds(dev)
    answers, _ = s.answer(adapter, x, truth, queries, device, 8)
    rows = []
    for i, identifier in enumerate(ids):
        differing = truth[i, 0] != truth[i, 1]
        policies = {}
        for name, selected in queries.items():
            cell = int(selected[i])
            policies[name] = dict(cell=cell, informative=bool(differing[cell]), exact=answers[i, cell])
        rows.append(dict(id=identifier, policies=policies, differences=int(differing.sum()), blanks=int((x[i] == 1).sum())))
    (args.run / "result.json").write_text(json.dumps(dict(rows=rows, heads_sha=s.sha(args.heads),
        data_sha=s.sha(args.data), weights_sha=s.sha(args.weights), source_sha=s.sha(Path(__file__)))))


if __name__ == "__main__":
    main()
