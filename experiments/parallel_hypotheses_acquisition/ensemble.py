"""Ablate cross-world features of the matched digit-relabelled ensemble."""
import argparse
import json
from pathlib import Path

import torch
from . import study as s


@torch.inference_mode()
def ensemble_features(adapter, inputs, device):
    features = []
    for x in inputs.to(device).split(8):
        batch = s.batch_for(torch.cat((x, s.shift_tokens(x))))
        _, z = s.steps(adapter, adapter.initial(batch), batch, 12)
        p, shifted = s.digit_probs(z).split(len(x))
        q = shifted.index_select(-1, (torch.arange(9, device=device) + 1) % 9)
        features.append(s.features(p, q).cpu())
    return torch.cat(features)


def main():
    parser = argparse.ArgumentParser()
    for key in ("weights", "config", "data", "run"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    assert s.sha(args.weights) == s.WEIGHT_SHA
    adapter = s.load_adapter(args.weights, args.config, device)
    raw, _ = s.records(args.data / "training-worlds-private.json", s.WORLD / "training-manifest.json")
    x = s.inputs_only(raw)
    fit = ensemble_features(adapter, x, device).clone()
    truth = s.oracle_worlds(raw)
    changed = truth[:, 0] != truth[:, 1]
    heads = {}
    pretrained = args.data / "acq-frozen-heads.pt"
    assert s.sha(pretrained) == "29aa82e8979668cc8aa28295ea87c21ae85c56f4f5b3253cea32d80c2261dc14"
    frozen = torch.load(pretrained, map_location="cpu", weights_only=True)
    for seed in s.SEEDS:
        torch.manual_seed(seed)
        h = s.Scorer()
        state = dict(head=h, arm="no_disagreement", seed=seed, step=0, curve=[], seconds=0.,
                     opt=torch.optim.AdamW(h.parameters(), lr=.003),
                     rng=torch.Generator().manual_seed(seed + 9841))
        s.advance(state, {"hypothesis": fit}, x == 1, changed, 256)
        full = s.Scorer()
        full.load_state_dict(frozen[f"ensemble-{seed}"])
        heads[seed] = full, h
    report = {}
    for tag, prefix in (("discovery", ""), ("fresh", "new-")):
        rows, ids = s.records(args.data / (prefix + "worlds-private.json"), s.WORLD / (prefix + "manifest.json"))
        x = s.inputs_only(rows)
        bank = ensemble_features(adapter, x, device)
        blank = x == 1
        # Features 0 and 3 are min and max entropy; 6 is total variation.
        choices = {k: v.masked_fill(~blank, -torch.inf).argmax(1) for k, v in
                   (("tv", bank[:, :, 6]), ("entropy", bank[:, :, 0] + bank[:, :, 3]))}
        confidence = s.head_input({"hypothesis": bank}, "no_disagreement")
        rotated = s.permute_agreement(bank, blank)
        with torch.no_grad():
            for seed, (full, h) in heads.items():
                for name, head, f in (("ensemble", full, bank), ("confidence", h, confidence),
                                      ("misaligned", full, rotated)):
                    choices[f"{name}-{seed}"] = s.score_choice(head, f, blank)
        truth = s.oracle_worlds(rows)
        answers, _ = s.answer(adapter, x, truth, choices, device, 8)
        report[tag] = [dict(id=key, policies={k:dict(cell=int(q[i]),
            informative=bool(truth[i, 0, q[i]] != truth[i, 1, q[i]]), exact=answers[i, int(q[i])])
            for k, q in choices.items()}) for i, key in enumerate(ids)]
    (args.run / "result.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
