"""Post-result checks for patch variability, duplicate choices and reference ties."""
import json

import numpy as np

from .report import FIT_SEEDS, HERE, INDEX, collect, contrast, read, report, require


def summary():
    base = HERE.parent/"replication/evidence/jobs/9712073"
    train, score = base/"train/9712073", base/"score/9712073"
    recorded = read(HERE/"evidence/report.json")
    require(recorded == report(train, [score]), "main comparison changed")
    data, _ = collect([score], recorded["fit"]["sha"])
    logs = [json.loads(x) for x in (train/"train.jsonl").read_text().splitlines()]
    require(np.array_equal(data["strict"], data["shortest"]), "metric divergence")

    def get(name, key="strict"):
        return data[key][:, :, INDEX[name]]

    def comparison(a, b):
        return {k: v for k, v in contrast(a, b).items()
                if k in ("change_pp", "low_pp", "high_pp", "gains", "losses")}

    private, patch, free = [get(k) for k in ("private", "patch", "no_energy")]
    u, v = [get(k, "exact") for k in ("private", "no_energy")]
    changed = get("private", "choice") != get("no_energy", "choice")
    kept = private & free
    available = data["bank"].any(-1)
    counts = {name: (available[:, :, None] & ~get(name)).sum((0, 1)).tolist()
              for name in ("private", "patch", "no_energy", "no_counts", "neither")}
    patch_dev = {}
    for seed in FIT_SEEDS:
        checks = [r for r in logs if r["arm"] == "patch" and r["seed"] == seed and "dev" in r]
        require(all(r["dev"]["available"] == 503 for r in checks), "development panel changed")
        patch_dev[str(seed)] = {str(r["step"]): r["dev"]["selected"] for r in checks}
    p53 = FIT_SEEDS.index(53)
    # Anchor-specific sensitivity checks after seeing the four fits.
    without_107 = [j for j, s in enumerate(FIT_SEEDS) if s != 107]
    without_17 = [j for j, s in enumerate(FIT_SEEDS) if s != 17]
    interaction = (private.astype(int)-get("no_counts"), free.astype(int)-get("neither"))
    return dict(
        seeds=FIT_SEEDS, missed_by_reader=counts, patch_dev=patch_dev,
        calibrated_slot_changes=int((get("native", "choice") != get("calibrated", "choice")).sum()),
        private_minus_patch_53=comparison(private[:, :, [p53]], patch[:, :, [p53]]),
        patch_53_vs_private_79_strict_changes=int((patch[:, :, p53] != private[:, :, FIT_SEEDS.index(79)]).sum()),
        private_minus_patch_without_17=comparison(private[:, :, without_17], patch[:, :, without_17]),
        no_energy_minus_private_without_107=comparison(free[:, :, without_107], private[:, :, without_107]),
        explicit_count_effect_with_minus_without_energy_pp={
            k: v for k, v in contrast(*interaction).items() if k.endswith("_pp")},
        private_minus_no_energy_exact=comparison(u, v),
        different_slots=int(changed.sum()), different_slots_both_exact=int((changed & u & v).sum()),
        strict_both=int(kept.sum()),
        exact_exclusive_when_both_strict=[int((kept & q).sum()) for q in (u & ~v, v & ~u)],
        exact_exclusive_otherwise=[int((~kept & q).sum()) for q in (u & ~v, v & ~u)])


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
