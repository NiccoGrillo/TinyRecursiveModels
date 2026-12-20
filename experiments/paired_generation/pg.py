"""Flat Isambard entry point. Cache production is independent of model fitting."""
from pathlib import Path
import sys

from io_utils import start


def main(data, run, task, seed, *args):
    seed = int(seed)
    if seed not in (17, 53) or (data / "test.csv").exists():
        raise ValueError("use a registered solver and a training-only data directory")
    if task not in ("cache", "audit", "train"):
        raise ValueError("expected cache, audit or train")
    start(run, seed)
    if task == "cache":
        from pg_cache import collect
        if args:
            raise ValueError("cache takes only the solver seed")
        collect(data, run, seed)
    else:
        from pg_rollout import audit, train
        if not args or not args[0].isdecimal():
            raise ValueError("a cache job is required")
        cache = run.parent / args[0]
        if task == "audit" and len(args) == 1:
            audit(data, run, seed, cache)
        elif task == "train" and len(args) == 3 and args[1].isdecimal():
            train(data, run, seed, cache, run.parent / args[1], args[2])
        else:
            raise ValueError("audit SEED CACHE or train SEED CACHE AUDIT ARM")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
