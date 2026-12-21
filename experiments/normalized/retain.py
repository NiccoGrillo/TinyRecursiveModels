"""A2 memory recovery. Staged as benchmark.py beside the unchanged unblocked.py.

The pinned inference rollout uses grad_cycles only for move retention. Keep
the exact tail used by convergence, with all original steps, shapes and RNG.
"""
import argparse
from pathlib import Path

if __package__:
    from . import benchmark as original
elif __name__=="retain":
    import benchmark as original
else:
    import unblocked as original


def retain(model):
    inner = model.model.inner
    cfg = inner.config
    if (model.training or inner.training or cfg.grad_cycles!=7 or cfg.convergence_window!=2
            or cfg.cycles!=21 or cfg.halt_max_steps!=16):
        raise ValueError("unexpected inference window")
    cfg.grad_cycles = cfg.convergence_window
    return cfg.model_dump()


def register():
    if not getattr(original,"_retention",False):
        build,code = original.build,original.code

        def build_compact(*args,**kwargs):
            model,count,_ = build(*args,**kwargs)
            return model,count,retain(model)

        original.build = build_compact
        original.code = lambda: dict(**code(),retention=original.sha(__file__))
        original.SETTINGS = dict(**original.SETTINGS,retained_moves=2)
        original._retention = True


def verify(job):
    register()
    return original.verify(job)


def aggregate(reports):
    register()
    if any(row["settings"]!=original.SETTINGS for row in reports):
        raise ValueError("cannot combine different execution recipes")
    return original.aggregate(reports)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["run"])
    parser.add_argument("--seed",type=int,required=True,choices=original.solver.SEEDS)
    parser.add_argument("--solver",type=Path,required=True)
    parser.add_argument("--solver-sha",required=True)
    parser.add_argument("--test",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    register()
    print("A2 memory accommodation: all 5000 rows, retain the two moves used by convergence",flush=True)
    original.run(parser.parse_args())
