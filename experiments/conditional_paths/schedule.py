"""Identical, model-independent layout ordering and noise keys for both arms."""
import math
import random

import torch

PACK, STEPS, TRAIN = 48, 20000, 65536
LENGTHS = (1,2,3,4,4)
WIDTHS = (2,4,4,8,8,8)
EMA, LR, WARM = .995, .0004, 500


def rate(s):
    t = max(s-WARM,0)/(STEPS-WARM)
    return LR * min(1.,s/WARM) * (.15+.85*(1+math.cos(math.pi*t))/2)


def plan(seed,steps=STEPS):
    rng = random.Random(seed+2763)
    g = torch.Generator().manual_seed(seed+747)
    pool = torch.empty(0,dtype=torch.long)
    remain = 0
    for s in range(1,steps+1):
        if not remain:
            width = rng.choice(WIDTHS)
            remain = rng.choice(LENGTHS)
            m = PACK//width
            if len(pool)<m:
                pool = torch.cat((pool,torch.randperm(TRAIN,generator=g)))
            idx,pool = pool[:m],pool[m:]
            pos = 0
        pos += 1
        remain -= 1
        yield s,width,pos,idx


def key(seed,s):
    return seed*1000000+121000+s
