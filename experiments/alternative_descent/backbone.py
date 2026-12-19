"""Adapter to the released EBR. Require the exact train file and weights."""
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import pydantic
import torch
import triton

from models.energy import EnergyReasoner, EnergyConfig

TRAIN = '25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0'
WEIGHTS = '812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde'
ALPHABET = '# SGo'   # dataset/common.py, token zero reserved


def checked(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'{path} SHA-256 mismatch {actual}')
    return path


def rows(path):
    with open(path, newline='') as src:
        items = list(csv.DictReader(src))
    assert len(items) == 1000
    return items


def encode(items, key):
    ids = [[ALPHABET.index(c)+1 for c in item[key]] for item in items]
    assert all(len(row) == 900 for row in ids)
    return torch.tensor(ids, device='cuda', dtype=torch.long)


def training(data):
    items = rows(checked(data/'maze'/'train.csv', TRAIN))
    return encode(items, 'question'), encode(items, 'answer')


def released(data, backend='fused'):
    raw = torch.load(checked(data/'maze.pth', WEIGHTS), map_location='cpu', weights_only=True)
    spec = raw['config']['arch']
    cfg = {k: spec[k] for k in EnergyConfig.model_fields if k in spec}
    cfg.update(seq_len=900, vocab_size=6, energy_compile=False, descent_wrapper_compile=False,
               convergence_threshold=spec['rest_halt_tau'], convergence_temperature=spec['rest_halt_temp'],
               convergence_window=spec['rest_halt_moves'], attn_backend=backend,
               attn_nograd_backend=backend, rope_impl='fused' if backend == 'fused' else 'broadcast')
    assert cfg['cycles'] == 21 and cfg['training_noise_scale'] == 0.4 and cfg['step_size'] == 250
    model = EnergyReasoner(cfg).inner
    shadow = {k.replace('_orig_mod.', '').removeprefix('model.inner.'): v
              for k, v in raw['ema']['shadow'].items()}
    assert set(shadow) - set(model.state_dict()) == {'q_head.weight', 'q_head.bias'}
    model.load_state_dict({k: shadow[k] for k in model.state_dict()}, strict=True)
    return model.cuda()


def setup(run, seed):
    assert torch.cuda.is_available()
    # The container's ldconfig cache lists a CUDA compatibility path missing on GH200.
    # Link only in the private job directory to the driver already loaded by torch.
    torch.cuda.init()
    driver = next(Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines()
                  if '/libcuda.so' in line and Path(line.split()[-1]).is_file())
    (run/'libcuda.so').symlink_to(driver)
    os.environ['TRITON_LIBCUDA_PATH'] = str(run)
    print('driver', driver)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    info = dict(torch=str(torch.__version__), triton=triton.__version__, python=platform.python_version(),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), pydantic=pydantic.__version__,
                numpy=np.__version__, seed=seed)
    print(info)
    (run/'environment.json').write_text(json.dumps(info, indent=2)+'\n')


def fresh(model, x):
    return model.fresh_states(tuple(x.shape), x)


def step(model, z, x, eps=None):
    if eps is None:
        eps = 0.4 * torch.randn_like(z)
    return model.level(z, x, model.cos_sin(), noise=eps)


def energy(model, z, x):
    level = model.level
    return level.energy(level.normalize_descent_state(z), x, model.cos_sin()).float()


def advance(model, z, x, depth):
    for _ in range(depth):
        z = step(model, z, x)
    return z
