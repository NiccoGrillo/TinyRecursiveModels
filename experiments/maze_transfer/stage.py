"""Build the three isolated Isambard sources from the original locked study.

No PyTorch import or model call. Use a new private destination per build.
"""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'alternative_descent'
EVIDENCE = HERE/'evidence'
PREDICT = '7615a278a585a4de7cc1bc146eddd7498bfa90bfb92d19040539537654190c53'
TEST = '610b37ff1b7b34a3f5111e378d1f866297f130778336a087784cb755a22e5c5c'
UNIQUE = '4308f75a9e0f28cf27588a9d3696d338f1c7e92fb800819b6b7a03cdab0863b1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f'Unexpected file {path}')
    return data


def edit(text, old, new, n=1):
    if text.count(old) != n:
        raise ValueError(f'Unexpected template for {old!r}')
    return text.replace(old, new)


def plain(source):
    # Three functional changes: treatment, logged config and logged strata.
    # Retain frame gathers, random indices, prefix lengths and every noise draw.
    text = edit(source.decode(), 'len(x)//3', '0')
    text = edit(text, 'BATCH//3', '0', 2)
    text = edit(text, 'original_targets_v1', 'ordinary_prefix_v1')
    text = edit(text, 'Only the first third of each *fresh* batch uses a random prefix frame.',
                'Identity frame on every row in the ordinary continuation control.')
    return text.encode()


def predictor():
    text = read(OLD/'predict.py', PREDICT).decode()
    reader = """def transfer_rows(path, key):
    import csv
    with path.open(newline='') as f:
        rows = [{key: entry[key]} for entry in csv.DictReader(f)]
    if len(rows) != COUNT:
        raise ValueError('Unexpected transfer count')
    return rows


"""
    transforms = [
        ('5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62', TEST),
        ('DRAWS = (12341, 57251)', 'DRAWS = (61303, 77641)'),
        ('BUDGETS = (168, 336)', 'BUDGETS = (168,)'),
        ('5, 20, 1000', '5, 20, 12800'),
        ("('full', 'self', 'remove_a', 'remove_b', 'displace')", "('full',)"),
        ('if arm not in ARMS', "if arm != 'serial'"),
        ("None: 'd4'", "'ordinary_prefix_v1': 'plain'"),
        ('range(1, 9)', 'range(1, 5)'), ('if p < 8:', 'if p < 4:'),
        ('def digest(path):', reader + 'def digest(path):'),
        ("encode(rows(path), 'question')", "encode(transfer_rows(path, 'question'), 'question')"),
        ("encode(rows(checked(path, TEST)), 'answer')",
         "encode(transfer_rows(checked(path, TEST), 'answer'), 'answer')"),
        ("    np.savez_compressed(run/'predictions.npz', **{**arrays, **outcomes})\n", ''),
        ("predictions_sha=digest(run/'predictions.npz')", f"unique_sha='{UNIQUE}'"),
    ]
    for old, new in transforms:
        text = edit(text, old, new)
    return text.encode()


def sources():
    config = json.loads((OLD/'evidence/recovery.json').read_text())
    native = {file: read(OLD/file, h) for file, h in config['common']['code'].items()}
    test = json.loads((EVIDENCE/'validation.json').read_text())
    if (test['candidate']['sha256'] != TEST or test['candidate']['rows'] != 12800
            or not all(test[k] for k in ('distinct_d4_walls','disjoint_official_walls','disjoint_dev_walls'))):
        raise ValueError('Unexpected transfer manifest')
    read(EVIDENCE/'unique.txt', UNIQUE)
    control = dict(native, **{'fit.py': plain(native['fit.py'])})
    infer = {name: native[name] for name in ('run.slurm','descent.py','backbone.py')}
    infer['LOCK.md'] = (HERE/'LOCK.md').read_bytes()
    infer['predict.py'] = predictor()
    return dict(native2=native, plain2=control, eval2=infer)


def manifest(packages):
    return {folder: {name: sha(data) for name, data in sorted(files.items())}
            for folder, files in packages.items()}


def build(dest):
    packages = sources()
    dest.mkdir(mode=0o700, parents=True)
    for folder, files in packages.items():
        out = dest/folder
        out.mkdir(mode=0o700)
        for name, data in files.items():
            if name.endswith('.py'):
                compile(data, name, 'exec')
            (out/name).write_bytes(data)
        (out/'run.slurm').chmod(0o700)
    print(json.dumps(manifest(packages), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    build(p.parse_args().dest)
