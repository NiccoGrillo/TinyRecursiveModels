"""Independent, data-only audit of a new generated transfer split."""
import argparse
import hashlib
import json
from pathlib import Path

from ..maze_transfer.validate import validate, OFFICIAL
from ..maze_transfer.stage import TEST
from ..trajectory_reader.data import masks

READER = 'a0752c55c81bc4f180d8e0952f85659e67d54c9265292872cc3919ff5ddd4e76'


def verify(path, earlier, reader, dev, official=OFFICIAL):
    if hashlib.sha256(earlier.read_bytes()).hexdigest() != TEST:
        raise ValueError('wrong exclusion split')
    if hashlib.sha256(reader.read_bytes()).hexdigest() != READER:
        raise ValueError('wrong reader exclusion split')
    stats, _ = validate(path,official,25000,dev)
    other, new = masks(earlier), masks(path)
    if len(other)!=12800 or len(new)!=25000 or not other.isdisjoint(new):
        raise ValueError('duplicate layouts across generated splits')
    prior = masks(reader)
    if len(prior)!=4000 or not prior.isdisjoint(new):
        raise ValueError("reader layouts overlap")
    return dict(**stats, seed=11289073, excludes_previous=TEST, excludes_reader=READER)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('earlier',type=Path)
    p.add_argument('reader',type=Path)
    p.add_argument('dev',type=Path)
    p.add_argument('--official',type=Path,default=OFFICIAL)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    obj = verify(a.path,a.earlier,a.reader,a.dev,a.official)
    a.out.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(obj['candidate'])
