"""Independent, data-only audit of a new generated transfer split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from ..maze_transfer.validate import WALLS, wall_key, validate, OFFICIAL
from ..maze_transfer.stage import TEST


def masks(path):
    with path.open(newline='') as f:
        return {wall_key(row['question'].encode('ascii').translate(WALLS)) for row in csv.DictReader(f)}


def verify(path, earlier, dev, official=OFFICIAL):
    if hashlib.sha256(earlier.read_bytes()).hexdigest() != TEST:
        raise ValueError('wrong exclusion split')
    stats, _ = validate(path,official,4000,dev)
    other, new = masks(earlier), masks(path)
    if len(other)!=12800 or len(new)!=4000 or not other.isdisjoint(new):
        raise ValueError('duplicate layouts across generated splits')
    return dict(**stats, seed=90590177, excludes_previous=TEST)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('earlier',type=Path)
    p.add_argument('dev',type=Path)
    p.add_argument('--official',type=Path,default=OFFICIAL)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    obj = verify(a.path,a.earlier,a.dev,a.official)
    a.out.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(obj['candidate'])
