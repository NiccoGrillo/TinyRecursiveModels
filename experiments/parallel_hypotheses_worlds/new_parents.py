import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from generate import make_pairs,canonical,digest

p=argparse.ArgumentParser()
for k in ('data','train','cohort','old','training','solver','manifest','out'):p.add_argument('--'+k,type=Path,required=True)
args=p.parse_args()
prior=json.loads(args.cohort.read_text())
forbidden=set(np.load(args.train,allow_pickle=False)['ids']).union(prior['dev_ids'],prior['heldout_ids'])
seen=set()
for f in (args.old,args.training):
    for row in json.loads(f.read_text()):
        seen.update(canonical(v) for v in [row['board'],*row['solutions']])
raw=args.data.read_bytes()
assert len(raw)==8388608
lines=raw[:raw.rfind(b'\n')+1].decode().splitlines()
items={}
for row in csv.DictReader(lines):
    q=row['question'].replace('.','0')
    if len(q)!=81:continue
    grid=list(map(int,q)); i=hashlib.sha256(bytes(grid)).hexdigest()
    if i not in forbidden: items[i]=(grid,list(map(int,row['answer'])))
ids=sorted(items,key=lambda i:digest('ph5-confirm/'+i))
x,y=(np.array([items[i][j] for i in ids]) for j in (0,1))
make_pairs(args,range(len(ids)),ids,x,y,"ph5-delete/",128,seen,True)
