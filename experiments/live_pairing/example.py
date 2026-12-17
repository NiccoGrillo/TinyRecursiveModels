"""Extract only the two sites and observed candidate masses for notebook example 971.

Run from the private symbol experiment output directory on Isambard.
"""
from hashlib import sha256
from pathlib import Path
import numpy as np
import json

p = Path("9414892/fresh.npz")
assert sha256(p.read_bytes()).hexdigest()=="903a64ecd7e5308306a51efdb803dde8335bf61dacdd634ef77eda636a11acd9"
with np.load(p,allow_pickle=False) as io:
    index=io["index"]
    z,=np.flatnonzero(index==971)
    loc=io["sites"][z,[0,3]].astype(int)
    sy=io["symbols"][z,[0,3]].astype(int)
    h=io["hist"][z].astype(float)
    masses=[h[:,i,d].tolist() for i,d in zip(loc,sy)]
    old=int(io["oldsite"][z])
    initial=h[0,old]
    order=np.argsort(-initial,kind="stable")
    assert initial[order[0]]>initial[order[1]]>initial[order[2]]
    print(json.dumps(dict(row_index=971,initial_site=old,initial_digits=(order[:2]+1).tolist(),
                          sites=loc.tolist(),digits=(sy+1).tolist(),masses=masses),indent=2))
