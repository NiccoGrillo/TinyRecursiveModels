"""Construct original-family splits before inspecting any learned model."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.parallel_hypotheses_worlds.generate import canonical, digest
from experiments.parallel_hypotheses_worlds.independent_check import solve


def main():
    p=argparse.ArgumentParser()
    for k in ("source","training","membership","private","out","manifest"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--exclude-campaign",type=Path)
    p.add_argument("--exclude-fresh",type=Path)
    a=p.parse_args()
    raw=a.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="84b5260f11d03bd79177ccdc657160a768481dee42b5bf41853aafea687f8def"
    previous=json.loads(a.membership.read_text())
    old=set(np.load(a.training,allow_pickle=False)["ids"])
    blocked=old.union(previous["dev_ids"],previous["heldout_ids"])
    forms=set()
    for f in ("worlds-private","new-worlds-private","training-worlds-private","ph6-private","ph6-training-private","orientation-private"):
        for r in json.loads((a.private/(f+".json")).read_text()):
            forms.update(canonical(v) for v in [r["board"],*r.get("solutions",[r.get("solution")])])
    allrows={}
    for r in csv.DictReader(raw[:raw.rfind(b'\n')+1].decode().splitlines()):
        q=list(map(int,r['question'].replace('.','0')));uid=hashlib.sha256(bytes(q)).hexdigest()
        if uid not in blocked:allrows[uid]=(r['source'],q,list(map(int,r['answer'])))
    prior=sorted(allrows,key=lambda i:digest('ph5-confirm/'+i))[:1608]
    excluded=set(prior).union(previous['original_ids'])
    for f in ('ph6-private','ph6-training-private','orientation-private'):
        excluded.update(r['id'] for r in json.loads((a.private/(f+'.json')).read_text()))
    sizes=dict(train=4096,cal=256,dev=384,ood=384)
    salt='ph8-fit/'
    if a.exclude_campaign:
        expected=json.loads(Path(__file__).with_name('sudoku-manifest.json').read_text())
        assert hashlib.sha256(a.exclude_campaign.read_bytes()).hexdigest()==expected['file_sha256']
        previous_data=np.load(a.exclude_campaign,allow_pickle=False)
        for part in sizes:
            excluded.update(previous_data[part+'_ids'].tolist())
            for x,y in zip(previous_data[part+'_x'],previous_data[part+'_y']):
                forms.update((canonical((x-1).tolist()),canonical((y-1).tolist())))
        sizes={'train':0,'cal':0,'dev':384,'ood':384};salt='ph8b-fresh/'
    if a.exclude_fresh:
        assert a.exclude_campaign
        manifest=json.loads(Path(__file__).with_name('fresh-manifest.json').read_text())
        assert hashlib.sha256(a.exclude_fresh.read_bytes()).hexdigest()==manifest['file_sha256']
        with np.load(a.exclude_fresh,allow_pickle=False) as fresh:
            for part in ('dev','ood'):
                excluded.update(fresh[part+'_ids'].tolist())
                for x,y in zip(fresh[part+'_x'],fresh[part+'_y']):
                    forms.update((canonical((x-1).tolist()),canonical((y-1).tolist())))
        salt='ph8c-clock/'
    splits={k:[] for k in sizes}
    for uid in sorted(set(allrows)-excluded,key=lambda i:digest(salt+i)):
        src,x,y=allrows[uid]
        k='ood' if src=='01_file1' else next((k for k in ('train','cal','dev') if len(splits[k])<sizes[k]),None)
        if k is None or len(splits[k])>=sizes[k]:continue
        c={canonical(x),canonical(y)}
        if c&forms:continue
        if solve(x)[0]!=[y]:continue
        forms.update(c);splits[k].append((uid,src,x,y))
        if all(len(splits[z])==n for z,n in sizes.items()):break
    assert all(len(splits[z])==n for z,n in sizes.items())
    out={};manifest={}
    for k,rows in splits.items():
        if not rows:continue
        ids,f,x,y=zip(*rows)
        out[k+'_x']=np.array(x,np.uint8)+1;out[k+'_y']=np.array(y,np.uint8)+1
        out[k+'_mask']=out[k+'_x']==1;out[k+'_ids']=np.array(ids)
        manifest[k]=dict(ids=ids,families=Counter(f))
    np.savez_compressed(a.out,**out)
    manifest['file_sha256']=hashlib.sha256(a.out.read_bytes()).hexdigest()
    a.manifest.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
