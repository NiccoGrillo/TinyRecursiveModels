"""Generate full-input 9x9 tree mazes, disjoint by unoriented topology."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

N = 5
SIZE = 9
CELLS = range(N*N)
EDGES = [(i,j) for i in CELLS for j in (i+1,i+N) if j<N*N and abs(i//N-j//N)+abs(i%N-j%N)==1]
NEIGHBORS = [[b if a==i else a for a,b in EDGES if a==i or b==i] for i in CELLS]
SPLITS = (("train","dfs",801031),("dev","dfs",801047),("ood","kruskal",801059))


def tree(rng, generator):
    if generator=="dfs":
        start=int(rng.integers(N*N))
        stack=[start]
        seen={start}
        result=[]
        while stack:
            node=stack[-1]
            options=[j for j in NEIGHBORS[node] if j not in seen]
            if options:
                j=options[int(rng.integers(len(options)))]
                result.append((node,j))
                seen.add(j)
                stack.append(j)
            else:
                stack.pop()
        return result
    if generator!="kruskal":
        raise ValueError(generator)
    parent=list(CELLS)
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    result=[]
    for index in rng.permutation(len(EDGES)):
        a,b=EDGES[index]
        u,v=root(a),root(b)
        if u!=v:
            parent[u]=v
            result.append((a,b))
    return result


def raster_index(room):
    return 2*(room//N)*SIZE + 2*(room%N)


def canonical_id(open_grid):
    g=open_grid.reshape(SIZE,SIZE)
    data=min(np.rot90(view,k).tobytes() for view in (g,g[:,::-1]) for k in range(4))
    return hashlib.sha256(data).hexdigest()


def generate_one(rng, generator):
    edges=tree(rng,generator)
    graph=[[] for _ in CELLS]
    x=np.full(SIZE*SIZE,2,dtype=np.uint8)
    x[[raster_index(i) for i in CELLS]]=3
    for a,b in edges:
        graph[a].append(b)
        graph[b].append(a)
        x[(raster_index(a)+raster_index(b))//2]=3
    # Uniform ordered pair conditioned on a nontrivial path, for both generators.
    while True:
        s,t=map(int,rng.choice(N*N,2,replace=False))
        prev={s:-1}
        queue=deque([s])
        while t not in prev:
            a=queue.popleft()
            for b in graph[a]:
                if b not in prev:
                    prev[b]=a
                    queue.append(b)
        route=[t]
        while route[-1]!=s:
            route.append(prev[route[-1]])
        if len(route)>=7:
            break
    y=np.full_like(x,2)
    for a,b in zip(route,route[1:]):
        p,q=raster_index(a),raster_index(b)
        y[[p,(p+q)//2,q]]=3
    mask=x!=2
    x[raster_index(s)]=4
    x[raster_index(t)]=5
    return x,y,mask,canonical_id(mask)


def make_splits(n_train=2048,n_dev=256,n_ood=256):
    seen=set()
    result={}
    for (split,generator,seed),n in zip(SPLITS,(n_train,n_dev,n_ood)):
        rng=np.random.default_rng(seed)
        xs,ys,masks,ids=[],[],[],[]
        while len(xs)<n:
            x,y,mask,i=generate_one(rng,generator)
            if i in seen:
                continue
            seen.add(i)
            xs.append(x);ys.append(y);masks.append(mask);ids.append(i)
        result[split]=dict(x=np.stack(xs),y=np.stack(ys),mask=np.stack(masks),ids=np.array(ids))
    return result


def peel(x):
    """Independent exact solver for a tree, supplied only the visible walls and endpoints."""
    board=x.reshape(-1,SIZE,SIZE)
    protected=(board==4)|(board==5)
    live=board!=2
    for _ in range(SIZE*SIZE):
        padded=np.pad(live,((0,0),(1,1),(1,1)))
        n=sum(z.astype(np.int8) for z in (padded[:,:-2,1:-1],padded[:,2:,1:-1],
                                          padded[:,1:-1,:-2],padded[:,1:-1,2:]))
        updated=live&((n>=2)|protected)
        if np.array_equal(updated,live):
            return updated.reshape(-1,SIZE*SIZE)
        live=updated
    raise RuntimeError("erosion did not terminate")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    data=make_splits()
    arrays={}
    summary={}
    for split,d in data.items():
        assert np.all((d["y"]==3)==peel(d["x"]))
        assert np.all(d["mask"].sum(1)==49)
        counts=(d["y"]==3).sum(1)
        summary[split]=dict(n=len(counts),path_range=[int(counts.min()),int(counts.max())],
                  path_mean=float(counts.mean()),id_sha256=hashlib.sha256("\n".join(d["ids"]).encode()).hexdigest())
        arrays.update({split+"_"+k:v for k,v in d.items()})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**arrays)
    print(json.dumps(summary,indent=2))
    print("NPZ SHA-256",hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
